"""Base agent class for IdeaSpark agents."""

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

import yaml

from ideaspark.config.settings import get_settings
from ideaspark.llm.base import BaseLLM, Message
from ideaspark.llm.deepseek import DeepSeekClient

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """Abstract base class for all IdeaSpark agents."""
    
    def __init__(
        self,
        name: str,
        llm: Optional[BaseLLM] = None,
        prompt_file: Optional[str] = None,
        temperature: float = 0.7,
        task_type: Optional[str] = None,
    ):
        """
        Initialize the agent.

        Args:
            name: Agent name
            llm: LLM client (defaults to DeepSeek)
            prompt_file: Path to prompt YAML file
            temperature: LLM sampling temperature
            task_type: Task type for LLM routing (reasoning, creative, coding, general)
        """
        self.name = name
        self._llm = llm  # 可以是 None，延迟创建
        self.temperature = temperature
        self.task_type = task_type
        self.memory: list[Message] = []

        # Load prompt template
        self.prompt_config = self._load_prompt_config(prompt_file)

        # Inject discipline context into prompts
        self._inject_discipline_context()

    def _inject_discipline_context(self):
        """Inject discipline and research domain context into prompt templates."""
        from ideaspark.config.settings import get_settings
        from ideaspark.config.disciplines import get_discipline
        
        settings = get_settings()
        discipline_id = settings.discipline
        if not discipline_id:
            discipline_id = "remote_sensing"
            
        if not discipline_id:
            # 没有任何学科可用，使用空模板变量
            self.system_prompt = self.prompt_config.get("system", "")
            self.user_template = self.prompt_config.get("user_template", "")
            self._discipline_vars = {}
            return

        try:
            discipline = get_discipline(discipline_id)
        except (ValueError, KeyError):
            self.system_prompt = self.prompt_config.get("system", "")
            self.user_template = self.prompt_config.get("user_template", "")
            self._discipline_vars = {}
            return
        
        # Build template variables
        template_vars = {
            "discipline_name": discipline.name,
            "discipline_name_en": discipline.name_en,
            "discipline_description": discipline.description,
            "domain_constraints": discipline.domain_constraints,
            "evaluation_focus": discipline.evaluation_focus,
            "pain_point_focus": discipline.pain_point_focus,
            "target_journal": discipline.target_venues[0] if discipline.target_venues else "Top Journal",
            "research_domain": settings.research_domain or "",
            "typical_frameworks": "、".join(discipline.typical_frameworks) if hasattr(discipline, 'typical_frameworks') else "PyTorch",
            "typical_metrics_csv": ", ".join(discipline.typical_metrics) if hasattr(discipline, 'typical_metrics') else "Accuracy",
            "backbone_term": discipline.backbone_term if hasattr(discipline, 'backbone_term') else "骨干网络",
            "reference_modules": self._format_reference_modules(discipline.reference_modules) if hasattr(discipline, 'reference_modules') else "",
        }
        
        # Format system prompt
        raw_system = self.prompt_config.get("system", "")
        try:
            self.system_prompt = raw_system.format(**template_vars)
        except (KeyError, IndexError):
            self.system_prompt = raw_system
        
        # Format user template
        raw_user = self.prompt_config.get("user_template", "")
        # Don't format user_template here - it has other placeholders that are filled at runtime
        self.user_template = raw_user
        
        # Store template vars for later use
        self._discipline_vars = template_vars

    def update_research_domain(self, research_domain: str) -> None:
        """动态更新 research_domain，重新格式化 system_prompt 和 discipline 变量。
        
        当工作流节点从 state 中获取到用户指定的 research_domain 时调用此方法，
        确保 agent 的提示词使用正确的研究方向而非默认值。
        
        Args:
            research_domain: 用户指定的研究方向（如 "单木分割"）
        """
        if not research_domain:
            return
        
        # 更新 discipline 变量
        if hasattr(self, '_discipline_vars') and self._discipline_vars.get("research_domain") != research_domain:
            self._discipline_vars["research_domain"] = research_domain
            
            # 重新格式化 system prompt
            raw_system = self.prompt_config.get("system", "")
            try:
                self.system_prompt = raw_system.format(**self._discipline_vars)
            except (KeyError, IndexError):
                pass  # 保留原有 system_prompt

    @property
    def llm(self) -> BaseLLM:
        """延迟初始化 LLM client"""
        if self._llm is None:
            if self.task_type:
                from ideaspark.llm.base import LLMRouter, TaskType
                self._llm = LLMRouter.get_llm(TaskType(self.task_type))
            else:
                self._llm = DeepSeekClient()
        return self._llm
    
    def _load_prompt_config(self, prompt_file: Optional[str]) -> dict:
        """Load prompt configuration from YAML file."""
        if prompt_file is None:
            return {}
        
        settings = get_settings()
        prompt_path = settings.prompts_dir / prompt_file
        
        if not prompt_path.exists():
            logger.warning(f"Prompt file not found: {prompt_path}")
            return {}
        
        with open(prompt_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    
    @abstractmethod
    def run(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """
        Execute the agent's main logic.
        
        Args:
            input_data: Input data for the agent
            
        Returns:
            Output data from the agent
        """
        pass
    
    def _call_llm(
        self,
        user_content: str,
        system_content: Optional[str] = None,
        include_memory: bool = False,
    ) -> str:
        """
        Call the LLM with given content.
        
        Args:
            user_content: User message content
            system_content: System message (defaults to self.system_prompt)
            include_memory: Whether to include conversation history
            
        Returns:
            LLM response content
        """
        messages = []
        
        # Add system message
        system = system_content or self.system_prompt
        if system:
            messages.append(Message(role="system", content=system))
        
        # Add memory if requested
        if include_memory:
            messages.extend(self.memory)
        
        # Add user message
        messages.append(Message(role="user", content=user_content))
        
        logger.debug(f"[{self.name}] Calling LLM with {len(messages)} messages")
        
        response = self.llm.chat(messages, temperature=self.temperature)
        
        # Update memory
        self.memory.append(Message(role="user", content=user_content))
        self.memory.append(Message(role="assistant", content=response.content))
        
        return response.content
    
    def _format_user_prompt(self, **kwargs) -> str:
        """Format user prompt template with given kwargs and discipline context."""
        # Merge discipline vars with runtime kwargs (runtime kwargs take precedence)
        all_vars = {}
        if hasattr(self, '_discipline_vars'):
            all_vars.update(self._discipline_vars)
        all_vars.update(kwargs)
        try:
            return self.user_template.format(**all_vars)
        except (KeyError, IndexError):
            # Fallback: try formatting with just the provided kwargs
            return self.user_template.format(**kwargs)
    
    def _format_reference_modules(self, modules: dict[str, list[str]]) -> str:
        """Format reference modules dict for prompt injection."""
        lines = []
        for category, module_list in modules.items():
            lines.append(f"  {category}:")
            for mod in module_list:
                lines.append(f'    - "{mod}"')
        return "\n".join(lines)

    def clear_memory(self) -> None:
        """Clear conversation memory."""
        self.memory = []

    def get_few_shot_examples(self) -> list[dict]:
        """Get few-shot examples from prompt config."""
        return self.prompt_config.get("few_shot_examples", [])
