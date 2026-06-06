"""Base agent class for IdeaSpark agents."""

import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

import yaml

from ideaspark.config.settings import get_settings
from ideaspark.llm.base import BaseLLM, Message
from ideaspark.llm.deepseek import DeepSeekClient
from ideaspark.tools.tool_registry import ToolDefinition, ToolRegistry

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

    @staticmethod
    def _build_tool_priority_hint(tools: list[ToolDefinition]) -> str:
        """Build a concise priority hint string for the LLM system prompt.

        Tells the model which tools are primary (use first) vs secondary (use if needed).
        This guides the LLM to prefer higher-priority tools and avoid over-calling.
        """
        from ideaspark.tools.tool_registry import AGENT_TOOL_PRIORITIES

        if not tools or len(tools) <= 2:
            return ""

        # Classify tools into tiers based on position in the sorted list
        core_tools = [t.name for t in tools[:3]]  # First 3 = core
        secondary_tools = [t.name for t in tools[3:]]  # Rest = secondary

        hint = "\n### 工具优先级\n"
        hint += f"• 优先使用: {', '.join(core_tools)}\n"
        if secondary_tools:
            hint += f"• 补充使用(仅在主要工具不足时): {', '.join(secondary_tools)}\n"
        return hint

    def _call_llm_with_tools(
        self,
        user_content: str,
        system_content: Optional[str] = None,
        tools: Optional[list[ToolDefinition]] = None,
        max_tool_rounds: int = 3,
        include_memory: bool = False,
    ) -> str:
        """
        Call the LLM with tool-calling capability (ReAct pattern).
        
        The LLM can autonomously decide to call search tools during its reasoning.
        Loop: LLM thinks -> calls tools -> gets results -> thinks again -> final answer.

        Args:
            user_content: User message content
            system_content: System message (defaults to self.system_prompt)
            tools: List of available tools. If None, gets tools from registry.
            max_tool_rounds: Maximum number of tool-calling rounds
            include_memory: Whether to include conversation history

        Returns:
            Final LLM response content (after all tool calls are resolved)
        """
        from ideaspark.config.settings import get_settings
        settings = get_settings()

        # Check if agentic search is enabled
        if not settings.agent_search_enabled:
            return self._call_llm(user_content, system_content, include_memory)

        # Get tools from registry if not provided
        registry = ToolRegistry.get_instance()
        if tools is None:
            tools = registry.get_tools_for_agent(self.name)

        # If no tools available, fall back to regular call
        if not tools:
            return self._call_llm(user_content, system_content, include_memory)

        # Get tool availability summary for degradation-aware behavior
        availability = registry.get_tool_availability_summary(self.name)
        degradation_hint = availability.build_degradation_hint()

        # Adjust max rounds based on tool availability
        effective_max_rounds = min(
            max_tool_rounds or settings.agent_max_tool_rounds,
            availability.suggested_max_rounds,
        )

        if degradation_hint:
            logger.info(
                f"[{self.name}] Tool degradation detected: "
                f"available={availability.available}, "
                f"degraded={[n for n, _ in availability.degraded]}, "
                f"max_rounds adjusted to {effective_max_rounds}"
            )

        # Build OpenAI tools schema
        tools_schema = registry.get_openai_tools_schema(tools)

        # Build initial messages
        messages: list[Message] = []
        system = system_content or self.system_prompt
        if system:
            # Build tool priority hint for LLM
            tool_priority_hint = self._build_tool_priority_hint(tools)
            # Append tool-use instruction to system prompt
            tool_instruction = (
                "\n\n## 工具使用说明\n"
                "你可以在思考过程中调用搜索工具来获取最新的论文、代码实现、SOTA结果等信息。"
                "当你觉得需要验证某个想法的新颖性、查找相关工作、确认技术可行性或了解最新进展时，"
                "请主动调用工具。你不必每次都调用工具，只在真正需要额外信息时使用。\n"
                f"{tool_priority_hint}"
            )
            # Add degradation warning if tools are limited
            if degradation_hint:
                tool_instruction += f"\n### 工具可用性警告\n{degradation_hint}\n"
            messages.append(Message(role="system", content=system + tool_instruction))

        if include_memory:
            messages.extend(self.memory)

        messages.append(Message(role="user", content=user_content))

        # ReAct loop
        max_rounds = effective_max_rounds
        for round_idx in range(max_rounds):
            logger.debug(
                f"[{self.name}] ReAct round {round_idx + 1}/{max_rounds}, "
                f"{len(messages)} messages"
            )

            response = self.llm.chat(
                messages, temperature=self.temperature, tools=tools_schema
            )

            # If no tool calls, we're done
            if not response.tool_calls:
                final_content = response.content
                # Update memory with final result
                self.memory.append(Message(role="user", content=user_content))
                self.memory.append(Message(role="assistant", content=final_content))
                logger.info(
                    f"[{self.name}] ReAct completed after {round_idx + 1} round(s), "
                    f"no more tool calls"
                )
                return final_content

            # Process tool calls
            # Add assistant message with tool_calls to the conversation
            assistant_msg = Message(
                role="assistant",
                content=response.content or "",
                tool_calls_raw=[
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                        },
                    }
                    for tc in response.tool_calls
                ],
            )
            messages.append(assistant_msg)

            # Execute each tool call and append results
            for tc in response.tool_calls:
                logger.info(
                    f"[{self.name}] Calling tool '{tc.name}' "
                    f"(round {round_idx + 1})"
                )
                result = registry.execute_tool(tc.name, tc.arguments)

                # Truncate very long results to avoid token explosion
                if len(result) > 4000:
                    result = result[:4000] + "\n... [结果已截断，共" + str(len(result)) + "字符]"

                tool_msg = Message(
                    role="tool",
                    content=result,
                    tool_call_id=tc.id,
                )
                messages.append(tool_msg)

        # If we exhausted all rounds, make one final call without tools
        logger.warning(
            f"[{self.name}] ReAct reached max rounds ({max_rounds}), "
            f"forcing final response without tools"
        )
        # Add a reminder to output the final answer in the required JSON format
        messages.append(Message(
            role="user",
            content=(
                "你已用完所有工具调用轮次。请根据已获取的信息，"
                "直接输出最终结果。注意：必须严格按照要求的 JSON 格式输出，"
                "不要输出多余的解释文字，只输出一个完整的 JSON 对象。"
            ),
        ))
        response = self.llm.chat(messages, temperature=self.temperature)
        final_content = response.content

        self.memory.append(Message(role="user", content=user_content))
        self.memory.append(Message(role="assistant", content=final_content))

        return final_content
    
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
