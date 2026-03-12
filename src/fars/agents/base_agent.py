"""Base agent class for FARS agents."""

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

import yaml

from fars.config.settings import get_settings
from fars.llm.base import BaseLLM, Message
from fars.llm.deepseek import DeepSeekClient

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """Abstract base class for all FARS agents."""
    
    def __init__(
        self,
        name: str,
        llm: Optional[BaseLLM] = None,
        prompt_file: Optional[str] = None,
        temperature: float = 0.7,
    ):
        """
        Initialize the agent.
        
        Args:
            name: Agent name
            llm: LLM client (defaults to DeepSeek)
            prompt_file: Path to prompt YAML file
            temperature: LLM sampling temperature
        """
        self.name = name
        self.llm = llm or DeepSeekClient()
        self.temperature = temperature
        self.memory: list[Message] = []
        
        # Load prompt template
        self.prompt_config = self._load_prompt_config(prompt_file)
        self.system_prompt = self.prompt_config.get("system", "")
        self.user_template = self.prompt_config.get("user_template", "")
    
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
        """Format user prompt template with given kwargs."""
        return self.user_template.format(**kwargs)
    
    def clear_memory(self) -> None:
        """Clear conversation memory."""
        self.memory = []
    
    def get_few_shot_examples(self) -> list[dict]:
        """Get few-shot examples from prompt config."""
        return self.prompt_config.get("few_shot_examples", [])
