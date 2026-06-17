"""Base LLM interface for IdeaSpark."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Iterator, Optional


@dataclass
class Message:
    """A message in a conversation."""
    role: str  # "system", "user", "assistant", "tool"
    content: str
    tool_call_id: Optional[str] = None  # For tool result messages
    tool_calls_raw: Optional[list[dict]] = None  # Raw tool_calls from assistant


@dataclass
class ToolCall:
    """A tool call requested by the LLM."""
    id: str
    name: str
    arguments: dict


@dataclass
class LLMResponse:
    """Response from an LLM."""
    content: str
    reasoning: Optional[str] = None  # For reasoning models like DeepSeek-R1
    usage: Optional[dict] = None
    tool_calls: Optional[list[ToolCall]] = None  # Tool calls requested by the model


class BaseLLM(ABC):
    """Abstract base class for LLM implementations."""
    
    @abstractmethod
    def chat(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        tools: Optional[list[dict]] = None,
        reasoning_effort: Optional[str] = None,
    ) -> LLMResponse:
        """
        Send messages to the LLM and get a response.
        
        Args:
            messages: List of messages in the conversation
            temperature: Sampling temperature (0.0 to 1.0)
            max_tokens: Maximum tokens in response
            tools: Optional list of tool schemas in OpenAI format
            reasoning_effort: Override reasoning effort ("high"/"medium"/"low"/"none")
            
        Returns:
            LLMResponse with the generated content
        """
        pass
    
    @abstractmethod
    def stream_chat(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> Iterator[str]:
        """
        Stream responses from the LLM.
        
        Args:
            messages: List of messages in the conversation
            temperature: Sampling temperature (0.0 to 1.0)
            max_tokens: Maximum tokens in response
            
        Yields:
            Chunks of the generated content
        """
        pass
    
    def format_messages(self, messages: list[Message]) -> list[dict]:
        """Convert Message objects to API format."""
        formatted = []
        for msg in messages:
            entry = {"role": msg.role, "content": msg.content}
            # Support tool call results
            if hasattr(msg, "tool_call_id") and msg.tool_call_id:
                entry["tool_call_id"] = msg.tool_call_id
            if hasattr(msg, "tool_calls_raw") and msg.tool_calls_raw:
                entry["tool_calls"] = msg.tool_calls_raw
                # When role is assistant with tool_calls, content can be None
                if not msg.content:
                    entry["content"] = None
            formatted.append(entry)
        return formatted


class TaskType(str, Enum):
    """LLM task types for model routing."""
    REASONING = "reasoning"    # 评审、决策、论文评估
    CREATIVE = "creative"      # 创意生成、论文写作
    CODING = "coding"          # 代码可行性检查、脚手架生成
    GENERAL = "general"        # 翻译、格式化等通用任务
    FAST = "fast"              # 快速任务（claim提取、快速验证等）


class LLMRouter:
    """Routes tasks to appropriate LLM models based on task type."""

    _instances: dict[str, "BaseLLM"] = {}  # Cache LLM instances by model name
    _fast_model_warned = False  # Only warn once per process

    @classmethod
    def get_llm(cls, task_type: TaskType = TaskType.GENERAL) -> "BaseLLM":
        """Get the appropriate LLM for the given task type."""
        import logging
        from ideaspark.config.settings import get_settings
        from ideaspark.llm.deepseek import DeepSeekClient

        settings = get_settings()
        logger = logging.getLogger(__name__)

        # Determine model name based on task type
        model_map = {
            TaskType.REASONING: settings.reasoning_model,
            TaskType.CREATIVE: settings.creative_model,
            TaskType.CODING: settings.coding_model,
            TaskType.GENERAL: settings.general_model,
            TaskType.FAST: settings.fast_model,
        }

        model_name = model_map.get(task_type, "") or settings.deepseek_model

        # Warn if FAST task falls back to main model
        if task_type == TaskType.FAST and not settings.fast_model and not cls._fast_model_warned:
            logger.warning(
                "fast_model not configured! FAST tasks (claim extraction, fast verification) "
                "are using the main model '%s', which significantly increases latency. "
                "Configure FAST_MODEL in settings to use a faster/cheaper model.",
                settings.deepseek_model,
            )
            cls._fast_model_warned = True

        # Cache and return LLM instance
        if model_name not in cls._instances:
            cls._instances[model_name] = DeepSeekClient(model=model_name)

        return cls._instances[model_name]

    @classmethod
    def clear_cache(cls):
        """Clear cached LLM instances (useful when settings change)."""
        cls._instances.clear()
