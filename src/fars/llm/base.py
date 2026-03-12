"""Base LLM interface for FARS."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator, Optional


@dataclass
class Message:
    """A message in a conversation."""
    role: str  # "system", "user", "assistant"
    content: str


@dataclass
class LLMResponse:
    """Response from an LLM."""
    content: str
    reasoning: Optional[str] = None  # For reasoning models like DeepSeek-R1
    usage: Optional[dict] = None


class BaseLLM(ABC):
    """Abstract base class for LLM implementations."""
    
    @abstractmethod
    def chat(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        """
        Send messages to the LLM and get a response.
        
        Args:
            messages: List of messages in the conversation
            temperature: Sampling temperature (0.0 to 1.0)
            max_tokens: Maximum tokens in response
            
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
        return [{"role": msg.role, "content": msg.content} for msg in messages]
