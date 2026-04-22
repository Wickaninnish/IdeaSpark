"""DeepSeek-R1 LLM client implementation."""

import json
import logging
from typing import Iterator, Optional

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from ideaspark.config.settings import get_settings
from ideaspark.llm.base import BaseLLM, LLMResponse, Message

logger = logging.getLogger(__name__)


class DeepSeekClient(BaseLLM):
    """DeepSeek-R1 API client with retry logic."""
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
    ):
        """
        Initialize DeepSeek client.
        
        Args:
            api_key: DeepSeek API key (defaults to settings)
            base_url: API base URL (defaults to settings)
            model: Model name (defaults to settings)
        """
        settings = get_settings()
        self.api_key = api_key or settings.deepseek_api_key
        self.base_url = base_url or settings.deepseek_base_url
        self.model = model or settings.deepseek_model
        
        # 延迟初始化 client，API Key 校验移到使用时
        self._client = None

    @property
    def client(self):
        """延迟初始化 HTTP client"""
        if self._client is None:
            if not self.api_key:
                raise ValueError(
                    "DeepSeek API Key 未配置。请在设置页面或 .env 文件中配置 DEEPSEEK_API_KEY"
                )
            self._client = httpx.Client(
                base_url=self.base_url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                timeout=120.0,
            )
        return self._client
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=60),
        reraise=True,
    )
    def chat(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        """
        Send a chat completion request to DeepSeek.
        
        Args:
            messages: List of messages in the conversation
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            
        Returns:
            LLMResponse with generated content and optional reasoning
        """
        payload = {
            "model": self.model,
            "messages": self.format_messages(messages),
            "temperature": temperature,
        }
        
        if max_tokens:
            payload["max_tokens"] = max_tokens
        
        logger.debug(f"Sending request to DeepSeek: {len(messages)} messages")
        
        try:
            response = self.client.post("/chat/completions", json=payload)
            response.raise_for_status()
            data = response.json()
            
            choice = data["choices"][0]
            message = choice["message"]
            
            # DeepSeek-R1 may include reasoning in the response
            reasoning = None
            content = message.get("content", "")
            
            # Check if reasoning_content is present (DeepSeek-R1 specific)
            if "reasoning_content" in message:
                reasoning = message["reasoning_content"]
            
            usage = data.get("usage")
            
            logger.debug(
                f"Received response: {len(content)} chars, "
                f"usage: {usage}"
            )
            
            return LLMResponse(
                content=content,
                reasoning=reasoning,
                usage=usage,
            )
            
        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error from DeepSeek: {e.response.status_code}")
            if e.response.status_code == 429:
                logger.warning("Rate limited, will retry...")
            raise
        except httpx.RequestError as e:
            logger.error(f"Request error: {e}")
            raise
    
    def stream_chat(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> Iterator[str]:
        """
        Stream chat completion responses from DeepSeek.
        
        Args:
            messages: List of messages in the conversation
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            
        Yields:
            Chunks of generated content
        """
        payload = {
            "model": self.model,
            "messages": self.format_messages(messages),
            "temperature": temperature,
            "stream": True,
        }
        
        if max_tokens:
            payload["max_tokens"] = max_tokens
        
        logger.debug(f"Starting stream request to DeepSeek: {len(messages)} messages")
        
        with self.client.stream("POST", "/chat/completions", json=payload) as response:
            response.raise_for_status()
            
            for line in response.iter_lines():
                if line.startswith("data: "):
                    data_str = line[6:]  # Remove "data: " prefix
                    
                    if data_str.strip() == "[DONE]":
                        break
                    
                    try:
                        data = json.loads(data_str)
                        delta = data["choices"][0].get("delta", {})
                        content = delta.get("content", "")
                        
                        if content:
                            yield content
                            
                    except json.JSONDecodeError:
                        continue
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._client is not None:
            self._client.close()
    
    def close(self):
        """Close the HTTP client."""
        if self._client is not None:
            self._client.close()
