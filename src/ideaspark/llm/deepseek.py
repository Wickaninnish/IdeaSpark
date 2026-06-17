"""DeepSeek-v4-pro LLM client implementation using OpenAI SDK."""

import json
import logging
from typing import AsyncIterator, Iterator, Optional

from openai import AsyncOpenAI, OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from ideaspark.config.settings import get_settings
from ideaspark.llm.base import BaseLLM, LLMResponse, Message, ToolCall

logger = logging.getLogger(__name__)


class DeepSeekClient(BaseLLM):
    """DeepSeek-v4-pro API client with OpenAI SDK and retry logic."""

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
        self._async_client = None  # P2-9: 异步客户端

    @property
    def client(self):
        """延迟初始化 OpenAI client"""
        if self._client is None:
            if not self.api_key:
                raise ValueError(
                    "DeepSeek API Key 未配置。请在设置页面或 .env 文件中配置 DEEPSEEK_API_KEY"
                )
            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=120.0,
            )
        return self._client

    def _is_v4_pro(self) -> bool:
        """Check if current model is v4-pro."""
        return "v4-pro" in self.model

    def _build_chat_params(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        stream: bool = False,
        tools: Optional[list[dict]] = None,
        reasoning_effort: Optional[str] = None,
    ) -> dict:
        """Build API parameters for chat completion."""
        params = {
            "model": self.model,
            "messages": self.format_messages(messages),
            "temperature": temperature,
            "stream": stream,
        }

        if max_tokens:
            params["max_tokens"] = max_tokens

        # Add tools if provided (function calling)
        if tools:
            params["tools"] = tools
            params["tool_choice"] = "auto"

        # v4-pro 特有参数：按 reasoning_effort 级别启用推理能力
        # reasoning_effort 由调用方按 TaskType 传入，默认 "medium"
        if self._is_v4_pro() and not tools:
            effort = reasoning_effort or "medium"
            if effort != "none":
                params["reasoning_effort"] = effort
                params["extra_body"] = {"thinking": {"type": "enabled"}}

        return params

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
        tools: Optional[list[dict]] = None,
        reasoning_effort: Optional[str] = None,
    ) -> LLMResponse:
        """
        Send a chat completion request to DeepSeek.

        Args:
            messages: List of messages in the conversation
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            tools: Optional list of tool schemas in OpenAI format
            reasoning_effort: Override reasoning effort level ("high"/"medium"/"low"/"none").
                            If None, defaults to "medium" for v4-pro without tools.

        Returns:
            LLMResponse with generated content and optional reasoning/tool_calls
        """
        params = self._build_chat_params(
            messages, temperature, max_tokens, tools=tools,
            reasoning_effort=reasoning_effort,
        )

        logger.debug(f"Sending request to DeepSeek: {len(messages)} messages, tools={bool(tools)}")

        try:
            response = self.client.chat.completions.create(**params)

            choice = response.choices[0]
            message = choice.message

            # v4-pro / R1 may include reasoning in the response
            reasoning = None
            content = message.content or ""

            # Check if reasoning_content is present (DeepSeek specific)
            if hasattr(message, "reasoning_content") and message.reasoning_content:
                reasoning = message.reasoning_content

            # Parse tool calls if present
            parsed_tool_calls = None
            if hasattr(message, "tool_calls") and message.tool_calls:
                parsed_tool_calls = []
                for tc in message.tool_calls:
                    try:
                        args = json.loads(tc.function.arguments) if tc.function.arguments else {}
                    except json.JSONDecodeError:
                        args = {"raw": tc.function.arguments}
                    parsed_tool_calls.append(ToolCall(
                        id=tc.id,
                        name=tc.function.name,
                        arguments=args,
                    ))

            usage = response.usage
            if usage:
                usage = {
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "total_tokens": usage.total_tokens,
                }

            logger.debug(
                f"Received response: {len(content)} chars, "
                f"tool_calls={len(parsed_tool_calls) if parsed_tool_calls else 0}, "
                f"usage: {usage}"
            )

            return LLMResponse(
                content=content,
                reasoning=reasoning,
                usage=usage,
                tool_calls=parsed_tool_calls,
            )

        except Exception as e:
            logger.error(f"Error from DeepSeek API: {e}")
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
        params = self._build_chat_params(messages, temperature, max_tokens, stream=True)

        logger.debug(f"Starting stream request to DeepSeek: {len(messages)} messages")

        try:
            response = self.client.chat.completions.create(**params)

            for chunk in response:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                content = delta.content or ""

                if content:
                    yield content

        except Exception as e:
            logger.error(f"Stream error from DeepSeek API: {e}")
            raise

    # P2-9: 异步接口
    @property
    def async_client(self):
        """延迟初始化 AsyncOpenAI client"""
        if self._async_client is None:
            if not self.api_key:
                raise ValueError(
                    "DeepSeek API Key 未配置。请在设置页面或 .env 文件中配置 DEEPSEEK_API_KEY"
                )
            self._async_client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=120.0,
            )
        return self._async_client

    async def achat(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        tools: Optional[list[dict]] = None,
        reasoning_effort: Optional[str] = None,
    ) -> LLMResponse:
        """P2-9: Async version of chat().

        Uses AsyncOpenAI client for non-blocking LLM calls.
        Suitable for use in async LangGraph nodes and GUI asyncio event loop.

        Args:
            messages: List of messages in the conversation
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            tools: Optional list of tool schemas in OpenAI format
            reasoning_effort: Override reasoning effort level

        Returns:
            LLMResponse with generated content and optional reasoning/tool_calls
        """
        params = self._build_chat_params(
            messages, temperature, max_tokens, tools=tools,
            reasoning_effort=reasoning_effort,
        )

        logger.debug(f"Sending async request to DeepSeek: {len(messages)} messages, tools={bool(tools)}")

        try:
            response = await self.async_client.chat.completions.create(**params)

            choice = response.choices[0]
            message = choice.message

            reasoning = None
            content = message.content or ""

            if hasattr(message, "reasoning_content") and message.reasoning_content:
                reasoning = message.reasoning_content

            parsed_tool_calls = None
            if hasattr(message, "tool_calls") and message.tool_calls:
                parsed_tool_calls = []
                for tc in message.tool_calls:
                    try:
                        args = json.loads(tc.function.arguments) if tc.function.arguments else {}
                    except json.JSONDecodeError:
                        args = {"raw": tc.function.arguments}
                    parsed_tool_calls.append(ToolCall(
                        id=tc.id,
                        name=tc.function.name,
                        arguments=args,
                    ))

            usage = response.usage
            if usage:
                usage = {
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "total_tokens": usage.total_tokens,
                }

            logger.debug(
                f"Received async response: {len(content)} chars, "
                f"tool_calls={len(parsed_tool_calls) if parsed_tool_calls else 0}, "
                f"usage: {usage}"
            )

            return LLMResponse(
                content=content,
                reasoning=reasoning,
                usage=usage,
                tool_calls=parsed_tool_calls,
            )

        except Exception as e:
            logger.error(f"Async error from DeepSeek API: {e}")
            raise

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._client is not None:
            self._client.close()

    def close(self):
        """Close the HTTP clients."""
        if self._client is not None:
            self._client.close()
        if self._async_client is not None:
            # 异步客户端需要在事件循环中关闭，这里只置空引用
            self._async_client = None
