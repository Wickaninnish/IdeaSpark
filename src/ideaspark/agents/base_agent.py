"""Base agent class for IdeaSpark agents."""

import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

import yaml

from ideaspark.config.settings import get_settings
from ideaspark.llm.base import BaseLLM, Message, TaskType
from ideaspark.llm.deepseek import DeepSeekClient
from ideaspark.tools.tool_registry import ToolDefinition, ToolRegistry

logger = logging.getLogger(__name__)

# TaskType → reasoning_effort 映射（P0-2: 按任务类型路由推理深度）
_EFFORT_BY_TASK = {
    TaskType.REASONING: "high",
    TaskType.CREATIVE: "medium",
    TaskType.CODING: "medium",
    TaskType.GENERAL: "low",
    TaskType.FAST: "low",
}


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
        self._collected_papers: list[dict] = []  # Agent ReAct 搜到的论文，供节点回写 state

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
            self.system_prompt += self._build_optional_prompt_sections()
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

        # H5: Inject optional prompt sections (rubric/few-shot/etc.) that the
        # YAML defines but the base template assembly previously ignored.
        self.system_prompt += self._build_optional_prompt_sections()
        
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

        # P0-2: 按 TaskType 路由 reasoning_effort
        effort = _EFFORT_BY_TASK.get(self.task_type) if self.task_type else None
        response = self.llm.chat(messages, temperature=self.temperature, reasoning_effort=effort)
        
        # Update memory
        self.memory.append(Message(role="user", content=user_content))
        self.memory.append(Message(role="assistant", content=response.content))

        return response.content

    @staticmethod
    def extract_json(response: str, array: bool = False) -> Any:
        """M8: Robustly extract and parse a JSON object/array from LLM text.

        Strips ```json fences, then tries a direct parse before falling back
        to a greedy brace/bracket regex. Raises ValueError on failure so callers
        can trigger a retry.

        Args:
            response: Raw LLM text.
            array: If True, target a top-level JSON array; else a JSON object.

        Returns:
            Parsed JSON (dict or list).
        """
        import re as _re

        if not response:
            raise ValueError("Empty response")

        text = response.strip()
        # Strip code fences if present
        fence = _re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
        if fence:
            text = fence.group(1).strip()

        # Try direct parse first
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        pattern = r"\[[\s\S]*\]" if array else r"\{[\s\S]*\}"
        match = _re.search(pattern, text)
        if not match:
            raise ValueError("No JSON found in response")
        return json.loads(match.group())

    def _call_llm_json(
        self,
        user_content: str,
        schema_hint: str = "",
        array: bool = False,
        system_content: Optional[str] = None,
    ) -> Any:
        """M8: Call the LLM and parse JSON, retrying ONCE on parse failure.

        The API-level retry in the client handles transport errors; this adds a
        parse-level retry: when the model returns unparseable text, we re-call it
        once with a corrective instruction before giving up.

        Args:
            user_content: User message.
            schema_hint: Optional schema/format reminder injected into the retry.
            array: Whether the expected top-level JSON is an array.
            system_content: Optional system override.

        Returns:
            Parsed JSON (dict or list).

        Raises:
            ValueError: If both the initial call and the retry fail to parse.
        """
        response = self._call_llm(user_content, system_content)
        try:
            return self.extract_json(response, array=array)
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(
                f"[{self.name}] JSON parse failed ({e}); retrying once with "
                f"corrective instruction"
            )

        corrective = (
            "你上一次的输出不是合法的 JSON，无法被解析。"
            "请只输出一个" + ("JSON 数组" if array else "JSON 对象") +
            "，不要包含任何解释文字、markdown 代码块标记或多余内容。"
        )
        if schema_hint:
            corrective += f"\n必须严格符合以下格式：\n{schema_hint}"
        retry_prompt = f"{user_content}\n\n{corrective}"

        response = self._call_llm(retry_prompt, system_content)
        return self.extract_json(response, array=array)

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
        import time as _time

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

        # P0: Agent-level timing
        agent_start = _time.perf_counter()
        total_tool_calls = 0

        # P0-2: 按 TaskType 路由 reasoning_effort（ReAct 循环中带 tools 时不设 effort）
        effort = _EFFORT_BY_TASK.get(self.task_type) if self.task_type else None

        # ReAct loop
        max_rounds = effective_max_rounds
        for round_idx in range(max_rounds):
            logger.debug(
                f"[{self.name}] ReAct round {round_idx + 1}/{max_rounds}, "
                f"{len(messages)} messages"
            )

            response = self.llm.chat(
                messages, temperature=self.temperature, tools=tools_schema,
                reasoning_effort=None,  # ReAct 带 tools 时不设 effort
            )

            # If no tool calls, we're done
            if not response.tool_calls:
                final_content = response.content
                # Update memory with final result
                self.memory.append(Message(role="user", content=user_content))
                self.memory.append(Message(role="assistant", content=final_content))
                elapsed_ms = round((_time.perf_counter() - agent_start) * 1000, 1)
                logger.info(
                    f"[{self.name}] ReAct completed after {round_idx + 1} round(s), "
                    f"no more tool calls, elapsed={elapsed_ms}ms, tool_calls={total_tool_calls}"
                )
                # P0: Write agent timing trace
                self._emit_agent_timing(
                    elapsed_ms, total_tool_calls, round_idx + 1, response.usage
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
                total_tool_calls += 1
                logger.info(
                    f"[{self.name}] Calling tool '{tc.name}' "
                    f"(round {round_idx + 1})"
                )
                result = registry.execute_tool(tc.name, tc.arguments)

                # P0-1: 论文类工具结果收集到 _collected_papers
                if tc.name in ToolRegistry.PAPER_TOOLS:
                    try:
                        papers = json.loads(result)
                        if isinstance(papers, list):
                            self._collected_papers.extend(papers)
                    except (json.JSONDecodeError, TypeError):
                        pass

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
        response = self.llm.chat(messages, temperature=self.temperature, reasoning_effort=effort)
        final_content = response.content

        self.memory.append(Message(role="user", content=user_content))
        self.memory.append(Message(role="assistant", content=final_content))

        elapsed_ms = round((_time.perf_counter() - agent_start) * 1000, 1)
        self._emit_agent_timing(
            elapsed_ms, total_tool_calls, max_rounds, response.usage
        )

        return final_content

    def _emit_agent_timing(
        self,
        elapsed_ms: float,
        tool_calls: int,
        rounds: int,
        usage: Optional[dict] = None,
    ) -> None:
        """Write agent-level timing trace to timing_trace.jsonl."""
        from ideaspark.config.settings import get_settings
        settings = get_settings()
        if not settings.timing_trace_enabled:
            return
        try:
            from ideaspark.graph.nodes import _append_timing_trace
            _append_timing_trace({
                "agent": self.name,
                "elapsed_ms": elapsed_ms,
                "tool_calls": tool_calls,
                "react_rounds": rounds,
                "token_usage": usage,
            })
        except Exception as e:
            logger.debug(f"Failed to emit agent timing: {e}")
    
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

    def _build_optional_prompt_sections(self) -> str:
        """H5: Build and append optional prompt sections defined in the YAML.

        The prompt YAMLs may define rich auxiliary sections (scoring_rubric,
        few_shot_examples, complexity_guidelines, reference_modules) that the
        base template assembly otherwise ignores. This helper renders any
        present sections into a single clearly-delimited string appended to
        the system prompt. Robust to absent keys (returns "").
        """
        cfg = self.prompt_config or {}
        parts: list[str] = []

        rubric = cfg.get("scoring_rubric")
        if rubric:
            parts.append("## 评分标准\n" + self._format_scoring_rubric(rubric))

        examples = self.get_few_shot_examples()
        if examples:
            parts.append("## 示例\n" + self._format_few_shot_examples(examples))

        guidelines = cfg.get("complexity_guidelines")
        if guidelines:
            parts.append("## 复杂度评估指引\n" + self._format_kv_section(guidelines))

        ref_modules = cfg.get("reference_modules")
        if ref_modules:
            parts.append("## 参考模块\n" + self._format_reference_modules(ref_modules))

        if not parts:
            return ""
        return "\n\n" + "\n\n".join(parts)

    @staticmethod
    def _format_kv_section(data: Any) -> str:
        """Format a flat mapping (or list) into '- key: value' lines."""
        lines: list[str] = []
        if isinstance(data, dict):
            for key, value in data.items():
                lines.append(f"- {key}: {value}")
        elif isinstance(data, list):
            for item in data:
                lines.append(f"- {item}")
        else:
            lines.append(str(data))
        return "\n".join(lines)

    def _format_scoring_rubric(self, rubric: Any) -> str:
        """Format a nested scoring rubric (dimension -> {score: desc})."""
        if not isinstance(rubric, dict):
            return self._format_kv_section(rubric)
        lines: list[str] = []
        for dimension, levels in rubric.items():
            lines.append(f"### {dimension}")
            if isinstance(levels, dict):
                for score in sorted(levels.keys(), reverse=True):
                    lines.append(f"- {score}分: {levels[score]}")
            else:
                lines.append(self._format_kv_section(levels))
        return "\n".join(lines)

    @staticmethod
    def _format_few_shot_examples(examples: list) -> str:
        """Format few-shot examples (list of {input, output}) for the prompt."""
        lines: list[str] = []
        for i, ex in enumerate(examples, 1):
            lines.append(f"### 示例 {i}")
            if isinstance(ex, dict):
                inp = ex.get("input", "")
                out = ex.get("output", "")
                if inp:
                    lines.append(f"输入:\n{str(inp).strip()}")
                if out:
                    lines.append(f"输出:\n{str(out).strip()}")
                # Render any other keys generically
                for k, v in ex.items():
                    if k in ("input", "output"):
                        continue
                    lines.append(f"{k}:\n{str(v).strip()}")
            else:
                lines.append(str(ex).strip())
        return "\n".join(lines)


    def clear_memory(self) -> None:
        """Clear conversation memory."""
        self.memory = []
        self._collected_papers = []

    def get_collected_papers(self) -> list[dict]:
        """Return papers discovered during Agent ReAct tool calls.
        
        Callers (e.g. nodes.py) can merge these into state.retrieved_papers
        so that Agent-discovered references persist to the final proposal.
        """
        return self._collected_papers

    def get_few_shot_examples(self) -> list[dict]:
        """Get few-shot examples from prompt config."""
        return self.prompt_config.get("few_shot_examples", [])
