"""Tool Registry for IdeaSpark Agentic Search.

Defines a unified tool interface that allows Agents to autonomously call
search tools (like Claude Code does) during their reasoning process.
"""

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


@dataclass
class ToolAvailabilitySummary:
    """Summary of tool availability status for an agent.

    Attributes:
        available: Fully available tools (all config present)
        degraded: Tools that work but with limitations (tool_name, missing_config_keys)
        disabled: Tools that are completely unavailable (tool_name, reason)
    """

    available: list[str] = field(default_factory=list)
    degraded: list[tuple[str, list[str]]] = field(default_factory=list)
    disabled: list[tuple[str, str]] = field(default_factory=list)

    @property
    def has_any_external_tool(self) -> bool:
        """Whether any external (non-local) tool is available or degraded."""
        local_tools = {"search_local_kb", "search_memory", "search_arxiv", "search_web_free", "extract_content"}
        external_available = [t for t in self.available if t not in local_tools]
        external_degraded = [t for t, _ in self.degraded if t not in local_tools]
        return bool(external_available or external_degraded)

    @property
    def all_external_degraded(self) -> bool:
        """Whether ALL external tools are in degraded state (no key configured).

        Note: With OpenAlex fallback and DuckDuckGo fallback, search_papers/
        search_web/find_similar_papers are always at least partially available,
        and search_arxiv/search_web_free/search_memory are always fully available.
        So this should rarely be True now.
        """
        local_tools = {"search_local_kb", "search_memory", "search_arxiv", "search_web_free", "extract_content"}
        external_available = [t for t in self.available if t not in local_tools]
        return not external_available and bool(self.degraded)

    @property
    def suggested_max_rounds(self) -> int:
        """Suggested max tool rounds based on availability.

        Fewer rounds when tools are limited to avoid wasting tokens on rate-limited calls.
        """
        if not self.has_any_external_tool:
            return 2  # Only local KB, two rounds is enough
        if self.all_external_degraded:
            return 3  # All external tools rate-limited, be conservative
        # If key search tools (papers, code) are degraded, slightly reduce rounds
        degraded_names = {name for name, _ in self.degraded}
        core_degraded = degraded_names & {"search_papers", "search_code", "find_similar_papers"}
        if len(core_degraded) >= 2:
            return 4  # Multiple core tools are rate-limited
        return 6  # Normal

    def build_degradation_hint(self) -> str:
        """Build a hint string for the LLM about tool limitations.

        Returns empty string if everything is fully available.
        """
        if not self.degraded and not self.disabled:
            return ""

        hints = []
        if self.degraded:
            degraded_names = [name for name, _ in self.degraded]
            hints.append(
                f"⚠ 以下工具未配置API Key，有严格速率限制，请节制调用: "
                f"{', '.join(degraded_names)}"
            )

        if not self.has_any_external_tool:
            hints.append(
                "⚠ 当前无可用的外部搜索工具（缺少API Key），"
                "请仅使用本地知识库(search_local_kb)，并基于已有信息进行推理。"
            )
        elif self.all_external_degraded:
            hints.append(
                "⚠ 除论文搜索(OpenAlex免费兜底)外，其他外部工具均受限。"
                "建议：优先使用 search_papers 和 search_local_kb。"
            )

        return "\n".join(hints)


@dataclass
class ToolDefinition:
    """Definition of a tool that agents can call.

    Attributes:
        name: Unique tool name (e.g. "search_papers", "search_code")
        description: Human-readable description for the LLM to understand when to use the tool
        parameters: JSON Schema describing the tool's input parameters
        execute: The actual function to call when the tool is invoked
        allowed_agents: If set, only these agent types can use this tool. Empty = all agents.
        priority: Tool priority per agent (lower number = higher priority, shown first to LLM).
                  Default is 10 (medium). Range: 1 (must-use core tool) to 20 (rarely needed).
        requires_config: List of Settings field names that MUST be non-empty for this tool to
                         be available. If any required config is missing, the tool is completely
                         hidden from all agents. Use for hard dependencies (e.g. Tavily needs API key).
        prefers_config: List of Settings field names that SHOULD be set for optimal performance.
                        If missing, the tool is still available but gets a priority penalty (+5),
                        pushing it lower in the list. Use for soft dependencies (e.g. GitHub token
                        improves rate limits but tool works without it).
    """

    name: str
    description: str
    parameters: dict
    execute: Callable[..., str]
    allowed_agents: list[str] = field(default_factory=list)
    priority: int = 10
    requires_config: list[str] = field(default_factory=list)
    prefers_config: list[str] = field(default_factory=list)

    def to_openai_schema(self) -> dict:
        """Convert to OpenAI function-calling tools format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Registry that manages all available search tools for agents.

    Usage:
        registry = ToolRegistry()
        registry.register(tool_definition)
        tools = registry.get_tools_for_agent("IdeationAgent")
        result = registry.execute_tool("search_papers", {"query": "...", "limit": 5})
    """

    _instance: Optional["ToolRegistry"] = None

    def __init__(self):
        self._tools: dict[str, ToolDefinition] = {}

    @classmethod
    def get_instance(cls) -> "ToolRegistry":
        """Get the singleton ToolRegistry instance."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls):
        """Reset the singleton (useful for testing)."""
        cls._instance = None

    def register(self, tool: ToolDefinition) -> None:
        """Register a tool in the registry.

        Args:
            tool: ToolDefinition to register
        """
        if tool.name in self._tools:
            logger.warning(f"Tool '{tool.name}' already registered, overwriting.")
        self._tools[tool.name] = tool
        logger.debug(f"Registered tool: {tool.name}")

    def unregister(self, name: str) -> None:
        """Remove a tool from the registry."""
        self._tools.pop(name, None)

    def get_tool(self, name: str) -> Optional[ToolDefinition]:
        """Get a tool by name."""
        return self._tools.get(name)

    def get_all_tools(self) -> list[ToolDefinition]:
        """Get all registered tools."""
        return list(self._tools.values())

    def get_tools_for_agent(self, agent_type: str) -> list[ToolDefinition]:
        """Get tools available for a specific agent type, sorted by priority.

        Tools with effective priority >= 99 are considered disabled and excluded.
        Tools with missing required config (API keys) are excluded.
        Tools with missing preferred config get a priority penalty (+5).

        Args:
            agent_type: The agent class name (e.g. "IdeationAgent")

        Returns:
            List of tools the agent is allowed to use, sorted by priority (highest first)
        """
        tools = []
        for tool in self._tools.values():
            if not tool.allowed_agents or agent_type in tool.allowed_agents:
                # Apply agent-specific priority override if available
                effective_priority = self._get_agent_priority(agent_type, tool)
                # Skip disabled tools (priority >= 99)
                if effective_priority >= 99:
                    continue
                # Skip tools with missing required config (hard dependency)
                if not self._check_tool_config(tool):
                    continue
                # Apply priority penalty for missing preferred config (soft dependency)
                if not self._check_tool_preferred_config(tool):
                    effective_priority += 5  # Demote but don't hide
                tools.append((effective_priority, tool))
        # Sort by priority (lower number = higher priority = listed first)
        tools.sort(key=lambda x: x[0])
        return [t for _, t in tools]

    def _get_agent_priority(self, agent_type: str, tool: ToolDefinition) -> int:
        """Get effective priority of a tool for a specific agent.

        Uses AGENT_TOOL_PRIORITIES override if defined, otherwise falls back
        to the tool's default priority.
        """
        agent_overrides = AGENT_TOOL_PRIORITIES.get(agent_type, {})
        return agent_overrides.get(tool.name, tool.priority)

    @staticmethod
    def _check_tool_config(tool: ToolDefinition) -> bool:
        """Check if all required config fields for a tool are available.

        Returns True if tool has no config requirements or all required
        config fields are non-empty in current settings.
        """
        if not tool.requires_config:
            return True

        from ideaspark.config.settings import get_settings
        settings = get_settings()

        for config_key in tool.requires_config:
            value = getattr(settings, config_key, "")
            if not value:
                logger.debug(
                    f"Tool '{tool.name}' unavailable: "
                    f"config '{config_key}' not set"
                )
                return False
        return True

    @staticmethod
    def _check_tool_preferred_config(tool: ToolDefinition) -> bool:
        """Check if preferred config fields are set (soft dependency).

        Returns True if all preferred configs are set.
        Returns False if any preferred config is missing (tool still works
        but may have degraded performance, e.g. rate-limited).
        """
        if not tool.prefers_config:
            return True

        from ideaspark.config.settings import get_settings
        settings = get_settings()

        for config_key in tool.prefers_config:
            value = getattr(settings, config_key, "")
            if not value:
                return False
        return True

    def get_openai_tools_schema(self, tools: Optional[list[ToolDefinition]] = None) -> list[dict]:
        """Convert tools to OpenAI function-calling format.

        Args:
            tools: Specific tools to convert. If None, converts all registered tools.

        Returns:
            List of tool schemas in OpenAI format
        """
        if tools is None:
            tools = self.get_all_tools()
        return [tool.to_openai_schema() for tool in tools]

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> str:
        """Execute a tool by name with given arguments.

        Args:
            name: Tool name to execute
            arguments: Arguments to pass to the tool

        Returns:
            String result from the tool execution

        Raises:
            ValueError: If tool is not found
        """
        tool = self._tools.get(name)
        if tool is None:
            error_msg = f"Tool '{name}' not found. Available tools: {list(self._tools.keys())}"
            logger.error(error_msg)
            return json.dumps({"error": error_msg})

        try:
            logger.info(f"Executing tool '{name}' with args: {_truncate_args(arguments)}")
            result = tool.execute(**arguments)

            # Ensure result is a string
            if not isinstance(result, str):
                result = json.dumps(result, ensure_ascii=False, default=str)

            logger.debug(f"Tool '{name}' returned {len(result)} chars")
            return result

        except Exception as e:
            error_msg = f"Tool '{name}' execution failed: {type(e).__name__}: {str(e)}"
            logger.error(error_msg, exc_info=True)
            return json.dumps({"error": error_msg})

    def has_tools(self) -> bool:
        """Check if any tools are registered."""
        return len(self._tools) > 0

    def get_tool_availability_summary(self, agent_type: str) -> "ToolAvailabilitySummary":
        """Get a summary of tool availability for a specific agent.

        Classifies tools into fully available, degraded (missing preferred config),
        and disabled (missing required config or priority >= 99) categories.

        Args:
            agent_type: The agent class name (e.g. "IdeationAgent")

        Returns:
            ToolAvailabilitySummary with classified tools and recommendations
        """
        from ideaspark.config.settings import get_settings
        settings = get_settings()

        available: list[str] = []
        degraded: list[tuple[str, list[str]]] = []  # (tool_name, missing_keys)
        disabled: list[tuple[str, str]] = []  # (tool_name, reason)

        for tool in self._tools.values():
            # Check agent access
            if tool.allowed_agents and agent_type not in tool.allowed_agents:
                continue

            effective_priority = self._get_agent_priority(agent_type, tool)
            if effective_priority >= 99:
                disabled.append((tool.name, "该Agent已禁用此工具"))
                continue

            # Check hard requirement
            if tool.requires_config:
                missing = [k for k in tool.requires_config if not getattr(settings, k, "")]
                if missing:
                    disabled.append((tool.name, f"缺少必需配置: {', '.join(missing)}"))
                    continue

            # Check soft preference
            if tool.prefers_config:
                missing = [k for k in tool.prefers_config if not getattr(settings, k, "")]
                if missing:
                    degraded.append((tool.name, missing))
                    continue

            available.append(tool.name)

        return ToolAvailabilitySummary(
            available=available,
            degraded=degraded,
            disabled=disabled,
        )


# ============================================================================
# Agent-specific tool priority overrides
# ============================================================================
#
# Priority levels:
#   1-3  = Core (primary tools, Agent almost always needs these)
#   4-7  = Standard (useful secondary tools)
#   8-12 = Low (rarely needed, only for edge cases)
#   99   = Disabled (tool exists in registry but effectively hidden for this agent)
#
# If an agent is not listed here, tools use their default priority.
# If a tool is not listed for an agent, it uses the tool's default priority.

AGENT_TOOL_PRIORITIES: dict[str, dict[str, int]] = {
    "IdeationAgent": {
        # Layer 1: 长期记忆优先 - 避免重复失败方向
        "search_memory": 1,
        # Layer 2: 学术检索
        "search_papers": 2,
        "search_local_kb": 3,
        "find_similar_papers": 4,
        "search_arxiv": 5,
        # Standard: 了解方法和 SOTA
        "search_methods": 6,
        "search_sota": 7,
        # Low: 偶尔需要网页搜索
        "search_web": 9,
        "search_web_free": 10,
        # Disabled: 创意阶段不需要代码搜索
        "search_code": 99,
        "extract_content": 99,
    },
    "ReviewerAgent": {
        # Core: 验证论文新颖性和引用
        "search_papers": 1,
        "find_similar_papers": 2,
        "search_arxiv": 3,
        "search_memory": 4,
        "search_local_kb": 5,
        # Standard: 核实 SOTA 数据
        "search_sota": 6,
        # Low: 辅助验证
        "search_web": 8,
        "search_web_free": 9,
        # Disabled: 评审不需要代码搜索和方法搜索
        "search_code": 99,
        "search_methods": 99,
        "extract_content": 99,
    },
    "PlanningAgent": {
        # Core: 实验规划需要 SOTA 基线和代码参考
        "search_sota": 1,
        "search_code": 2,
        "search_papers": 3,
        # Standard: 补充信息
        "search_web": 5,
        "search_web_free": 6,
        "search_methods": 7,
        "search_memory": 8,
        # Low: 规划阶段较少直接用本地库或相似论文
        "search_local_kb": 9,
        "find_similar_papers": 10,
        "search_arxiv": 11,
        "extract_content": 12,
    },
    "CodeCheckerAgent": {
        # Core: 验证代码实现是否存在
        "search_code": 1,
        # Standard: 确认技术方案成熟度
        "search_web": 3,
        "search_web_free": 4,
        "search_methods": 5,
        "extract_content": 6,
        # Low: 可行性检查偶尔参考论文
        "search_papers": 9,
        # Disabled: 可行性检查不需要这些
        "search_sota": 99,
        "search_local_kb": 99,
        "find_similar_papers": 99,
        "search_memory": 99,
        "search_arxiv": 99,
    },
    "TrendAgent": {
        # Core: 趋势发现优先 arXiv 前沿
        "search_arxiv": 1,
        "search_web": 2,
        "search_web_free": 3,
        "search_papers": 5,
        "search_memory": 6,
        # Standard: 补充 SOTA 信息
        "search_sota": 7,
        "search_methods": 8,
        # Low
        "search_local_kb": 9,
        "extract_content": 10,
        # Disabled
        "search_code": 99,
        "find_similar_papers": 99,
    },
}


def _truncate_args(args: dict, max_len: int = 100) -> str:
    """Truncate arguments for logging."""
    parts = []
    for k, v in args.items():
        v_str = str(v)
        if len(v_str) > max_len:
            v_str = v_str[:max_len] + "..."
        parts.append(f"{k}={v_str}")
    return ", ".join(parts)
