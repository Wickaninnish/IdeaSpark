"""Search Toolkit - Unified search facade for IdeaSpark Agentic Search.

Registers all available search tools into the ToolRegistry so that
agents can autonomously call them during their reasoning process.

This module is the single entry point for initializing the agentic search
capabilities. Call `initialize_search_tools()` at application startup.
"""

import json
import logging
from datetime import datetime
from typing import Optional

from ideaspark.tools.tool_registry import ToolDefinition, ToolRegistry

logger = logging.getLogger(__name__)

# arXiv 熔断器状态 — 连续失败后跳过后续调用，避免浪费时间
_arxiv_circuit_open: bool = False
_arxiv_fail_count: int = 0
_ARXIV_CIRCUIT_THRESHOLD: int = 3  # 连续3次失败后熔断


def _current_year() -> int:
    """Return the current year for dynamic year filtering."""
    return datetime.now().year


def _format_paper(p, abstract_len: int = 300) -> dict:
    """Format a paper result into a standardized dict."""
    return {
        "title": p.title,
        "authors": p.authors[:3],
        "year": p.year,
        "venue": p.venue,
        "citations": p.citation_count,
        "abstract": (p.abstract or "")[:abstract_len],
        "url": p.url,
    }


# ============================================================================
# Tool execution functions (thin wrappers around actual clients)
# ============================================================================


def _search_papers(query: str, limit: int = 5, year_start: int = 2021) -> str:
    """Search academic papers - auto-selects best available backend.

    Strategy:
    - Has Semantic Scholar API Key -> use Semantic Scholar (richer metadata)
    - No Semantic Scholar Key -> use OpenAlex (free, generous rate limits)
    """
    from ideaspark.config.settings import get_settings

    settings = get_settings()

    if settings.semantic_scholar_api_key:
        return _search_papers_semantic_scholar(query, limit, year_start)
    else:
        return _search_papers_openalex(query, limit, year_start)


def _search_papers_semantic_scholar(query: str, limit: int = 5, year_start: int = 2021) -> str:
    """Search academic papers via Semantic Scholar."""
    from ideaspark.tools.semantic_scholar import SemanticScholarClient

    try:
        client = SemanticScholarClient()
        year_filter = f"{year_start}-{_current_year()}"
        papers = client.search_papers(query=query, limit=limit, year=year_filter)
        client.close()

        return json.dumps([_format_paper(p) for p in papers], ensure_ascii=False)

    except Exception as e:
        logger.error(f"search_papers (Semantic Scholar) failed: {e}")
        # Fallback to OpenAlex on Semantic Scholar failure
        logger.info("Falling back to OpenAlex...")
        return _search_papers_openalex(query, limit, year_start)


def _search_papers_openalex(query: str, limit: int = 5, year_start: int = 2021) -> str:
    """Search academic papers via OpenAlex (free, no API key required)."""
    from ideaspark.tools.openalex import OpenAlexClient

    try:
        client = OpenAlexClient()
        year_filter = f"{year_start}-{_current_year()}"
        papers = client.search_papers(query=query, limit=limit, year=year_filter)
        client.close()

        return json.dumps([_format_paper(p) for p in papers], ensure_ascii=False)

    except Exception as e:
        logger.error(f"search_papers (OpenAlex) failed: {e}")
        return json.dumps({"error": str(e)})


def _search_web(query: str, limit: int = 5) -> str:
    """Search the web for academic content via Tavily, with DuckDuckGo fallback."""
    from ideaspark.config.settings import get_settings

    settings = get_settings()
    
    # Try Tavily first if key is available
    if settings.tavily_api_key:
        try:
            from ideaspark.tools.tavily_search import TavilyClient

            client = TavilyClient()
            papers = client.search_papers(query=query, max_results=limit)
            client.close()

            results = []
            for p in papers:
                results.append({
                    "title": p.title,
                    "year": p.year,
                    "venue": p.venue,
                    "abstract": (p.abstract or "")[:300],
                    "url": p.url,
                })

            return json.dumps(results, ensure_ascii=False)

        except Exception as e:
            logger.warning(f"search_web (Tavily) failed: {e}, falling back to DuckDuckGo...")
    
    # Fallback: DuckDuckGo (free, no API key needed)
    if settings.duckduckgo_enabled:
        try:
            from ideaspark.tools.duckduckgo_search import DuckDuckGoClient

            client = DuckDuckGoClient()
            results = client.search_academic(query=query, max_results=limit)
            return json.dumps(results, ensure_ascii=False)

        except Exception as e:
            logger.error(f"search_web (DuckDuckGo fallback) failed: {e}")
            return json.dumps({"error": str(e)})
    
    return json.dumps({"error": "No web search backend available (Tavily key missing, DuckDuckGo disabled)"})


def _search_code(query: str, language: str = "python", limit: int = 5) -> str:
    """Search code repositories on GitHub."""
    from ideaspark.tools.github_search import GitHubSearchClient

    try:
        client = GitHubSearchClient()
        repos = client.search_repositories(query=query, language=language, limit=limit)
        client.close()

        return json.dumps(repos, ensure_ascii=False)

    except Exception as e:
        logger.error(f"search_code failed: {e}")
        return json.dumps({"error": str(e)})


def _search_sota(task: str, dataset: str = "", limit: int = 10) -> str:
    """Search SOTA results on Papers With Code."""
    from ideaspark.tools.paperswithcode import PapersWithCodeClient

    try:
        client = PapersWithCodeClient()
        results = client.get_sota(task=task, dataset=dataset, limit=limit)
        client.close()

        return json.dumps(results, ensure_ascii=False)

    except Exception as e:
        logger.error(f"search_sota failed: {e}")
        return json.dumps({"error": str(e)})


def _search_local_kb(query: str, top_k: int = 5) -> str:
    """Search the local vector store (ChromaDB cache)."""
    try:
        # P1-3: 复用全局单例，避免每次调用都重新加载 SentenceTransformer
        from ideaspark.graph.nodes import get_vector_store

        store = get_vector_store()
        results = store.hybrid_search(query=query, top_k=top_k)

        formatted = []
        for r in results:
            metadata = r.get("metadata", {})
            formatted.append({
                "title": metadata.get("title", ""),
                "year": metadata.get("year", 0),
                "venue": metadata.get("venue", ""),
                "citations": metadata.get("citation_count", 0),
                "similarity": round(r.get("combined_score", r.get("similarity", 0)), 3),
                "content": (r.get("document", ""))[:300],
            })

        return json.dumps(formatted, ensure_ascii=False)

    except Exception as e:
        logger.error(f"search_local_kb failed: {e}")
        return json.dumps({"error": str(e)})


def _find_similar_papers(paper_id: str, limit: int = 5) -> str:
    """Find papers similar to a given paper - auto-selects backend.

    Strategy:
    - Has Semantic Scholar API Key -> use Semantic Scholar recommendations
    - No Semantic Scholar Key -> use OpenAlex related_works
    """
    from ideaspark.config.settings import get_settings

    settings = get_settings()

    if settings.semantic_scholar_api_key:
        return _find_similar_papers_semantic_scholar(paper_id, limit)
    else:
        return _find_similar_papers_openalex(paper_id, limit)


def _find_similar_papers_semantic_scholar(paper_id: str, limit: int = 5) -> str:
    """Find similar papers via Semantic Scholar.

    On failure (429, 405, etc.), automatically falls back to OpenAlex.
    """
    from ideaspark.tools.semantic_scholar import SemanticScholarClient

    try:
        client = SemanticScholarClient()
        papers = client.find_similar_papers(paper_id=paper_id, limit=limit)
        client.close()

        if papers:
            return json.dumps([_format_paper(p) for p in papers], ensure_ascii=False)

        # 空结果也回退到 OpenAlex
        logger.info("S2 returned empty results for similar papers, falling back to OpenAlex...")
        return _find_similar_papers_openalex(paper_id, limit)

    except Exception as e:
        logger.error(f"find_similar_papers (Semantic Scholar) failed: {e}")
        # Fallback to OpenAlex
        logger.info("Falling back to OpenAlex for similar papers...")
        return _find_similar_papers_openalex(paper_id, limit)


def _find_similar_papers_openalex(paper_id: str, limit: int = 5) -> str:
    """Find similar papers via OpenAlex related_works."""
    from ideaspark.tools.openalex import OpenAlexClient

    try:
        client = OpenAlexClient()
        papers = client.find_similar_papers(paper_id=paper_id, limit=limit)
        client.close()

        return json.dumps([_format_paper(p) for p in papers], ensure_ascii=False)

    except Exception as e:
        logger.error(f"find_similar_papers (OpenAlex) failed: {e}")
        return json.dumps({"error": str(e)})


def _search_methods(query: str, limit: int = 5) -> str:
    """Search methods/models on Papers With Code."""
    from ideaspark.tools.paperswithcode import PapersWithCodeClient

    try:
        client = PapersWithCodeClient()
        methods = client.get_methods(query=query, limit=limit)
        client.close()

        return json.dumps(methods, ensure_ascii=False)

    except Exception as e:
        logger.error(f"search_methods failed: {e}")
        return json.dumps({"error": str(e)})


def _search_arxiv(query: str, limit: int = 10, categories: Optional[list] = None) -> str:
    """Search arXiv for latest preprints."""
    global _arxiv_circuit_open, _arxiv_fail_count

    if _arxiv_circuit_open:
        logger.info("arXiv circuit breaker open — skipping search")
        return json.dumps([])

    from ideaspark.config.settings import get_settings
    from ideaspark.tools.arxiv_search import ArxivClient

    try:
        settings = get_settings()
        client = ArxivClient()
        cats = categories or settings.arxiv_categories
        papers = client.search_papers(query=query, limit=limit, categories=cats)

        # 成功则重置失败计数
        _arxiv_fail_count = 0

        results = []
        for p in papers:
            results.append({
                "title": p.title,
                "authors": p.authors[:3],
                "year": p.year,
                "venue": p.venue,
                "abstract": (p.abstract or "")[:300],
                "url": p.url,
                "pdf_url": p.pdf_url,
            })

        return json.dumps(results, ensure_ascii=False)

    except Exception as e:
        _arxiv_fail_count += 1
        logger.error(f"search_arxiv failed ({_arxiv_fail_count}/{_ARXIV_CIRCUIT_THRESHOLD}): {e}")
        if _arxiv_fail_count >= _ARXIV_CIRCUIT_THRESHOLD:
            _arxiv_circuit_open = True
            logger.warning(
                "arXiv circuit breaker OPEN — skipping all future arXiv calls this session"
            )
        return json.dumps({"error": str(e)})


def _search_web_free(query: str, limit: int = 10) -> str:
    """Search the web for free using DuckDuckGo (no API key needed)."""
    from ideaspark.tools.duckduckgo_search import DuckDuckGoClient

    try:
        client = DuckDuckGoClient()
        results = client.search(query=query, max_results=limit)
        return json.dumps(results, ensure_ascii=False)

    except Exception as e:
        logger.error(f"search_web_free failed: {e}")
        return json.dumps({"error": str(e)})


def _extract_content(url: str) -> str:
    """Extract main content from a web page URL using trafilatura."""
    from ideaspark.tools.content_extractor import ContentExtractor

    try:
        extractor = ContentExtractor()
        content = extractor.extract_from_url(url)
        if content:
            # Truncate for LLM consumption
            return json.dumps({"url": url, "content": content[:3000]}, ensure_ascii=False)
        else:
            return json.dumps({"url": url, "error": "Failed to extract content"})

    except Exception as e:
        logger.error(f"extract_content failed: {e}")
        return json.dumps({"error": str(e)})


def _search_memory(query: str, memory_type: Optional[str] = None, top_k: int = 5, **kwargs) -> str:
    """Search the self-growing research memory (multi-type)."""
    from ideaspark.models import MemoryType

    # Accept 'limit' as alias for 'top_k' (LLM sometimes uses this name)
    if "limit" in kwargs:
        top_k = int(kwargs["limit"])

    try:
        # P1-3: 复用全局单例，避免每次调用都重新加载 SentenceTransformer
        from ideaspark.graph.nodes import get_vector_store

        store = get_vector_store()
        mt = None
        if memory_type:
            try:
                mt = MemoryType(memory_type)
            except ValueError:
                pass

        results = store.retrieve_memory(query=query, top_k=top_k, memory_type=mt)

        formatted = []
        for r in results:
            metadata = r.get("metadata", {})
            formatted.append({
                "entry_id": r.get("entry_id", ""),
                "memory_type": metadata.get("memory_type", ""),
                "content": (r.get("document", ""))[:500],
                "similarity": round(r.get("similarity", 0), 3),
                "source": metadata.get("source", ""),
                "timestamp": metadata.get("timestamp", ""),
            })

        return json.dumps(formatted, ensure_ascii=False)

    except Exception as e:
        logger.error(f"search_memory failed: {e}")
        return json.dumps({"error": str(e)})


# ============================================================================
# Tool Definitions
# ============================================================================

SEARCH_PAPERS_TOOL = ToolDefinition(
    name="search_papers",
    description=(
        "搜索学术论文。检索与查询相关的学术论文，"
        "返回标题、作者、摘要、引用量等信息。当你需要了解某个研究方向的相关工作、"
        "验证想法的新颖性、或查找特定技术的论文时使用。"
        "（后端自动选择：有Semantic Scholar Key用S2，否则用OpenAlex免费搜索）"
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "搜索查询词，如 'building extraction boundary refinement diffusion'",
            },
            "limit": {
                "type": "integer",
                "description": "最大返回结果数量",
                "default": 5,
            },
            "year_start": {
                "type": "integer",
                "description": "论文年份起始过滤",
                "default": 2021,
            },
        },
        "required": ["query"],
    },
    execute=_search_papers,
    allowed_agents=[],  # Available to all; priority controls per-agent ordering
    priority=5,
    # No prefers_config needed: OpenAlex provides free fallback
)

SEARCH_WEB_TOOL = ToolDefinition(
    name="search_web",
    description=(
        "网页搜索（学术为主）。优先使用 Tavily 搜索引擎，无 Key 时自动降级到 DuckDuckGo。"
        "查找学术论文、技术博客、预印本等网络资源。当 Semantic Scholar 结果不足时使用。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "搜索查询词",
            },
            "limit": {
                "type": "integer",
                "description": "最大返回结果数量",
                "default": 5,
            },
        },
        "required": ["query"],
    },
    execute=_search_web,
    allowed_agents=[],
    priority=8,  # Secondary tool for most agents
    prefers_config=["tavily_api_key"],  # Prefers Tavily key, but DuckDuckGo fallback available
)

SEARCH_CODE_TOOL = ToolDefinition(
    name="search_code",
    description=(
        "搜索开源代码仓库。在 GitHub 上搜索相关的代码实现和开源项目。"
        "当你需要确认某种方法是否有开源实现、查找参考代码、或评估技术可行性时使用。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "搜索查询词，如 'SAM remote sensing building segmentation'",
            },
            "language": {
                "type": "string",
                "description": "编程语言过滤",
                "default": "python",
            },
            "limit": {
                "type": "integer",
                "description": "最大返回结果数量",
                "default": 5,
            },
        },
        "required": ["query"],
    },
    execute=_search_code,
    allowed_agents=[],
    priority=7,  # Important for CodeChecker/Planning, lower for others
    prefers_config=["github_token"],  # Works without, but rate-limited (10 req/min)
)

SEARCH_SOTA_TOOL = ToolDefinition(
    name="search_sota",
    description=(
        "查询 SOTA 排行榜。从 Papers With Code 获取某个任务/数据集的最新 "
        "state-of-the-art 结果。当你需要了解某个任务的当前最佳性能、"
        "选择实验基线、或评估想法的提升空间时使用。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "task": {
                "type": "string",
                "description": "任务名称，如 'semantic-segmentation', 'building-extraction'",
            },
            "dataset": {
                "type": "string",
                "description": "数据集名称（可选），如 'inria-aerial', 'whu-building'",
                "default": "",
            },
            "limit": {
                "type": "integer",
                "description": "最大返回结果数量",
                "default": 10,
            },
        },
        "required": ["task"],
    },
    execute=_search_sota,
    allowed_agents=[],
    priority=6,  # Important for Planning, secondary for others
)

SEARCH_LOCAL_KB_TOOL = ToolDefinition(
    name="search_local_kb",
    description=(
        "搜索本地知识库。从本地向量数据库（ChromaDB）中检索已缓存的论文。"
        "速度最快，适合查找已知的论文或快速获取相关文献概览。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "搜索查询词",
            },
            "top_k": {
                "type": "integer",
                "description": "返回最相似的 K 篇论文",
                "default": 5,
            },
        },
        "required": ["query"],
    },
    execute=_search_local_kb,
    allowed_agents=[],
    priority=3,  # Fast local cache, good default for Ideation/Review
)

FIND_SIMILAR_PAPERS_TOOL = ToolDefinition(
    name="find_similar_papers",
    description=(
        "查找相似论文。给定一篇论文的 ID，"
        "查找与其最相似的论文。用于扩展参考文献或发现相关工作。"
        "（后端自动选择：有Semantic Scholar Key用S2推荐API，否则用OpenAlex相关论文）"
    ),
    parameters={
        "type": "object",
        "properties": {
            "paper_id": {
                "type": "string",
                "description": "论文ID（Semantic Scholar ID 或 OpenAlex ID）",
            },
            "limit": {
                "type": "integer",
                "description": "最大返回结果数量",
                "default": 5,
            },
        },
        "required": ["paper_id"],
    },
    execute=_find_similar_papers,
    allowed_agents=[],
    priority=6,  # Useful for novelty check, secondary for others
    # No prefers_config needed: OpenAlex provides free fallback
)

SEARCH_METHODS_TOOL = ToolDefinition(
    name="search_methods",
    description=(
        "搜索深度学习方法/模型。从 Papers With Code 查找特定方法的信息，"
        "包括方法描述、原论文、被多少论文使用等。用于了解某种技术的发展状况。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "方法名称，如 'U-Net', 'Mamba', 'SAM'",
            },
            "limit": {
                "type": "integer",
                "description": "最大返回结果数量",
                "default": 5,
            },
        },
        "required": ["query"],
    },
    execute=_search_methods,
    allowed_agents=[],  # Priority system controls access, not allowed_agents
    priority=8,  # Secondary for most agents
)

SEARCH_ARXIV_TOOL = ToolDefinition(
    name="search_arxiv",
    description=(
        "搜索 arXiv 最新预印本。检索特定领域的最新论文预印本，"
        "特别适合发现 Foundation Models、Diffusion、MLLM 等前沿研究。"
        "始终可用，无需 API Key。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "搜索查询词，如 'vision mamba remote sensing'",
            },
            "limit": {
                "type": "integer",
                "description": "最大返回结果数量",
                "default": 10,
            },
            "categories": {
                "type": "array",
                "items": {"type": "string"},
                "description": "arXiv 类别过滤，如 ['cs.CV', 'cs.AI']",
            },
        },
        "required": ["query"],
    },
    execute=_search_arxiv,
    allowed_agents=[],
    priority=5,  # Good for trend detection and cutting-edge research
)

SEARCH_WEB_FREE_TOOL = ToolDefinition(
    name="search_web_free",
    description=(
        "免费网页搜索（DuckDuckGo）。无需任何 API Key 的网页搜索，"
        "作为 Tavily 的免费替代方案。返回 URL + 摘要片段。"
        "始终可用，适合作为 search_web 的 fallback。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "搜索查询词",
            },
            "limit": {
                "type": "integer",
                "description": "最大返回结果数量",
                "default": 10,
            },
        },
        "required": ["query"],
    },
    execute=_search_web_free,
    allowed_agents=[],
    priority=9,  # Fallback priority, used when Tavily unavailable
)

EXTRACT_CONTENT_TOOL = ToolDefinition(
    name="extract_content",
    description=(
        "提取网页正文内容。从给定 URL 中提取干净的正文文本，"
        "去除广告、导航等噪声。适合配合搜索结果的 URL 使用，"
        "获取完整文章内容供分析。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "要提取内容的网页 URL",
            },
        },
        "required": ["url"],
    },
    execute=_extract_content,
    allowed_agents=[],
    priority=10,  # Utility tool, called on-demand
)

SEARCH_MEMORY_TOOL = ToolDefinition(
    name="search_memory",
    description=(
        "搜索研究记忆库。从自增长研究记忆中检索历史想法、评审反馈、"
        "失败路线、实验方案等。支持按类型过滤：paper/idea/review/"
        "experiment_plan/failure_case/code_insight。"
        "始终可用，速度快，用于避免重复探索已知失败方向。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "搜索查询词",
            },
            "memory_type": {
                "type": "string",
                "description": "记忆类型过滤（可选）：paper/idea/review/experiment_plan/failure_case/code_insight",
            },
            "top_k": {
                "type": "integer",
                "description": "返回最相似的 K 条记忆",
                "default": 5,
            },
        },
        "required": ["query"],
    },
    execute=_search_memory,
    allowed_agents=[],
    priority=2,  # High priority - memory first strategy
)


# ============================================================================
# Initialization
# ============================================================================

ALL_TOOLS = [
    SEARCH_PAPERS_TOOL,
    SEARCH_WEB_TOOL,
    SEARCH_CODE_TOOL,
    SEARCH_SOTA_TOOL,
    SEARCH_LOCAL_KB_TOOL,
    FIND_SIMILAR_PAPERS_TOOL,
    SEARCH_METHODS_TOOL,
    SEARCH_ARXIV_TOOL,
    SEARCH_WEB_FREE_TOOL,
    EXTRACT_CONTENT_TOOL,
    SEARCH_MEMORY_TOOL,
]


def initialize_search_tools() -> ToolRegistry:
    """Initialize and register all search tools.

    Call this once at application startup to make tools available to agents.
    Logs diagnostic info about tool availability based on configured API keys.

    Returns:
        The configured ToolRegistry instance
    """
    registry = ToolRegistry.get_instance()

    for tool in ALL_TOOLS:
        registry.register(tool)

    # Diagnostic: report tool availability based on API key configuration
    _log_tool_availability()

    logger.info(f"Initialized {len(ALL_TOOLS)} search tools in ToolRegistry")
    return registry


def _log_tool_availability():
    """Log which tools are fully available, degraded, or disabled.

    Also provides actionable configuration hints when API keys are missing.
    """
    from ideaspark.config.settings import get_settings
    settings = get_settings()

    status_lines = []
    fully_available = 0
    degraded_count = 0
    disabled_count = 0
    missing_keys_set: set[str] = set()

    for tool in ALL_TOOLS:
        # Check hard requirement
        if tool.requires_config:
            missing = [k for k in tool.requires_config if not getattr(settings, k, "")]
            if missing:
                status_lines.append(f"  \u2718 {tool.name}: \u7981\u7528 (\u7f3a\u5c11 {', '.join(missing)})")
                disabled_count += 1
                missing_keys_set.update(missing)
                continue

        # Check soft preference
        if tool.prefers_config:
            missing = [k for k in tool.prefers_config if not getattr(settings, k, "")]
            if missing:
                status_lines.append(
                    f"  \u26a0 {tool.name}: \u53ef\u7528\u4f46\u53d7\u9650 (\u672a\u914d\u7f6e {', '.join(missing)}\uff0c\u53ef\u80fd\u89e6\u53d1\u9650\u6d41)"
                )
                degraded_count += 1
                missing_keys_set.update(missing)
                continue

        status_lines.append(f"  \u2714 {tool.name}: \u5b8c\u5168\u53ef\u7528")
        fully_available += 1

    # Report search_papers backend selection
    if settings.semantic_scholar_api_key:
        status_lines.append("  ℹ search_papers 后端: Semantic Scholar (API Key 已配置)")
    else:
        status_lines.append("  ℹ search_papers 后端: OpenAlex (免费，无需API Key)")
        if settings.openalex_email:
            status_lines.append("    → OpenAlex polite pool 已启用 (10 req/s)")
        else:
            status_lines.append("    → 建议配置 OPENALEX_EMAIL 以启用 polite pool (10x速率)")
    
    # Report search_web backend selection
    if settings.tavily_api_key:
        status_lines.append("  ℹ search_web 后端: Tavily (API Key 已配置)")
    else:
        status_lines.append("  ℹ search_web 后端: DuckDuckGo (免费降级，无需API Key)")
    
    # Report always-available tools
    always_available = ["search_arxiv", "search_web_free", "search_memory", "extract_content", "search_local_kb"]
    status_lines.append(f"  ℹ 始终可用工具: {', '.join(always_available)}")

    if status_lines:
        logger.info("Search tools availability:\n" + "\n".join(status_lines))

    # Provide overall summary and actionable hints
    if disabled_count > 0 or degraded_count > 0:
        hint_lines = [
            f"  \u5de5\u5177\u72b6\u6001\u6982\u89c8: {fully_available} \u5b8c\u5168\u53ef\u7528, "
            f"{degraded_count} \u53d7\u9650, {disabled_count} \u7981\u7528"
        ]

        # Map config keys to user-friendly instructions
        key_hints = {
            "tavily_api_key": "TAVILY_API_KEY - \u7533\u8bf7: https://tavily.com (\u514d\u8d391000\u6b21/\u6708)",
            "semantic_scholar_api_key": "SEMANTIC_SCHOLAR_API_KEY - \u7533\u8bf7: https://www.semanticscholar.org/product/api",
            "github_token": "GITHUB_TOKEN - \u751f\u6210: https://github.com/settings/tokens",
            "openalex_email": "OPENALEX_EMAIL - \u586b\u5199\u90ae\u7bb1\u5373\u53ef\u542f\u7528polite pool (10 req/s)",
        }

        if missing_keys_set:
            hint_lines.append("  \u53ef\u901a\u8fc7\u5728 .env \u4e2d\u914d\u7f6e\u4ee5\u4e0b Key \u89e3\u9501\u5b8c\u6574\u529f\u80fd:")
            for key in sorted(missing_keys_set):
                hint = key_hints.get(key, f"{key.upper()}")
                hint_lines.append(f"    \u2192 {hint}")

        logger.warning("Search tools configuration hints:\n" + "\n".join(hint_lines))
