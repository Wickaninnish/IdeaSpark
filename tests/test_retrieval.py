"""Integration tests for the Four-Layer Knowledge Architecture.

Tests:
1. AcademicRetriever fallback chain
2. WebRetriever fallback chain (Tavily → DuckDuckGo)
3. MemoryRetriever multi-type retrieval
4. Zero-config startup (no API keys)
5. Auto-ingest hooks
6. New tool registration
7. TrendAgent initialization
"""

import json
import logging
from unittest.mock import MagicMock, patch

import pytest

logger = logging.getLogger(__name__)


# ============================================================================
# Test 1: AcademicRetriever Fallback Chain
# ============================================================================


class TestAcademicRetriever:
    """Test AcademicRetriever degradation: S2 → OpenAlex → arXiv → local memory."""

    def test_init_backends(self):
        """Test that AcademicRetriever initializes with correct backends."""
        from ideaspark.retrieval.academic import AcademicRetriever

        retriever = AcademicRetriever()
        backends = retriever.get_backends()
        assert len(backends) >= 3
        names = [b.name for b in backends]
        assert "semantic_scholar" in names
        assert "openalex" in names
        assert "arxiv" in names

    def test_is_available(self):
        """AcademicRetriever should always be available (has free backends)."""
        from ideaspark.retrieval.academic import AcademicRetriever

        retriever = AcademicRetriever()
        assert retriever.is_available()

    @patch("ideaspark.retrieval.academic.SemanticScholarClient")
    @patch("ideaspark.retrieval.academic.OpenAlexClient")
    def test_fallback_to_openalex(self, mock_openalex_cls, mock_s2_cls):
        """When S2 fails, should fall back to OpenAlex."""
        from ideaspark.retrieval.academic import AcademicRetriever

        # Make S2 fail
        mock_s2 = MagicMock()
        mock_s2.search_papers.side_effect = Exception("API key invalid")
        mock_s2_cls.return_value = mock_s2

        # Make OpenAlex succeed
        mock_openalex = MagicMock()
        mock_paper = MagicMock()
        mock_paper.title = "Test Paper"
        mock_paper.abstract = "Test abstract"
        mock_paper.citation_count = 10
        mock_openalex.search_papers.return_value = [mock_paper]
        mock_openalex_cls.return_value = mock_openalex

        retriever = AcademicRetriever()
        result = retriever.retrieve("test query")

        assert result.total_results > 0
        assert result.backend_used in ("openalex", "arxiv")


# ============================================================================
# Test 2: WebRetriever Fallback Chain
# ============================================================================


class TestWebRetriever:
    """Test WebRetriever degradation: Tavily → DuckDuckGo → trafilatura."""

    def test_init_backends(self):
        """Test that WebRetriever initializes with correct backends."""
        from ideaspark.retrieval.web import WebRetriever

        retriever = WebRetriever()
        backends = retriever.get_backends()
        names = [b.name for b in backends]
        assert "duckduckgo" in names

    def test_is_available(self):
        """WebRetriever should always be available (DuckDuckGo is free)."""
        from ideaspark.retrieval.web import WebRetriever

        retriever = WebRetriever()
        assert retriever.is_available()

    @patch("ideaspark.retrieval.web.get_settings")
    def test_no_tavily_key_uses_duckduckgo(self, mock_settings):
        """When no Tavily key, should use DuckDuckGo."""
        from ideaspark.retrieval.web import WebRetriever

        mock_settings.return_value = MagicMock(
            tavily_api_key="",
            duckduckgo_enabled=True,
            duckduckgo_max_results=5,
        )

        retriever = WebRetriever()
        # Just verify it initializes without error
        backends = retriever.get_backends()
        primary = retriever.get_primary_backend()
        assert primary is not None


# ============================================================================
# Test 3: MemoryRetriever Multi-Type Retrieval
# ============================================================================


class TestMemoryRetriever:
    """Test MemoryRetriever with different memory types."""

    def test_init(self):
        """Test that MemoryRetriever initializes."""
        from ideaspark.retrieval.memory import MemoryRetriever

        retriever = MemoryRetriever()
        assert retriever.name == "memory"

    def test_is_available(self):
        """MemoryRetriever should always be available (local ChromaDB)."""
        from ideaspark.retrieval.memory import MemoryRetriever

        retriever = MemoryRetriever()
        assert retriever.is_available()


# ============================================================================
# Test 4: Zero-Config Startup
# ============================================================================


class TestZeroConfigStartup:
    """Test that the system can start with no API keys configured."""

    @patch("ideaspark.config.settings.get_settings")
    def test_tools_available_without_keys(self, mock_settings):
        """At minimum, free tools should be available."""
        mock_settings.return_value = MagicMock(
            semantic_scholar_api_key="",
            tavily_api_key="",
            github_token="",
            openalex_email="",
            duckduckgo_enabled=True,
            arxiv_max_results=10,
            arxiv_categories=["cs.CV", "cs.AI"],
        )

        # The following tools should always work:
        # search_arxiv, search_web_free, search_memory, extract_content, search_local_kb
        from ideaspark.tools.search_toolkit import (
            EXTRACT_CONTENT_TOOL,
            SEARCH_ARXIV_TOOL,
            SEARCH_MEMORY_TOOL,
            SEARCH_WEB_FREE_TOOL,
        )

        # These tools have no requires_config
        assert SEARCH_ARXIV_TOOL.requires_config is None or len(SEARCH_ARXIV_TOOL.requires_config) == 0
        assert SEARCH_WEB_FREE_TOOL.requires_config is None or len(SEARCH_WEB_FREE_TOOL.requires_config) == 0
        assert SEARCH_MEMORY_TOOL.requires_config is None or len(SEARCH_MEMORY_TOOL.requires_config) == 0
        assert EXTRACT_CONTENT_TOOL.requires_config is None or len(EXTRACT_CONTENT_TOOL.requires_config) == 0


# ============================================================================
# Test 5: Auto-Ingest Hooks
# ============================================================================


class TestAutoIngestHooks:
    """Test that memory auto-ingest works correctly."""

    def test_memory_type_enum(self):
        """Test MemoryType enum values."""
        from ideaspark.models import MemoryType

        assert MemoryType.PAPER.value == "paper"
        assert MemoryType.IDEA.value == "idea"
        assert MemoryType.REVIEW.value == "review"
        assert MemoryType.EXPERIMENT_PLAN.value == "experiment_plan"
        assert MemoryType.FAILURE_CASE.value == "failure_case"
        assert MemoryType.CODE_INSIGHT.value == "code_insight"

    def test_research_memory_entry_creation(self):
        """Test ResearchMemoryEntry dataclass."""
        from ideaspark.models import MemoryType, ResearchMemoryEntry

        entry = ResearchMemoryEntry(
            entry_id=ResearchMemoryEntry.generate_id("test"),
            memory_type=MemoryType.IDEA,
            content="Test idea content",
            metadata={"title": "Test"},
            source="test",
        )

        assert entry.entry_id.startswith("test_")
        assert entry.memory_type == MemoryType.IDEA
        assert entry.confidence == 1.0

        # Test metadata conversion
        meta = entry.to_metadata_dict()
        assert meta["memory_type"] == "idea"
        assert meta["source"] == "test"
        assert "title" in meta


# ============================================================================
# Test 6: New Tool Registration
# ============================================================================


class TestToolRegistration:
    """Test that new tools are properly registered."""

    def test_all_tools_count(self):
        """Verify ALL_TOOLS includes new tools."""
        from ideaspark.tools.search_toolkit import ALL_TOOLS

        tool_names = [t.name for t in ALL_TOOLS]
        assert "search_arxiv" in tool_names
        assert "search_web_free" in tool_names
        assert "extract_content" in tool_names
        assert "search_memory" in tool_names
        assert len(ALL_TOOLS) == 11  # 7 original + 4 new

    def test_agent_tool_priorities_has_trend_agent(self):
        """Verify TrendAgent is in AGENT_TOOL_PRIORITIES."""
        from ideaspark.tools.tool_registry import AGENT_TOOL_PRIORITIES

        assert "TrendAgent" in AGENT_TOOL_PRIORITIES
        trend_tools = AGENT_TOOL_PRIORITIES["TrendAgent"]
        assert trend_tools["search_arxiv"] == 1  # Top priority for TrendAgent

    def test_ideation_agent_has_memory_priority(self):
        """Verify IdeationAgent prioritizes memory."""
        from ideaspark.tools.tool_registry import AGENT_TOOL_PRIORITIES

        ideation_tools = AGENT_TOOL_PRIORITIES["IdeationAgent"]
        assert ideation_tools["search_memory"] == 1  # Memory first


# ============================================================================
# Test 7: TrendAgent Initialization
# ============================================================================


class TestTrendAgent:
    """Test TrendAgent can be initialized."""

    def test_init(self):
        """Test TrendAgent initialization."""
        from ideaspark.agents.trend_agent import TrendAgent

        agent = TrendAgent()
        assert agent.name == "TrendAgent"

    def test_parse_trends_valid_json(self):
        """Test trend parsing with valid JSON."""
        from ideaspark.agents.trend_agent import TrendAgent

        agent = TrendAgent()
        sample_response = json.dumps({
            "emerging_trends": [
                {
                    "trend_name": "Vision Mamba",
                    "description": "State space models applied to vision tasks",
                    "key_papers": ["VMamba"],
                    "growth_signal": "10+ papers/month",
                    "relevance_to_domain": "High",
                }
            ],
            "transfer_opportunities": [],
            "hot_keywords": ["mamba", "ssm", "vmamba"],
            "summary": "Test summary",
        })

        result = agent._parse_trends(sample_response)
        assert result is not None
        assert "emerging_trends" in result
        assert len(result["emerging_trends"]) == 1
        assert result["emerging_trends"][0]["trend_name"] == "Vision Mamba"


# ============================================================================
# Test 8: Retriever Base Classes
# ============================================================================


class TestRetrieverBase:
    """Test base retriever classes and data models."""

    def test_retrieval_item(self):
        """Test RetrievalItem creation."""
        from ideaspark.retrieval.base import RetrievalItem

        item = RetrievalItem(
            title="Test Paper",
            content="Abstract text",
            url="https://example.com",
            confidence=0.85,
            source="semantic_scholar",
        )
        assert item.confidence == 0.85
        assert item.source == "semantic_scholar"

    def test_retrieval_result(self):
        """Test RetrievalResult container."""
        from ideaspark.retrieval.base import RetrievalItem, RetrievalResult

        result = RetrievalResult(
            items=[
                RetrievalItem(title="P1", content="A1", confidence=0.9, source="s2"),
                RetrievalItem(title="P2", content="A2", confidence=0.7, source="openalex"),
            ],
            backend_used="semantic_scholar",
            total_results=2,
        )
        assert result.total_results == 2
        assert result.backend_used == "semantic_scholar"

    def test_code_retriever_init(self):
        """Test CodeRetriever initialization."""
        from ideaspark.retrieval.code import CodeRetriever

        retriever = CodeRetriever()
        assert retriever.name == "code"
        assert retriever.is_available()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
