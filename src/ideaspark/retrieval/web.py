"""Web Retriever - Layer 4 of IdeaSpark Knowledge Architecture.

Fallback chain:
    Tavily (has API key) → DuckDuckGo (free) → trafilatura (URL extraction)

Responsible for:
- Technical blogs and discussions
- Training tricks and benchmark caveats
- Issue discussions and community knowledge
- Content extraction from specific URLs
"""

import json
import logging
import time
from typing import Optional

from ideaspark.config.settings import get_settings
from ideaspark.retrieval.base import (
    BackendInfo,
    BackendStatus,
    BaseRetriever,
    RetrievalItem,
    RetrievalResult,
)

logger = logging.getLogger(__name__)


class WebRetriever(BaseRetriever):
    """Layer 4: Open web retrieval with intelligent fallback.

    Fallback chain:
    1. Tavily (LLM-friendly search, clean text) - requires API key
    2. DuckDuckGo (free, no key required) - always available
    3. trafilatura (content extraction from URLs) - always available
    """

    def __init__(self):
        super().__init__("WebRetriever")
        self.settings = get_settings()

    def get_backends(self) -> list[BackendInfo]:
        """Report web backend availability."""
        backends = []

        # Tavily
        has_tavily_key = bool(self.settings.tavily_api_key)
        backends.append(BackendInfo(
            name="tavily",
            status=BackendStatus.AVAILABLE if has_tavily_key else BackendStatus.UNAVAILABLE,
            requires_key=True,
            has_key=has_tavily_key,
            priority=1,
            description="Tavily (LLM-friendly, clean text extraction)",
        ))

        # DuckDuckGo
        ddg_enabled = self.settings.duckduckgo_enabled
        backends.append(BackendInfo(
            name="duckduckgo",
            status=BackendStatus.AVAILABLE if ddg_enabled else BackendStatus.UNAVAILABLE,
            requires_key=False,
            has_key=True,
            priority=2,
            description="DuckDuckGo (free, no API key required)",
        ))

        # trafilatura
        backends.append(BackendInfo(
            name="trafilatura",
            status=BackendStatus.AVAILABLE,
            requires_key=False,
            has_key=True,
            priority=3,
            description="trafilatura (URL content extraction)",
        ))

        return backends

    def retrieve(
        self,
        query: str,
        limit: int = 5,
        extract_content: bool = False,
        **kwargs,
    ) -> RetrievalResult:
        """
        Retrieve web content with intelligent fallback.

        Args:
            query: Search query
            limit: Maximum results
            extract_content: Whether to extract full content from result URLs

        Returns:
            RetrievalResult with web content items
        """
        start_time = time.time()
        fallback_chain = []
        items = []

        # Try Tavily first (if key configured)
        if self.settings.tavily_api_key:
            fallback_chain.append("tavily")
            items = self._try_tavily(query, limit)
            if items:
                elapsed = (time.time() - start_time) * 1000
                self._log_retrieval("tavily", query, len(items), elapsed)
                return RetrievalResult(
                    items=items,
                    query=query,
                    backend_used="tavily",
                    fallback_chain=fallback_chain,
                    total_time_ms=elapsed,
                )

        # Fallback to DuckDuckGo
        if self.settings.duckduckgo_enabled:
            fallback_chain.append("duckduckgo")
            if len(fallback_chain) > 1:
                self._log_fallback(
                    fallback_chain[0], "duckduckgo", "Tavily unavailable or failed"
                )
            items = self._try_duckduckgo(query, limit)
            if items:
                # Optionally extract full content
                if extract_content:
                    items = self._enrich_with_trafilatura(items)

                elapsed = (time.time() - start_time) * 1000
                self._log_retrieval("duckduckgo", query, len(items), elapsed)
                return RetrievalResult(
                    items=items,
                    query=query,
                    backend_used="duckduckgo",
                    fallback_chain=fallback_chain,
                    total_time_ms=elapsed,
                )

        # If no search results, return empty
        elapsed = (time.time() - start_time) * 1000
        return RetrievalResult(
            items=[],
            query=query,
            backend_used="none",
            fallback_chain=fallback_chain,
            total_time_ms=elapsed,
        )

    def extract_url(self, url: str) -> Optional[RetrievalItem]:
        """
        Extract content from a specific URL using trafilatura.

        Args:
            url: Web page URL

        Returns:
            RetrievalItem with extracted content, or None
        """
        try:
            from ideaspark.tools.content_extractor import ContentExtractor

            extractor = ContentExtractor()
            content = extractor.extract_from_url(url)
            if content:
                return RetrievalItem(
                    title=url.split("/")[-1] or url,
                    content=content,
                    url=url,
                    confidence=0.7,
                    source="trafilatura",
                )
        except Exception as e:
            self._logger.warning(f"trafilatura extraction failed for {url}: {e}")
        return None

    def _try_tavily(self, query: str, limit: int) -> list[RetrievalItem]:
        """Try Tavily backend."""
        try:
            from ideaspark.tools.tavily_search import TavilyClient

            client = TavilyClient()
            papers = client.search_papers(query=query, max_results=limit)
            client.close()

            return [
                RetrievalItem(
                    title=p.title,
                    content=p.abstract[:500] if p.abstract else "",
                    url=p.url,
                    metadata={
                        "year": p.year,
                        "venue": p.venue,
                    },
                    confidence=0.8,
                    source="tavily",
                )
                for p in papers
            ]
        except Exception as e:
            self._logger.warning(f"Tavily failed: {e}")
            return []

    def _try_duckduckgo(self, query: str, limit: int) -> list[RetrievalItem]:
        """Try DuckDuckGo backend."""
        try:
            from ideaspark.tools.duckduckgo_search import DuckDuckGoClient

            client = DuckDuckGoClient()
            results = client.search(query=query, max_results=limit)
            client.close()

            return [
                RetrievalItem(
                    title=r.get("title", ""),
                    content=r.get("snippet", ""),
                    url=r.get("url", ""),
                    metadata={},
                    confidence=0.6,
                    source="duckduckgo",
                )
                for r in results
            ]
        except Exception as e:
            self._logger.warning(f"DuckDuckGo failed: {e}")
            return []

    def _enrich_with_trafilatura(self, items: list[RetrievalItem]) -> list[RetrievalItem]:
        """Enrich DuckDuckGo results with full content from trafilatura."""
        try:
            from ideaspark.tools.content_extractor import ContentExtractor

            extractor = ContentExtractor(max_length=3000)

            for item in items[:3]:  # Only extract first 3 to save time
                if item.url:
                    content = extractor.extract_from_url(item.url)
                    if content:
                        item.content = content
                        item.confidence = 0.7  # Boost confidence with full content

        except Exception as e:
            self._logger.warning(f"trafilatura enrichment failed: {e}")

        return items
