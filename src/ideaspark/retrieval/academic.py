"""Academic Retriever - Layer 2 of IdeaSpark Knowledge Architecture.

Fallback chain:
    Semantic Scholar (has API key) → OpenAlex (free) → arXiv (frontier) → local memory

Responsible for:
- Baseline retrieval
- Citation analysis
- Related works discovery
- Novelty checking support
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


class AcademicRetriever(BaseRetriever):
    """Layer 2: Academic paper retrieval with intelligent fallback.

    Fallback chain:
    1. Semantic Scholar (richest metadata, citation graph) - requires API key
    2. OpenAlex (free, 250M+ works, generous rate limits) - no key needed
    3. arXiv (latest preprints, frontier research) - no key needed
    4. Local memory (cached papers in ChromaDB) - always available
    """

    def __init__(self):
        super().__init__("AcademicRetriever")
        self.settings = get_settings()

    def get_backends(self) -> list[BackendInfo]:
        """Report academic backend availability."""
        backends = []

        # Semantic Scholar
        has_s2_key = bool(self.settings.semantic_scholar_api_key)
        backends.append(BackendInfo(
            name="semantic_scholar",
            status=BackendStatus.AVAILABLE if has_s2_key else BackendStatus.DEGRADED,
            requires_key=False,  # Works without key but rate-limited
            has_key=has_s2_key,
            priority=1,
            description="Semantic Scholar (rich metadata, citation graph)",
        ))

        # OpenAlex
        backends.append(BackendInfo(
            name="openalex",
            status=BackendStatus.AVAILABLE,
            requires_key=False,
            has_key=True,
            priority=2,
            description="OpenAlex (free, 250M+ works)",
        ))

        # arXiv
        backends.append(BackendInfo(
            name="arxiv",
            status=BackendStatus.AVAILABLE,
            requires_key=False,
            has_key=True,
            priority=3,
            description="arXiv (latest preprints, no citation data)",
        ))

        # Local memory
        backends.append(BackendInfo(
            name="local_memory",
            status=BackendStatus.AVAILABLE,
            requires_key=False,
            has_key=True,
            priority=4,
            description="Local ChromaDB cache",
        ))

        return backends

    def retrieve(
        self,
        query: str,
        limit: int = 10,
        year_start: int = 2021,
        use_arxiv: bool = True,
        **kwargs,
    ) -> RetrievalResult:
        """
        Retrieve academic papers with intelligent fallback.

        Args:
            query: Search query
            limit: Maximum results
            year_start: Filter papers from this year onward
            use_arxiv: Whether to include arXiv in fallback chain

        Returns:
            RetrievalResult with paper items
        """
        start_time = time.time()
        fallback_chain = []
        items = []

        # Try Semantic Scholar first (if key configured)
        if self.settings.semantic_scholar_api_key:
            fallback_chain.append("semantic_scholar")
            items = self._try_semantic_scholar(query, limit, year_start)
            if items:
                elapsed = (time.time() - start_time) * 1000
                self._log_retrieval("semantic_scholar", query, len(items), elapsed)
                return RetrievalResult(
                    items=items,
                    query=query,
                    backend_used="semantic_scholar",
                    fallback_chain=fallback_chain,
                    total_time_ms=elapsed,
                )

        # Fallback to OpenAlex
        fallback_chain.append("openalex")
        if fallback_chain[0] != "openalex":
            self._log_fallback(
                fallback_chain[0] if fallback_chain else "none",
                "openalex",
                "primary backend failed or unavailable",
            )
        items = self._try_openalex(query, limit, year_start)
        if items:
            elapsed = (time.time() - start_time) * 1000
            self._log_retrieval("openalex", query, len(items), elapsed)
            return RetrievalResult(
                items=items,
                query=query,
                backend_used="openalex",
                fallback_chain=fallback_chain,
                total_time_ms=elapsed,
            )

        # Fallback to arXiv
        if use_arxiv:
            fallback_chain.append("arxiv")
            self._log_fallback("openalex", "arxiv", "OpenAlex returned no results")
            items = self._try_arxiv(query, limit)
            if items:
                elapsed = (time.time() - start_time) * 1000
                self._log_retrieval("arxiv", query, len(items), elapsed)
                return RetrievalResult(
                    items=items,
                    query=query,
                    backend_used="arxiv",
                    fallback_chain=fallback_chain,
                    total_time_ms=elapsed,
                )

        # Final fallback: local memory
        fallback_chain.append("local_memory")
        self._log_fallback("arxiv" if use_arxiv else "openalex", "local_memory", "all APIs failed")
        items = self._try_local_memory(query, limit)

        elapsed = (time.time() - start_time) * 1000
        backend = "local_memory" if items else "none"
        self._log_retrieval(backend, query, len(items), elapsed)

        return RetrievalResult(
            items=items,
            query=query,
            backend_used=backend,
            fallback_chain=fallback_chain,
            total_time_ms=elapsed,
        )

    def _try_semantic_scholar(self, query: str, limit: int, year_start: int) -> list[RetrievalItem]:
        """Try Semantic Scholar backend."""
        try:
            from ideaspark.tools.semantic_scholar import SemanticScholarClient

            client = SemanticScholarClient()
            papers = client.search_papers(
                query=query,
                limit=limit,
                year=f"{year_start}-2026",
            )
            client.close()

            return [
                RetrievalItem(
                    title=p.title,
                    content=p.abstract[:500] if p.abstract else "",
                    url=p.url,
                    metadata={
                        "paper_id": p.paper_id,
                        "authors": p.authors[:5],
                        "year": p.year,
                        "venue": p.venue,
                        "citations": p.citation_count,
                    },
                    confidence=min(1.0, 0.7 + 0.1 * min(p.citation_count / 100, 3)),
                    source="semantic_scholar",
                )
                for p in papers
            ]
        except Exception as e:
            self._logger.warning(f"Semantic Scholar failed: {e}")
            return []

    def _try_openalex(self, query: str, limit: int, year_start: int) -> list[RetrievalItem]:
        """Try OpenAlex backend."""
        try:
            from ideaspark.tools.openalex import OpenAlexClient

            client = OpenAlexClient()
            papers = client.search_papers(
                query=query,
                limit=limit,
                year=f"{year_start}-2026",
            )
            client.close()

            return [
                RetrievalItem(
                    title=p.title,
                    content=p.abstract[:500] if p.abstract else "",
                    url=p.url,
                    metadata={
                        "paper_id": p.paper_id,
                        "authors": p.authors[:5],
                        "year": p.year,
                        "venue": p.venue,
                        "citations": p.citation_count,
                    },
                    confidence=min(1.0, 0.6 + 0.1 * min(p.citation_count / 100, 3)),
                    source="openalex",
                )
                for p in papers
            ]
        except Exception as e:
            self._logger.warning(f"OpenAlex failed: {e}")
            return []

    def _try_arxiv(self, query: str, limit: int) -> list[RetrievalItem]:
        """Try arXiv backend."""
        try:
            from ideaspark.tools.arxiv_search import ArxivClient

            client = ArxivClient()
            papers = client.search_papers(query=query, limit=limit)
            client.close()

            return [
                RetrievalItem(
                    title=p.title,
                    content=p.abstract[:500] if p.abstract else "",
                    url=p.url,
                    metadata={
                        "paper_id": p.paper_id,
                        "authors": p.authors[:5],
                        "year": p.year,
                        "venue": p.venue,
                    },
                    confidence=0.6,  # arXiv: no citation data, lower base confidence
                    source="arxiv",
                )
                for p in papers
            ]
        except Exception as e:
            self._logger.warning(f"arXiv failed: {e}")
            return []

    def _try_local_memory(self, query: str, limit: int) -> list[RetrievalItem]:
        """Try local ChromaDB cache."""
        try:
            from ideaspark.knowledge.vectorstore import VectorStore

            store = VectorStore()
            results = store.hybrid_search(query=query, top_k=limit)

            return [
                RetrievalItem(
                    title=r.get("metadata", {}).get("title", ""),
                    content=r.get("document", "")[:500],
                    url=r.get("metadata", {}).get("url", ""),
                    metadata=r.get("metadata", {}),
                    confidence=r.get("combined_score", r.get("similarity", 0.5)),
                    source="local_memory",
                )
                for r in results
            ]
        except Exception as e:
            self._logger.warning(f"Local memory search failed: {e}")
            return []
