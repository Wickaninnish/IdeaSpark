"""Code Retriever - Layer 3 of IdeaSpark Knowledge Architecture.

Fallback chain:
    Papers With Code → GitHub Search → local templates

Responsible for:
- Benchmark and SOTA analysis
- Implementation feasibility validation
- Code repository discovery
- Method/model search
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


class CodeRetriever(BaseRetriever):
    """Layer 3: Implementation knowledge retrieval with fallback.

    Fallback chain:
    1. Papers With Code (SOTA benchmarks, paper-code links) - no key needed
    2. GitHub Search (repos, code snippets) - optional token for higher limits
    """

    def __init__(self):
        super().__init__("CodeRetriever")
        self.settings = get_settings()

    def get_backends(self) -> list[BackendInfo]:
        """Report code backend availability."""
        backends = []

        # Papers With Code
        backends.append(BackendInfo(
            name="paperswithcode",
            status=BackendStatus.AVAILABLE,
            requires_key=False,
            has_key=True,
            priority=1,
            description="Papers With Code (benchmarks, SOTA, paper-repo links)",
        ))

        # GitHub
        has_github_token = bool(self.settings.github_token)
        backends.append(BackendInfo(
            name="github",
            status=BackendStatus.AVAILABLE if has_github_token else BackendStatus.DEGRADED,
            requires_key=False,
            has_key=has_github_token,
            priority=2,
            description="GitHub (code repos, implementations)",
        ))

        return backends

    def retrieve(
        self,
        query: str,
        limit: int = 5,
        search_type: str = "repos",
        language: str = "python",
        **kwargs,
    ) -> RetrievalResult:
        """
        Retrieve implementation knowledge.

        Args:
            query: Search query
            limit: Maximum results
            search_type: "repos" for repositories, "sota" for SOTA results, "methods" for methods
            language: Programming language filter (for GitHub)

        Returns:
            RetrievalResult with implementation items
        """
        start_time = time.time()
        fallback_chain = []
        items = []

        if search_type == "sota":
            # SOTA search goes directly to Papers With Code
            fallback_chain.append("paperswithcode")
            items = self._try_pwc_sota(query, limit)
        elif search_type == "methods":
            fallback_chain.append("paperswithcode")
            items = self._try_pwc_methods(query, limit)
        else:
            # Repository search: PwC first, then GitHub
            fallback_chain.append("paperswithcode")
            items = self._try_pwc_papers(query, limit)

            if not items:
                fallback_chain.append("github")
                self._log_fallback("paperswithcode", "github", "PwC returned no results")
                items = self._try_github(query, limit, language)

        elapsed = (time.time() - start_time) * 1000
        backend = fallback_chain[-1] if items else "none"
        self._log_retrieval(backend, query, len(items), elapsed)

        return RetrievalResult(
            items=items,
            query=query,
            backend_used=backend,
            fallback_chain=fallback_chain,
            total_time_ms=elapsed,
        )

    def _try_pwc_papers(self, query: str, limit: int) -> list[RetrievalItem]:
        """Try Papers With Code paper search."""
        try:
            from ideaspark.tools.paperswithcode import PapersWithCodeClient

            client = PapersWithCodeClient()
            results = client.search_papers(query=query, limit=limit)
            client.close()

            return [
                RetrievalItem(
                    title=r.get("title", ""),
                    content=r.get("abstract", "")[:400],
                    url=r.get("repository", "") or r.get("url_abs", ""),
                    metadata={
                        "repo_url": r.get("repository", ""),
                        "stars": r.get("stars", 0),
                        "framework": r.get("framework", ""),
                        "proceeding": r.get("proceeding", ""),
                    },
                    confidence=0.8 if r.get("repository") else 0.5,
                    source="paperswithcode",
                )
                for r in results
            ]
        except Exception as e:
            self._logger.warning(f"Papers With Code search failed: {e}")
            return []

    def _try_pwc_sota(self, query: str, limit: int) -> list[RetrievalItem]:
        """Try Papers With Code SOTA search."""
        try:
            from ideaspark.tools.paperswithcode import PapersWithCodeClient

            client = PapersWithCodeClient()
            results = client.get_sota(task=query, limit=limit)
            client.close()

            return [
                RetrievalItem(
                    title=f"{r.get('method', 'Unknown')} on {query}",
                    content=f"Method: {r.get('method', '')}, Paper: {r.get('paper_title', '')}",
                    url=r.get("paper_url", "") or r.get("code_url", ""),
                    metadata={
                        "method": r.get("method", ""),
                        "metrics": r.get("metrics", {}),
                        "code_url": r.get("code_url", ""),
                        "date": r.get("date", ""),
                    },
                    confidence=0.9,
                    source="paperswithcode_sota",
                )
                for r in results
            ]
        except Exception as e:
            self._logger.warning(f"Papers With Code SOTA failed: {e}")
            return []

    def _try_pwc_methods(self, query: str, limit: int) -> list[RetrievalItem]:
        """Try Papers With Code methods search."""
        try:
            from ideaspark.tools.paperswithcode import PapersWithCodeClient

            client = PapersWithCodeClient()
            results = client.get_methods(query=query, limit=limit)
            client.close()

            return [
                RetrievalItem(
                    title=r.get("name", ""),
                    content=r.get("description", "")[:400],
                    url=r.get("paper_url", ""),
                    metadata={
                        "full_name": r.get("full_name", ""),
                        "num_papers": r.get("num_papers", 0),
                        "introduced_year": r.get("introduced_year", ""),
                    },
                    confidence=0.85,
                    source="paperswithcode_methods",
                )
                for r in results
            ]
        except Exception as e:
            self._logger.warning(f"Papers With Code methods failed: {e}")
            return []

    def _try_github(self, query: str, limit: int, language: str) -> list[RetrievalItem]:
        """Try GitHub repository search."""
        try:
            from ideaspark.tools.github_search import GitHubSearchClient

            client = GitHubSearchClient()
            repos = client.search_repositories(query=query, language=language, limit=limit)
            client.close()

            return [
                RetrievalItem(
                    title=r.get("name", ""),
                    content=r.get("description", "")[:400],
                    url=r.get("url", ""),
                    metadata={
                        "stars": r.get("stars", 0),
                        "forks": r.get("forks", 0),
                        "language": r.get("language", ""),
                        "updated_at": r.get("updated_at", ""),
                        "topics": r.get("topics", []),
                    },
                    confidence=min(0.9, 0.5 + 0.1 * min(r.get("stars", 0) / 100, 4)),
                    source="github",
                )
                for r in repos
            ]
        except Exception as e:
            self._logger.warning(f"GitHub search failed: {e}")
            return []
