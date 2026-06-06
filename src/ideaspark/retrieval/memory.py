"""Memory Retriever - Layer 1 of IdeaSpark Knowledge Architecture.

Persistent Research Memory: the foundation layer that provides long-term
context continuity across research sessions.

Responsible for:
- Long-term context continuity
- Novelty tracking (what ideas have been explored)
- Failure route memory (what didn't work and why)
- Baseline evolution tracking
- Cross-session knowledge persistence
"""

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


class MemoryRetriever(BaseRetriever):
    """Layer 1: Persistent Research Memory retrieval.

    Always available (local ChromaDB). Supports multi-type retrieval:
    - Paper: cached academic papers
    - Idea: previously generated research ideas
    - Review: reviewer feedback history
    - ExperimentPlan: past experiment designs
    - FailureCase: failed research directions (invaluable for novelty)
    - CodeInsight: implementation learnings
    """

    def __init__(self):
        super().__init__("MemoryRetriever")
        self.settings = get_settings()

    def get_backends(self) -> list[BackendInfo]:
        """Report memory backend availability."""
        return [
            BackendInfo(
                name="chromadb",
                status=BackendStatus.AVAILABLE,
                requires_key=False,
                has_key=True,
                priority=1,
                description="Local ChromaDB vector store (always available)",
            )
        ]

    def retrieve(
        self,
        query: str,
        limit: int = 5,
        memory_type: Optional[str] = None,
        **kwargs,
    ) -> RetrievalResult:
        """
        Retrieve from persistent research memory.

        Args:
            query: Search query
            limit: Maximum results
            memory_type: Filter by memory type (paper, idea, review, etc.)
                         None means search all types.

        Returns:
            RetrievalResult with memory items
        """
        start_time = time.time()
        items = []

        try:
            from ideaspark.knowledge.vectorstore import VectorStore

            store = VectorStore()

            if memory_type:
                # Type-filtered search using metadata
                items = self._search_by_type(store, query, memory_type, limit)
            else:
                # General hybrid search across all types
                results = store.hybrid_search(query=query, top_k=limit)
                items = [
                    RetrievalItem(
                        title=r.get("metadata", {}).get("title", ""),
                        content=r.get("document", "")[:500],
                        url=r.get("metadata", {}).get("url", ""),
                        metadata={
                            **r.get("metadata", {}),
                            "memory_type": r.get("metadata", {}).get("memory_type", "paper"),
                        },
                        confidence=r.get("combined_score", r.get("similarity", 0.5)),
                        source="memory",
                    )
                    for r in results
                ]

        except Exception as e:
            self._logger.warning(f"Memory retrieval failed: {e}")

        elapsed = (time.time() - start_time) * 1000
        self._log_retrieval("chromadb", query, len(items), elapsed)

        return RetrievalResult(
            items=items,
            query=query,
            backend_used="chromadb",
            fallback_chain=["chromadb"],
            cached=True,  # Memory is always "cached" by definition
            total_time_ms=elapsed,
        )

    def _search_by_type(
        self, store, query: str, memory_type: str, limit: int
    ) -> list[RetrievalItem]:
        """Search memory filtered by type."""
        try:
            # Use retrieve with where clause for type filtering
            from ideaspark.knowledge.vectorstore import VectorStore

            query_embedding = store.embedder.encode(query).tolist()

            results = store.collection.query(
                query_embeddings=[query_embedding],
                n_results=limit * 2,  # Over-fetch for filtering
                where={"memory_type": memory_type},
                include=["documents", "metadatas", "distances"],
            )

            items = []
            if results and results["ids"] and results["ids"][0]:
                for i in range(len(results["ids"][0])):
                    metadata = results["metadatas"][0][i] if results["metadatas"] else {}
                    distance = results["distances"][0][i] if results["distances"] else 1.0
                    similarity = 1 - distance

                    items.append(RetrievalItem(
                        title=metadata.get("title", ""),
                        content=(results["documents"][0][i] if results["documents"] else "")[:500],
                        url=metadata.get("url", ""),
                        metadata={
                            **metadata,
                            "memory_type": memory_type,
                        },
                        confidence=similarity,
                        source=f"memory:{memory_type}",
                    ))

            return items[:limit]

        except Exception as e:
            self._logger.warning(f"Type-filtered memory search failed: {e}")
            return []

    def get_novelty_history(self, domain: str, limit: int = 20) -> RetrievalResult:
        """
        Get history of explored ideas in a domain for novelty tracking.

        Args:
            domain: Research domain to check
            limit: Maximum history entries

        Returns:
            RetrievalResult with past ideas and failure cases
        """
        return self.retrieve(
            query=domain,
            limit=limit,
            memory_type="idea",
        )

    def get_failure_cases(self, query: str, limit: int = 10) -> RetrievalResult:
        """
        Retrieve past failure cases for learning.

        Args:
            query: Related research topic
            limit: Maximum results

        Returns:
            RetrievalResult with failure cases
        """
        return self.retrieve(
            query=query,
            limit=limit,
            memory_type="failure_case",
        )
