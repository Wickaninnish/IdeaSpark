"""Stage 2: Broad Recall for Funnel Retrieval Architecture.

Queries multiple academic sources in parallel for each expanded query
view to maximize recall. Fetches title + abstract + keywords only
(no full text) to keep bandwidth and storage low.
"""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

logger = logging.getLogger(__name__)


class BroadRecaller:
    """Broad recall across multiple academic sources.

    For each query view, parallel-calls AcademicRetriever (S2/OpenAlex/arXiv),
    local VectorStore, and Research Memory. Aggregates all results capped
    at max_total.
    """

    def __init__(self):
        """Initialize BroadRecaller with lazy-loaded backends."""
        self._academic_retriever = None
        self._vector_store = None

    @property
    def academic_retriever(self):
        """Lazy-load AcademicRetriever."""
        if self._academic_retriever is None:
            from ideaspark.retrieval.academic import AcademicRetriever
            self._academic_retriever = AcademicRetriever()
        return self._academic_retriever

    @property
    def vector_store(self):
        """Lazy-load VectorStore."""
        if self._vector_store is None:
            from ideaspark.knowledge.vectorstore import VectorStore
            self._vector_store = VectorStore()
        return self._vector_store

    def recall(
        self,
        queries: list[dict],
        per_query: int = 20,
        max_total: int = 150,
    ) -> list[dict]:
        """Broad recall across multiple query views and sources.

        Args:
            queries: List of {view_name, query_text} from Stage 1.
            per_query: Max papers per query view per source.
            max_total: Global cap on total recalled papers.

        Returns:
            List of paper dicts with keys: paper_id, title, abstract,
            keywords, doi, year, citations, venue, source, view_name.
        """
        if not queries:
            logger.warning("[BroadRecaller] No queries provided")
            return []

        all_papers: list[dict] = []
        seen_ids: set[str] = set()

        def _fetch_one_query(q: dict) -> list[dict]:
            """Fetch papers for a single query view from all sources."""
            query_text = q.get("query_text", "")
            view_name = q.get("view_name", "unknown")
            if not query_text:
                return []

            papers: list[dict] = []

            # Source 1: Academic search (S2 → OpenAlex → arXiv fallback)
            try:
                result = self.academic_retriever.retrieve(
                    query=query_text,
                    limit=min(per_query, 30),
                )
                for item in result.items:
                    papers.append({
                        "paper_id": item.metadata.get("paper_id", ""),
                        "title": item.title or "",
                        "abstract": (item.content or "")[:500],
                        "keywords": item.metadata.get("keywords", []),
                        "doi": item.metadata.get("doi", ""),
                        "year": item.metadata.get("year", 0),
                        "citations": item.metadata.get("citations", 0),
                        "venue": item.metadata.get("venue", ""),
                        "source": f"academic/{result.backend_used}",
                        "view_name": view_name,
                        "confidence": item.confidence,
                    })
            except Exception as e:
                logger.debug(
                    f"[BroadRecaller] Academic search failed "
                    f"for '{view_name}': {e}"
                )

            # Source 2: Local vector store
            try:
                local_results = self.vector_store.retrieve(
                    query_text, top_k=per_query
                )
                for lr in local_results:
                    papers.append({
                        "paper_id": lr.get("paper_id", ""),
                        "title": lr.get("metadata", {}).get("title", ""),
                        "abstract": (lr.get("document", ""))[:500],
                        "keywords": lr.get("metadata", {}).get("keywords", []),
                        "doi": lr.get("metadata", {}).get("doi", ""),
                        "year": lr.get("metadata", {}).get("year", 0),
                        "citations": lr.get("metadata", {}).get(
                            "citation_count", 0
                        ),
                        "venue": lr.get("metadata", {}).get("venue", ""),
                        "source": "local_vector",
                        "view_name": view_name,
                        "confidence": lr.get("similarity", 0.5),
                    })
            except Exception as e:
                logger.debug(
                    f"[BroadRecaller] Local vector search failed "
                    f"for '{view_name}': {e}"
                )

            # Source 3: Research memory
            try:
                memory_results = self.vector_store.retrieve_memory(
                    query_text, top_k=min(per_query, 10)
                )
                for mr in memory_results:
                    meta = mr.get("metadata", {})
                    papers.append({
                        "paper_id": mr.get("entry_id", ""),
                        "title": meta.get("title", ""),
                        "abstract": (mr.get("document", ""))[:500],
                        "keywords": meta.get("keywords", []),
                        "doi": meta.get("doi", ""),
                        "year": meta.get("year", 0),
                        "citations": meta.get("citation_count", 0),
                        "venue": meta.get("venue", ""),
                        "source": "research_memory",
                        "view_name": view_name,
                        "confidence": mr.get("similarity", 0.5),
                    })
            except Exception as e:
                logger.debug(
                    f"[BroadRecaller] Memory search failed "
                    f"for '{view_name}': {e}"
                )

            return papers

        # Parallel fetch across all query views
        max_workers = min(len(queries), 5)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(_fetch_one_query, q): q
                for q in queries
            }
            for future in as_completed(futures):
                try:
                    papers = future.result()
                    for p in papers:
                        pid = p.get("paper_id", "") or p.get("title", "")
                        if pid and pid not in seen_ids:
                            seen_ids.add(pid)
                            all_papers.append(p)
                            if len(all_papers) >= max_total:
                                break
                except Exception as e:
                    logger.warning(f"[BroadRecaller] Query fetch failed: {e}")

                if len(all_papers) >= max_total:
                    break

        # Truncate to max_total
        papers = all_papers[:max_total]

        logger.info(
            f"[BroadRecaller] Recalled {len(papers)} unique papers "
            f"across {len(queries)} query views"
        )
        return papers
