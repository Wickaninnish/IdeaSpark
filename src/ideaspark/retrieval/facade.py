"""Unified Retrieval Facade for IdeaSpark.

Provides a single entry point for all retrieval operations,
allowing downstream consumers (workflow nodes, agents, tools)
to use one API instead of directly calling multiple retrievers.

This facade is the **sole retrieval orchestrator** (D1). It handles:
- Parameter aggregation, query expansion, source selection
- Degradation order, dedup, aggregation, logging & cache mount points
- Concrete API calls are delegated to retrieval/clients/ or existing sub-modules

nodes.retrieve_papers() delegates here; tools/search_toolkit.py delegates here
for tool-use scenarios; verification agents delegate here for evidence search.
"""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Optional

from ideaspark.config.settings import get_settings

logger = logging.getLogger(__name__)


class RetrievalFacade:
    """Unified retrieval entry point.

    Routes retrieval requests to the appropriate backend(s)
    based on the retrieval context (ideation, verification, etc.).
    """

    def __init__(self):
        self.settings = get_settings()
        self._vector_store = None

    @property
    def vector_store(self):
        # P1-3: 复用全局单例，避免每次新建 VectorStore 重新加载 SentenceTransformer
        if self._vector_store is None:
            from ideaspark.graph.nodes import get_vector_store
            self._vector_store = get_vector_store()
        return self._vector_store

    def retrieve_for_ideation(
        self,
        query: str,
        top_k: int = 10,
        use_funnel: bool = False,
        research_domain: str = "",
        search_budget: int = 20,
        keywords: Optional[list[str]] = None,
    ) -> dict:
        """Retrieve papers for the ideation phase.

        Consolidates the full retrieval pipeline:
        1. Layer 1 - Research Memory (free, fast)
        2. Layer 2 - Local vector cache (free, fast)
        3. Layer 2 - Online academic search (uses budget)
        4. Keyword expansion (if still insufficient)
        5. Funnel retrieval (optional, for broad recall)
        6. Dedup + sort by relevance + trim to top_k
        7. PDF full-text enrichment for top papers

        Args:
            query: Search query (painpoint description + domain)
            top_k: Number of results to return
            use_funnel: Whether to use funnel retrieval
            research_domain: Research domain for context
            search_budget: Remaining API call budget
            keywords: Optional keywords for expansion search

        Returns:
            Dict with keys: papers, strategy, budget_used, budget_remaining
        """
        papers = []
        budget_used = 0

        # Step 1+2: Concurrent retrieval from Memory + Local vector cache
        # These are independent and can run in parallel, reducing wall-clock latency
        memory_papers = []
        local_papers = []

        def _search_memory():
            """Layer 1: Research Memory (free, fast)"""
            results = []
            try:
                memory_results = self.vector_store.retrieve_memory(query, top_k=top_k)
                if memory_results:
                    for mr in memory_results:
                        if mr.get("similarity", 0) >= self.settings.retriever_confidence_threshold:
                            results.append({
                                "paper_id": mr.get("entry_id", ""),
                                "document": mr.get("document", ""),
                                "metadata": mr.get("metadata", {}),
                                "similarity": mr.get("similarity", 0),
                                "source": "research_memory",
                            })
                    logger.info(f"Layer 1 (Memory): Found {len(results)} relevant entries")
            except Exception as e:
                logger.debug(f"Layer 1 (Memory) retrieval failed: {e}")
            return results

        def _search_local():
            """Layer 2: Local vector cache (free, fast)"""
            return self.vector_store.retrieve(query, top_k=top_k) or []

        with ThreadPoolExecutor(max_workers=2) as executor:
            future_memory = executor.submit(_search_memory)
            future_local = executor.submit(_search_local)

            memory_papers = future_memory.result()
            local_papers = future_local.result()

        # Merge memory results
        papers.extend(memory_papers)

        # Merge local results (dedup against memory)
        seen_ids = {p.get("paper_id", "") for p in papers}
        for lr in local_papers:
            pid = lr.get("paper_id", "")
            if pid and pid not in seen_ids:
                seen_ids.add(pid)
                papers.append(lr)

        # Step 3: Layer 2 - Online academic search (uses budget)
        if len(papers) < top_k and search_budget > 0:
            online_papers = self._online_search(query, top_k)
            if online_papers:
                self.vector_store.cache_search_results(online_papers)
                fresh_results = self.vector_store.retrieve(query, top_k=top_k)
                seen_ids = {p.get("paper_id", "") for p in papers}
                for fr in fresh_results:
                    pid = fr.get("paper_id", "")
                    if pid and pid not in seen_ids:
                        seen_ids.add(pid)
                        papers.append(fr)
            budget_used += 1

        # Step 4: Keyword expansion (if still insufficient)
        if keywords and len(papers) < top_k:
            keyword_query = " ".join(keywords[:5])
            if research_domain:
                keyword_query = f"{research_domain} {keyword_query}"
            extra_papers = self.vector_store.retrieve(keyword_query, top_k=max(3, top_k // 2))
            seen_ids = {p.get("paper_id", p.get("metadata", {}).get("title", "")) for p in papers}
            for p in extra_papers:
                pid = p.get("paper_id", p.get("metadata", {}).get("title", ""))
                if pid not in seen_ids:
                    seen_ids.add(pid)
                    papers.append(p)

        # Step 5: Funnel retrieval (optional, for broad recall)
        if use_funnel:
            funnel_papers = self._funnel_recall(query, research_domain, top_k)
            if funnel_papers:
                seen_ids = {p.get("paper_id", "") for p in papers}
                for fp in funnel_papers:
                    pid = fp.get("paper_id", "")
                    if pid and pid not in seen_ids:
                        seen_ids.add(pid)
                        papers.append(fp)

        # Step 6: Dedup + composite score (similarity + citation) + trim to top_k
        papers = self._dedup_and_sort(
            papers, top_k,
            min_citations=self.settings.retrieve_min_citations,
            citation_weight=self.settings.retrieval_citation_weight,
        )

        # Step 7: Enrich top papers with PDF full-text
        self._enrich_top_papers_with_pdf(papers, max_enrich=min(self.settings.pdf_enrich_count, len(papers)))

        strategy = "memory_first" if len(papers) >= top_k else "academic_heavy"

        log_msg = (
            f"[{datetime.now().isoformat()}] Retrieved {len(papers)} papers "
            f"(strategy={strategy}, budget_used={budget_used}, remaining={search_budget - budget_used})"
        )
        logger.info(log_msg)

        return {
            "papers": papers,
            "strategy": strategy,
            "budget_used": budget_used,
            "budget_remaining": search_budget - budget_used,
        }

    def retrieve_for_verification(
        self,
        query: str,
        claims: list[dict],
        budget: int = 10,
    ) -> dict:
        """Retrieve evidence for claim verification.

        Uses academic and web sources to find supporting or
        contradicting evidence for the given claims.

        Args:
            query: Search query derived from claims
            claims: List of claim dicts to verify
            budget: Remaining search budget for verification

        Returns:
            Dict with keys: papers, budget_used, budget_remaining
        """
        papers = []
        budget_used = 0

        # Academic search for evidence
        if budget > 0:
            academic_papers = self._online_search(query, top_k=10)
            if academic_papers:
                papers.extend(academic_papers)
                budget_used += 1

        # Memory search for prior knowledge
        try:
            memory_results = self.vector_store.retrieve_memory(query, top_k=5)
            if memory_results:
                for mr in memory_results:
                    papers.append({
                        "paper_id": mr.get("entry_id", ""),
                        "document": mr.get("document", ""),
                        "metadata": mr.get("metadata", {}),
                        "similarity": mr.get("similarity", 0),
                        "source": "research_memory",
                    })
        except Exception as e:
            logger.debug(f"Memory retrieval for verification failed: {e}")

        return {
            "papers": papers,
            "budget_used": budget_used,
            "budget_remaining": budget - budget_used,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _online_search(self, query: str, top_k: int = 10) -> list[dict]:
        """Quick online search fallback with venue quality filter.

        Auto-selects backend: Semantic Scholar (if key available) else OpenAlex.
        Uses settings.top_venues to filter for high-quality venues only.
        Fetches more candidates (top_k * 3) to allow downstream quality filtering.
        """
        # Fetch more candidates so we can filter by quality later
        candidate_limit = min(top_k * 3, self.settings.online_candidate_cap)
        top_venues = self.settings.top_venues if self.settings.top_venues else None
        year_range = f"{self.settings.paper_year_start}-{self.settings.effective_paper_year_end}"

        try:
            if self.settings.semantic_scholar_api_key:
                from ideaspark.tools.semantic_scholar import SemanticScholarClient
                client = SemanticScholarClient()
                found = client.search_papers(
                    query=query,
                    limit=candidate_limit,
                    year=year_range,
                    venue=list(top_venues) if top_venues else None,
                )
                client.close()
                logger.info(
                    f"S2 search: query='{query[:60]}...', "
                    f"venues={top_venues}, limit={candidate_limit}, found={len(found)}"
                )
                return found
            else:
                from ideaspark.tools.openalex import OpenAlexClient
                client = OpenAlexClient()
                found = client.search_papers(
                    query=query,
                    limit=candidate_limit,
                    year=year_range,
                )
                client.close()
                return found
        except Exception as e:
            logger.warning(f"Online paper search failed: {e}")
            return []

    def _funnel_recall(self, query: str, research_domain: str, top_k: int) -> list[dict]:
        """Funnel retrieval: broad recall + threat scoring.

        Delegates to the funnel coordinator for multi-perspective
        retrieval and threat scoring.
        """
        try:
            from ideaspark.retrieval.funnel import FunnelCoordinator
            coordinator = FunnelCoordinator()
            result = coordinator.run(
                query=query,
                domain=research_domain,
                top_k=top_k,
            )
            return result.get("papers", []) if isinstance(result, dict) else []
        except Exception as e:
            logger.warning(f"Funnel recall failed: {e}")
            return []

    @staticmethod
    def _dedup_and_sort(papers: list[dict], top_k: int, min_citations: int = 0, citation_weight: float = 0.4) -> list[dict]:
        """Deduplicate by paper_id/title, score by composite (similarity + citation), sort desc, trim.

        Composite score = (1 - citation_weight) * similarity + citation_weight * citation_norm.
        citation_norm is log-scaled: log2(citations+1) / log2(1001), capped at 1.0.
        This rewards papers that are BOTH topically relevant AND highly cited.

        Args:
            papers: List of paper dicts (may have citation_count in metadata or top-level)
            top_k: Maximum papers to return after dedup and scoring
            min_citations: If > 0, filter out papers below this citation count
            citation_weight: Weight of citation in composite (0-1), default 0.4
        """
        import math

        if not papers:
            return papers

        # Dedup by paper_id > title > document hash
        seen = {}
        for p in papers:
            pid = (
                p.get("paper_id", "")
                or p.get("metadata", {}).get("title", "")
                or p.get("document", "")[:80]
            )
            if pid and pid not in seen:
                seen[pid] = p
            elif pid in seen:
                # Keep the one with higher similarity
                old_sim = seen[pid].get("similarity", 0)
                new_sim = p.get("similarity", 0)
                if new_sim > old_sim:
                    seen[pid] = p

        papers = list(seen.values())

        # Compute composite score: 60% similarity + 40% citation impact
        log1001 = math.log2(1001)  # ~9.97, pre-compute
        for p in papers:
            # Extract citation count from multiple possible locations
            citations = p.get("citation_count", 0) or p.get("metadata", {}).get("citation_count", 0)
            try:
                citations = int(citations)
            except (TypeError, ValueError):
                citations = 0

            # Log-normalize: 0->0, 10->~0.33, 100->~0.67, 1000->1.0
            citation_norm = min(1.0, math.log2(max(citations, 0) + 1) / log1001) if citations else 0.0

            similarity = p.get("similarity", 0)
            p["citation_count"] = citations
            p["citation_norm"] = round(citation_norm, 4)
            p["composite_score"] = round((1 - citation_weight) * similarity + citation_weight * citation_norm, 4)

        # Optional: filter by minimum citations
        if min_citations > 0:
            quality_papers = [p for p in papers if p.get("citation_count", 0) >= min_citations]
            if quality_papers:
                logger.info(
                    f"_dedup_and_sort: {len(quality_papers)}/{len(papers)} papers "
                    f"pass min_citations >= {min_citations} filter"
                )
                papers = quality_papers
            else:
                logger.warning(
                    f"_dedup_and_sort: no papers pass min_citations >= {min_citations}, "
                    f"keeping all {len(papers)} papers"
                )

        # Sort by composite score (descending)
        papers.sort(key=lambda p: p.get("composite_score", 0), reverse=True)

        # Trim to top_k
        papers = papers[:top_k]

        # Log top/bottom citation stats for visibility
        if papers:
            top_cite = papers[0].get("citation_count", 0)
            bottom_cite = papers[-1].get("citation_count", 0)
            avg_cite = sum(p.get("citation_count", 0) for p in papers) / len(papers)
            logger.info(
                f"_dedup_and_sort: final {len(papers)} papers, "
                f"citation range [{bottom_cite} - {top_cite}], avg={avg_cite:.0f}"
            )

        return papers

    @staticmethod
    def _enrich_top_papers_with_pdf(papers: list[dict], max_enrich: int = 5) -> None:
        """Attempt to download and parse PDFs for top-ranked papers.

        Enriches paper dicts in-place by adding 'full_text_sections' key
        with parsed section content from PDF.
        """
        if not papers or max_enrich <= 0:
            return

        try:
            from ideaspark.knowledge.pdf_parser import PDFParser, normalize_arxiv_url
        except ImportError:
            logger.debug("PDFParser not available, skipping PDF enrichment")
            return

        parser = PDFParser()
        settings = get_settings()
        pdf_cache_dir = settings.data_dir / "papers" / "pdfs"
        enriched = 0

        for paper in papers[:max_enrich]:
            if paper.get("full_text_sections"):
                enriched += 1
                continue

            pdf_url = paper.get("pdf_url") or paper.get("metadata", {}).get("pdf_url", "")
            url = paper.get("url") or paper.get("metadata", {}).get("url", "")

            if not pdf_url and "arxiv.org" in url:
                pdf_url = url

            if not pdf_url:
                continue

            # Normalize arXiv URL (http->https, abs->pdf)
            if "arxiv.org" in pdf_url:
                pdf_url = normalize_arxiv_url(pdf_url)

            try:
                pdf_path = parser.download_arxiv_pdf(pdf_url, pdf_cache_dir)
                if pdf_path and pdf_path.exists():
                    sections = parser.extract_sections(pdf_path)
                    if sections:
                        paper["full_text_sections"] = sections
                        paper["evidence_level"] = "full_text"
                        enriched += 1
                        logger.info(f"Enriched paper with PDF sections: {paper.get('metadata', {}).get('title', 'unknown')}")
            except Exception as e:
                logger.debug(f"PDF enrichment failed for {pdf_url}: {e}")
                continue

        if enriched > 0:
            logger.info(f"PDF enrichment: {enriched}/{max_enrich} papers enriched with full-text sections")
