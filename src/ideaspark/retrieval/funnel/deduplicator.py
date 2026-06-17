"""Stage 3: Deduplication for Funnel Retrieval Architecture.

Merges papers from multiple sources by DOI exact match first,
then by normalized title fuzzy match using embedding cosine similarity.
Preserves the richest metadata version per duplicate group.
"""

import logging
import re
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class Deduplicator:
    """Deduplicate papers across multiple retrieval sources.

    Two-pass approach:
    1. Exact match on DOI → fast O(n) with dict lookup
    2. Fuzzy match on normalized title → embedding cosine similarity
    Keeps the entry with richest metadata (most non-empty fields).
    """

    def __init__(self):
        """Initialize Deduplicator with lazy-loaded embedding model."""
        self._embedding_model = None

    @property
    def embedding_model(self):
        """Lazy-load the embedding model."""
        if self._embedding_model is None:
            from ideaspark.knowledge.vectorstore import get_embedding_model
            self._embedding_model = get_embedding_model()
        return self._embedding_model

    def deduplicate(
        self,
        papers: list[dict],
        title_threshold: float = 0.85,
    ) -> list[dict]:
        """Deduplicate papers by DOI then title similarity.

        Args:
            papers: List of paper dicts from broad recall.
            title_threshold: Cosine similarity threshold for
                title-based fuzzy matching (0.0-1.0).

        Returns:
            Deduplicated list of paper dicts.
        """
        if not papers:
            return []

        if len(papers) <= 1:
            return papers

        initial_count = len(papers)

        # --- Pass 1: DOI exact match ---
        doi_groups: dict[str, list[dict]] = {}
        no_doi_papers: list[dict] = []

        for p in papers:
            doi = self._extract_doi(p)
            if doi:
                if doi in doi_groups:
                    doi_groups[doi].append(p)
                else:
                    doi_groups[doi] = [p]
            else:
                no_doi_papers.append(p)

        # Select best paper from each DOI group
        pass1_deduped: list[dict] = []
        for group in doi_groups.values():
            best = self._select_best_paper(group)
            pass1_deduped.append(best)

        doi_deduped = len(papers) - len(pass1_deduped) - len(no_doi_papers)
        logger.debug(
            f"[Deduplicator] DOI pass: removed {doi_deduped} duplicates, "
            f"{len(pass1_deduped)} unique DOIs, "
            f"{len(no_doi_papers)} papers without DOI → pass 2"
        )

        # --- Pass 2: Fuzzy title match for papers without DOI ---
        # Combine pass1 results (with DOI) and no-DOI papers for title matching
        to_dedup = pass1_deduped + no_doi_papers
        pass2_deduped = self._fuzzy_title_dedup(to_dedup, title_threshold)

        final_count = len(pass2_deduped)
        logger.info(
            f"[Deduplicator] {initial_count} → {final_count} papers "
            f"(removed {initial_count - final_count} duplicates)"
        )
        return pass2_deduped

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_doi(paper: dict) -> Optional[str]:
        """Extract DOI from a paper dict."""
        # Try direct doi field
        doi = paper.get("doi", "")
        if doi:
            return str(doi).strip().lower()

        # Try metadata nested
        meta = paper.get("metadata", {})
        if isinstance(meta, dict):
            doi = meta.get("doi", "")
            if doi:
                return str(doi).strip().lower()

        return None

    @staticmethod
    def _normalize_title(title: str) -> str:
        """Normalize a title for fuzzy comparison."""
        if not title:
            return ""
        # Lowercase
        t = title.lower()
        # Remove punctuation except spaces
        t = re.sub(r"[^\w\s]", " ", t)
        # Collapse whitespace
        t = re.sub(r"\s+", " ", t).strip()
        # Take first 15 words (enough for disambiguation)
        words = t.split()[:15]
        return " ".join(words)

    @staticmethod
    def _select_best_paper(papers: list[dict]) -> dict:
        """Select the paper with richest metadata from a duplicate group.

        Priority: prefer papers with more non-empty fields,
        then higher confidence, then academic source over cache.
        """
        if len(papers) == 1:
            return papers[0]

        def _richness(p: dict) -> tuple[int, float, int]:
            """Score paper richness: (filled_fields, confidence, source_rank)."""
            filled = sum(
                1 for k in ("title", "abstract", "doi", "year", "citations", "venue")
                if p.get(k)
            )
            confidence = float(p.get("confidence", 0.5))
            # Prefer academic sources over local cache
            source = p.get("source", "")
            source_rank = 0 if "academic" in source else 1
            return (filled, confidence, -source_rank)

        papers_sorted = sorted(papers, key=_richness, reverse=True)
        return papers_sorted[0]

    def _fuzzy_title_dedup(
        self,
        papers: list[dict],
        threshold: float,
    ) -> list[dict]:
        """Deduplicate papers by fuzzy title matching using embeddings."""
        if len(papers) <= 1:
            return papers

        # Build normalized titles
        titles = [self._normalize_title(
            p.get("title", p.get("metadata", {}).get("title", ""))
        ) for p in papers]

        # Filter out empty titles
        valid_indices = [i for i, t in enumerate(titles) if t]
        if len(valid_indices) <= 1:
            return papers

        valid_titles = [titles[i] for i in valid_indices]

        try:
            # Batch-encode all titles
            embeddings = self.embedding_model.encode(
                valid_titles, normalize_embeddings=True
            )
        except Exception as e:
            logger.warning(f"[Deduplicator] Embedding encoding failed: {e}")
            # Fallback: exact title match only
            seen: set[str] = set()
            result = []
            for i, p in enumerate(papers):
                t = titles[i]
                if t and t in seen:
                    continue
                if t:
                    seen.add(t)
                result.append(p)
            return result

        # Greedy clustering: iterate papers, merge if similar to any existing
        clusters: list[list[int]] = []  # list of index groups
        assigned: set[int] = set()

        for i in range(len(valid_indices)):
            if i in assigned:
                continue

            # Check similarity against all unassigned later papers
            cluster = [i]
            assigned.add(i)

            for j in range(i + 1, len(valid_indices)):
                if j in assigned:
                    continue
                sim = float(np.dot(embeddings[i], embeddings[j]))
                if sim >= threshold:
                    cluster.append(j)
                    assigned.add(j)

            clusters.append(cluster)

        # Build result: best paper from each cluster
        result = []
        for cluster in clusters:
            group_papers = [papers[valid_indices[idx]] for idx in cluster]
            result.append(self._select_best_paper(group_papers))

        return result
