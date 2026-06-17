"""Stage 4: Multi-View Scoring for Funnel Retrieval Architecture.

Scores papers across 6 complementary views without any LLM calls:
  1. Semantic View: embedding cosine similarity (idea vs paper)
  2. Method View: keyword overlap on transferred_method/components
  3. Claim View: hypothesis keyword overlap vs paper
  4. Topology View: citation count normalized
  5. Citation View: venue prestige boost
  6. Failure View: research memory failure_case match

Weighted aggregation produces a composite threat score per paper.
"""

import logging
from typing import Optional

import numpy as np

from ideaspark.models import IdeaProposal

logger = logging.getLogger(__name__)

# Top venues that signal high threat potential
_TOP_VENUES = {
    "cvpr", "iccv", "eccv", "neurips", "nips",
    "icml", "aaai", "ijcai", "iclr", "acl",
    "emnlp", "miccai", "tpami", "ijcv", "tip",
    "isprs", "tgrs", "jstars",
}

# Default view weights for aggregation
_DEFAULT_WEIGHTS = {
    "semantic": 0.30,
    "method": 0.15,
    "claim": 0.20,
    "topology": 0.10,
    "citation": 0.10,
    "failure": 0.15,
}


class MultiViewScorer:
    """Score papers across 6 views for comprehensive threat assessment.

    All views are purely computational — zero LLM calls.
    Uses shared SentenceTransformer for embeddings.
    """

    def __init__(self):
        """Initialize MultiViewScorer with lazy-loaded embedding model."""
        self._embedding_model = None
        self._vector_store = None

    @property
    def embedding_model(self):
        """Lazy-load the embedding model."""
        if self._embedding_model is None:
            from ideaspark.knowledge.vectorstore import get_embedding_model
            self._embedding_model = get_embedding_model()
        return self._embedding_model

    @property
    def vector_store(self):
        """Lazy-load VectorStore for failure view."""
        if self._vector_store is None:
            from ideaspark.knowledge.vectorstore import VectorStore
            self._vector_store = VectorStore()
        return self._vector_store

    def score(
        self,
        idea: IdeaProposal,
        papers: list[dict],
        top_n: int = 100,
        weights: Optional[dict[str, float]] = None,
    ) -> list[dict]:
        """Score papers across 6 views and rank by composite threat.

        Args:
            idea: The research idea to compare against.
            papers: List of paper dicts from deduplication.
            top_n: Return top-N papers sorted by threat score.
            weights: Optional per-view weight overrides.

        Returns:
            Papers enriched with view_scores dict and aggregated_threat,
            sorted by aggregated_threat descending, capped at top_n.
        """
        if not papers:
            return []

        w = weights or _DEFAULT_WEIGHTS

        try:
            # Pre-compute idea text and embedding once
            idea_text = self._build_idea_text(idea)
            idea_emb = self.embedding_model.encode(
                idea_text, normalize_embeddings=True
            )
        except Exception as e:
            logger.warning(f"[MultiViewScorer] Idea embedding failed: {e}")
            return papers[:top_n]

        # Extract paper texts
        paper_texts = [self._build_paper_text(p) for p in papers]

        # Batch-encode all paper texts
        try:
            paper_embs = self.embedding_model.encode(
                paper_texts, normalize_embeddings=True
            )
        except Exception as e:
            logger.warning(f"[MultiViewScorer] Paper embedding failed: {e}")
            # Fallback: return papers sorted by existing confidence
            papers_sorted = sorted(
                papers,
                key=lambda p: float(p.get("confidence", 0.5)),
                reverse=True,
            )
            return papers_sorted[:top_n]

        # Compute view scores for each paper
        idea_keywords = self._extract_keywords(idea_text)
        hypothesis_keywords = self._extract_keywords(idea.hypothesis or "")
        method_keywords = set()
        if idea.transferred_method:
            method_keywords = self._extract_keywords(idea.transferred_method)
        if idea.key_components:
            for comp in idea.key_components:
                method_keywords.update(self._extract_keywords(comp))

        for i, paper in enumerate(papers):
            paper_text = paper_texts[i]
            paper_emb = paper_embs[i]

            # View 1: Semantic overlap
            semantic = float(np.dot(idea_emb, paper_emb))
            semantic = max(0.0, min(1.0, semantic))

            # View 2: Method keyword overlap
            paper_kw = self._extract_keywords(paper_text)
            method_overlap = self._jaccard(method_keywords, paper_kw)

            # View 3: Claim/hypothesis keyword overlap
            claim_overlap = self._jaccard(hypothesis_keywords, paper_kw)

            # View 4: Topology (citation count normalized)
            citations = paper.get("citations", 0)
            if isinstance(citations, (int, float)):
                topology = min(1.0, float(citations) / 1000.0)
            else:
                topology = 0.0

            # View 5: Citation prestige (venue check)
            venue = str(paper.get("venue", "")).lower()
            citation_prestige = 1.0 if any(
                v in venue for v in _TOP_VENUES
            ) else 0.5

            # View 6: Failure match (check research memory)
            title = self._get_title(paper)
            failure_score = self._check_failure_memory(title)

            # Weighted aggregation
            aggregated = (
                w.get("semantic", 0.30) * semantic
                + w.get("method", 0.15) * method_overlap
                + w.get("claim", 0.20) * claim_overlap
                + w.get("topology", 0.10) * topology
                + w.get("citation", 0.10) * citation_prestige
                + w.get("failure", 0.15) * failure_score
            )

            paper["view_scores"] = {
                "semantic": round(semantic, 4),
                "method": round(method_overlap, 4),
                "claim": round(claim_overlap, 4),
                "topology": round(topology, 4),
                "citation": round(citation_prestige, 4),
                "failure": round(failure_score, 4),
            }
            paper["aggregated_threat"] = round(aggregated, 4)

        # Sort by aggregated threat descending
        papers_sorted = sorted(
            papers,
            key=lambda p: float(p.get("aggregated_threat", 0.0)),
            reverse=True,
        )

        logger.info(
            f"[MultiViewScorer] Scored {len(papers)} papers, "
            f"top threat={papers_sorted[0].get('aggregated_threat', 0):.3f}"
            if papers_sorted else "[MultiViewScorer] No papers to score"
        )

        return papers_sorted[:top_n]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_idea_text(idea: IdeaProposal) -> str:
        """Build a text representation of the idea for embedding."""
        parts = [
            idea.title or "",
            idea.hypothesis or "",
            idea.transferred_method or "",
            idea.painpoint or "",
        ]
        if idea.key_components:
            parts.append(" ".join(idea.key_components))
        return " ".join(filter(None, parts))

    @staticmethod
    def _build_paper_text(paper: dict) -> str:
        """Build a text representation of a paper for embedding."""
        title = paper.get("title", paper.get("metadata", {}).get("title", ""))
        abstract = paper.get("abstract", paper.get("metadata", {}).get("abstract", ""))
        return f"{title} {abstract}"[:1000]

    @staticmethod
    def _get_title(paper: dict) -> str:
        """Get the paper title, handling nested metadata."""
        return str(
            paper.get("title", paper.get("metadata", {}).get("title", ""))
        )

    @staticmethod
    def _extract_keywords(text: str) -> set[str]:
        """Extract lowercase keywords from text."""
        if not text:
            return set()
        # Simple: split on non-alphanumeric, filter short words
        words = set()
        for w in re_split(r"[^a-zA-Z0-9]+", text.lower()):
            w = w.strip()
            if len(w) > 2 and w not in {
                "the", "and", "for", "that", "this", "with", "from",
                "are", "was", "has", "have", "been", "can", "not",
                "but", "its", "will", "would", "could", "should",
            }:
                words.add(w)
        return words

    @staticmethod
    def _jaccard(set_a: set[str], set_b: set[str]) -> float:
        """Compute Jaccard similarity between two keyword sets."""
        if not set_a or not set_b:
            return 0.0
        intersection = len(set_a & set_b)
        union = len(set_a | set_b)
        return intersection / union if union > 0 else 0.0

    def _check_failure_memory(self, title: str) -> float:
        """Check if this paper title appears in failure_case memory.

        Returns:
            1.0 if the title matches known failure cases,
            0.0 otherwise.
        """
        if not title:
            return 0.0

        try:
            results = self.vector_store.retrieve_memory(
                query=title,
                top_k=3,
            )
            for r in results:
                meta = r.get("metadata", {})
                if meta.get("memory_type") == "failure_case":
                    sim = r.get("similarity", 0)
                    if sim and sim > 0.7:
                        return 1.0
        except Exception:
            pass

        return 0.0


# Module-level alias for re.split to avoid import at class level
import re as _re


def re_split(pattern: str, text: str) -> list[str]:
    """Split text by regex pattern."""
    return _re.split(pattern, text)
