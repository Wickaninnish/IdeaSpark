"""Level 0 Idea Screening — cheap embedding overlap filter.

Computes cosine similarity between the idea (title + hypothesis + transferred
method) and each retrieved paper. If the maximum similarity exceeds a
configurable kill threshold the idea is considered too similar to existing
work and is rejected *without any LLM call*.

This is the fastest and cheapest filter in the verification pipeline.
"""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

from ideaspark.config.settings import get_settings

logger = logging.getLogger(__name__)


@dataclass
class ScreeningResult:
    """Result of a Level 0 screening check."""

    action: str  # "pass" | "reject"
    overlap_score: float
    most_similar_paper: Optional[str]
    reason: str

    def to_dict(self) -> dict:
        return {
            "action": self.action,
            "overlap_score": round(self.overlap_score, 4),
            "most_similar_paper": self.most_similar_paper,
            "reason": self.reason,
        }


class IdeaScreener:
    """Cheap L0 screener using embedding cosine similarity.

    No LLM calls — only sentence-transformer encoding.
    """

    def __init__(self):
        self._embedding_model = None

    @property
    def embedding_model(self):
        """Lazy-load the embedding model (shared with EvidenceAligner)."""
        if self._embedding_model is None:
            from ideaspark.knowledge.vectorstore import get_embedding_model

            self._embedding_model = get_embedding_model()
        return self._embedding_model

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def screen(
        self,
        idea_title: str,
        idea_hypothesis: str,
        idea_transferred_method: str,
        retrieved_papers: list[dict],
    ) -> ScreeningResult:
        """Screen an idea against retrieved papers.

        Args:
            idea_title: Idea title text.
            idea_hypothesis: Idea hypothesis text.
            idea_transferred_method: Transferred method description.
            retrieved_papers: List of paper dicts (same shape as in ResearchState).

        Returns:
            ScreeningResult with action "pass" or "reject".
        """
        settings = get_settings()

        if not retrieved_papers:
            return ScreeningResult(
                action="pass",
                overlap_score=0.0,
                most_similar_paper=None,
                reason="No papers to compare against",
            )

        if not settings.verification_l0_enabled:
            return ScreeningResult(
                action="pass",
                overlap_score=0.0,
                most_similar_paper=None,
                reason="L0 screening disabled",
            )

        try:
            # Build idea text representation
            idea_text = f"{idea_title} {idea_hypothesis} {idea_transferred_method}"
            idea_emb = self.embedding_model.encode(
                idea_text, normalize_embeddings=True
            )

            # Compute similarity to each paper
            max_sim = -1.0
            best_paper_title: Optional[str] = None

            for paper in retrieved_papers:
                paper_text = self._paper_to_text(paper)
                if not paper_text:
                    continue
                paper_emb = self.embedding_model.encode(
                    paper_text, normalize_embeddings=True
                )
                sim = float(np.dot(idea_emb, paper_emb))
                if sim > max_sim:
                    max_sim = sim
                    best_paper_title = self._paper_title(paper)

            kill_threshold = settings.verification_l0_kill_threshold

            if max_sim >= kill_threshold:
                return ScreeningResult(
                    action="reject",
                    overlap_score=max_sim,
                    most_similar_paper=best_paper_title,
                    reason=(
                        f"想法与已有论文高度相似 (overlap={max_sim:.3f} "
                        f">= {kill_threshold}): {best_paper_title}"
                    ),
                )

            return ScreeningResult(
                action="pass",
                overlap_score=max_sim,
                most_similar_paper=best_paper_title,
                reason=(
                    f"想法与已有论文相似度在可接受范围内 "
                    f"(overlap={max_sim:.3f} < {kill_threshold})"
                ),
            )

        except Exception as e:
            logger.warning(f"[IdeaScreener] Screening failed: {e}")
            # On failure, let the idea pass (fail-open)
            return ScreeningResult(
                action="pass",
                overlap_score=0.0,
                most_similar_paper=None,
                reason=f"Screening failed ({e}), passing through",
            )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _paper_to_text(paper: dict) -> str:
        """Extract text from a paper dict for embedding."""
        parts = []
        if isinstance(paper, dict):
            metadata = paper.get("metadata", {})
            title = metadata.get("title", paper.get("title", ""))
            doc = paper.get("document", "")
            if title:
                parts.append(title)
            if doc:
                parts.append(doc[:500])
        return " ".join(parts)

    @staticmethod
    def _paper_title(paper: dict) -> str:
        """Get a human-readable title from a paper dict."""
        if isinstance(paper, dict):
            metadata = paper.get("metadata", {})
            return metadata.get("title", paper.get("title", "Unknown"))
        return "Unknown"
