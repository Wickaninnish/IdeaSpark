"""Evidence Alignment module for Research Verification Runtime.

Aligns collected evidence against claims across multiple dimensions:
semantic overlap, method overlap, dataset overlap, contradiction detection, etc.
"""

import logging
from typing import Optional

import numpy as np

from ideaspark.models import (
    Claim,
    ClaimVerdict,
    EvidenceItem,
    IdeaProposal,
    RelationType,
    VerificationStatus,
)

logger = logging.getLogger(__name__)


class EvidenceAligner:
    """Align evidence items against research claims across multiple dimensions.
    
    Dimensions:
    - Semantic Overlap: embedding-based similarity
    - Method Overlap: keyword + structural analysis
    - Dataset/Benchmark Overlap: data source matching
    - Architectural Similarity: component-level matching
    - Novelty Delta: how much truly new content remains
    - Contradiction Detection: conflicting evidence
    - Implementation Support: evidence of feasibility
    """

    def __init__(self):
        """Initialize Evidence Aligner."""
        self._embedding_model = None

    @property
    def embedding_model(self):
        """Lazy-load the embedding model."""
        if self._embedding_model is None:
            from ideaspark.knowledge.vectorstore import get_embedding_model
            self._embedding_model = get_embedding_model()
        return self._embedding_model

    def align(
        self,
        claims: list[Claim],
        verdicts: list[ClaimVerdict],
        idea: Optional[IdeaProposal] = None,
    ) -> dict:
        """Perform multi-dimensional evidence alignment.
        
        Args:
            claims: List of extracted claims
            verdicts: List of claim verdicts with evidence
            idea: Optional idea for additional context
            
        Returns:
            Alignment analysis dict with dimension scores
        """
        all_evidence = []
        for v in verdicts:
            all_evidence.extend(v.evidence)

        # Compute per-dimension alignment scores
        semantic_overlap = self._compute_semantic_overlap(claims, all_evidence, idea)
        method_overlap = self._compute_method_overlap(claims, verdicts)
        contradiction_score = self._compute_contradiction_score(verdicts)
        implementation_support = self._compute_implementation_support(verdicts)
        novelty_delta = self._compute_novelty_delta(verdicts)

        return {
            "semantic_overlap": semantic_overlap,
            "method_overlap": method_overlap,
            "contradiction_score": contradiction_score,
            "implementation_support": implementation_support,
            "novelty_delta": novelty_delta,
            "total_evidence_count": len(all_evidence),
            "evidence_per_claim": len(all_evidence) / max(len(claims), 1),
        }

    # H3c: relation types that represent overlapping / related work. Previously
    # only PRIOR_ART was considered, which let an LLM zero out novelty overlap
    # simply by tagging overlapping work as "supports"/"neutral". We now weight
    # all overlap-bearing relation types (prior_art highest).
    _OVERLAP_RELATION_WEIGHTS = {
        RelationType.PRIOR_ART: 1.0,
        RelationType.SUPPORTS: 0.85,
        RelationType.NEUTRAL: 0.6,
    }

    def _compute_semantic_overlap(
        self,
        claims: list[Claim],
        evidence: list[EvidenceItem],
        idea: Optional[IdeaProposal] = None,
    ) -> float:
        """Compute semantic overlap between idea/claims and evidence.

        Uses embedding similarity to measure how much the evidence
        semantically overlaps with the research claims.

        H3c: considers prior_art + supports + neutral evidence (not just the
        exact "prior_art" enum), weighting prior_art highest, so overlapping
        work tagged with a different relation still counts against novelty.

        Returns:
            Float 0-1, where 1 means complete semantic overlap (bad for novelty)
        """
        if not evidence or not claims:
            return 0.0

        try:
            # Build idea representation
            claim_texts = [c.statement for c in claims]
            idea_text = " ".join(claim_texts)
            if idea:
                idea_text = f"{idea.title} {idea.hypothesis} {idea.transferred_method}"

            idea_emb = self.embedding_model.encode(idea_text, normalize_embeddings=True)

            # Compute weighted max similarity across all overlap-bearing evidence
            weighted_similarities = []
            for ev in evidence:
                weight = self._OVERLAP_RELATION_WEIGHTS.get(ev.relation_type)
                if weight is None:
                    continue  # e.g. CONTRADICTS does not signal overlap
                ev_text = f"{ev.title} {ev.content}"
                ev_emb = self.embedding_model.encode(ev_text, normalize_embeddings=True)
                sim = float(np.dot(idea_emb, ev_emb))
                weighted_similarities.append(sim * weight)

            if not weighted_similarities:
                return 0.0

            # Return the highest weighted overlap as the overlap score
            return max(0.0, min(1.0, max(weighted_similarities)))

        except Exception as e:
            logger.warning(f"Semantic overlap computation failed: {e}")
            return 0.0

    def _compute_method_overlap(
        self,
        claims: list[Claim],
        verdicts: list[ClaimVerdict],
    ) -> float:
        """Compute method overlap from verdicts.
        
        Checks how many method-type claims have high overlap.
        
        Returns:
            Float 0-1, average overlap level for method/architecture claims
        """
        method_overlaps = []
        for v in verdicts:
            # Find the corresponding claim
            matching_claims = [c for c in claims if c.id == v.claim_id]
            if matching_claims:
                claim = matching_claims[0]
                if claim.claim_type.value in ("method", "architecture", "novelty"):
                    method_overlaps.append(v.overlap_level)

        if not method_overlaps:
            return 0.0
        return sum(method_overlaps) / len(method_overlaps)

    def _compute_contradiction_score(self, verdicts: list[ClaimVerdict]) -> float:
        """Compute contradiction ratio from evidence.
        
        Returns:
            Float 0-1, ratio of contradicting evidence to total evidence
        """
        total_evidence = 0
        contradictions = 0

        for v in verdicts:
            for ev in v.evidence:
                total_evidence += 1
                if ev.relation_type == RelationType.CONTRADICTS:
                    contradictions += 1

        if total_evidence == 0:
            return 0.0
        return contradictions / total_evidence

    def _compute_implementation_support(self, verdicts: list[ClaimVerdict]) -> float:
        """Compute implementation support score.
        
        Checks for evidence that supports feasibility (code exists, APIs valid, etc.)
        
        Returns:
            Float 0-1, higher = more implementation support found
        """
        support_signals = 0
        total_feasibility_claims = 0

        for v in verdicts:
            # Count supporting evidence for feasibility
            for ev in v.evidence:
                if ev.relation_type == RelationType.SUPPORTS:
                    if ev.source in ("github", "search_code"):
                        support_signals += 2  # Code evidence is strong
                    else:
                        support_signals += 1

            # Check if this is a feasibility/architecture verdict
            if v.status == VerificationStatus.VERIFIED:
                total_feasibility_claims += 1

        # Normalize
        if support_signals == 0:
            return 0.3  # Default moderate when no evidence
        return min(1.0, support_signals / max(len(verdicts), 1) * 0.5)

    def _compute_novelty_delta(self, verdicts: list[ClaimVerdict]) -> float:
        """Compute remaining novelty after verification.
        
        Higher = more novelty remains (good).
        
        Returns:
            Float 0-1, proportion of claims that remain novel
        """
        if not verdicts:
            return 0.5  # Default uncertain

        novel_count = 0
        for v in verdicts:
            if v.status == VerificationStatus.VERIFIED:
                novel_count += 1
            elif v.status == VerificationStatus.PARTIAL_OVERLAP:
                novel_count += 0.5  # Partially novel

        return novel_count / len(verdicts)
