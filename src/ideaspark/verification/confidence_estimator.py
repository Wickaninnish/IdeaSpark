"""Confidence Estimator for Research Verification Runtime.

Computes multi-dimensional confidence metrics from claim verdicts
and evidence alignment results to produce a final VerificationResult.
"""

import logging
from typing import Optional

from ideaspark.config.settings import get_settings
from ideaspark.models import (
    Claim,
    ClaimVerdict,
    ClaimType,
    IdeaProposal,
    RelationType,
    VerificationAction,
    VerificationResult,
    VerificationStatus,
)

logger = logging.getLogger(__name__)


class ConfidenceEstimator:
    """Compute multi-dimensional confidence metrics.
    
    Produces a VerificationResult with:
    - novelty_confidence
    - feasibility_confidence
    - evidence_density
    - contradiction_ratio
    - implementation_support
    - experimental_grounding
    - recommended_action
    - refinement_targets
    """

    def __init__(self):
        """Initialize Confidence Estimator."""
        self.settings = get_settings()

    @staticmethod
    def _is_grounded(ev) -> bool:
        """Whether an evidence item was reconciled against a retrieved document.

        H3: VerificationAgent tags each EvidenceItem with a `grounded` boolean
        after cross-checking it against self._collected_papers. Items lacking
        the attribute (e.g. produced by a path that didn't reconcile) default to
        ungrounded so they cannot inflate confidence gates.
        """
        return bool(getattr(ev, "grounded", False))

    @classmethod
    def _count_grounded_evidence(cls, verdicts: list[ClaimVerdict]) -> int:
        """Total number of grounded evidence items across all verdicts (H3)."""
        return sum(
            1 for v in verdicts for ev in v.evidence if cls._is_grounded(ev)
        )

    def estimate(
        self,
        idea: IdeaProposal,
        claims: list[Claim],
        verdicts: list[ClaimVerdict],
        alignment: dict,
        verification_round: int = 1,
        search_budget_used: int = 0,
    ) -> VerificationResult:
        """Compute full verification result with confidence metrics.
        
        Args:
            idea: The research idea being verified
            claims: Extracted claims
            verdicts: Verification verdicts for each claim
            alignment: Evidence alignment analysis from EvidenceAligner
            verification_round: Current round number
            search_budget_used: Total search budget consumed
            
        Returns:
            Complete VerificationResult
        """
        # Compute each confidence dimension
        novelty_confidence = self._compute_novelty_confidence(claims, verdicts, alignment)
        feasibility_confidence = self._compute_feasibility_confidence(claims, verdicts, alignment)
        evidence_density = self._compute_evidence_density(claims, verdicts)
        contradiction_ratio = alignment.get("contradiction_score", 0.0)
        implementation_support = alignment.get("implementation_support", 0.3)
        experimental_grounding = self._compute_experimental_grounding(claims, verdicts)

        # Total evidence count
        total_evidence = sum(len(v.evidence) for v in verdicts)

        # Determine recommended action and refinement targets
        recommended_action, refinement_targets = self._determine_action(
            novelty_confidence=novelty_confidence,
            feasibility_confidence=feasibility_confidence,
            evidence_density=evidence_density,
            contradiction_ratio=contradiction_ratio,
            claims=claims,
            verdicts=verdicts,
        )

        result = VerificationResult(
            idea_id=idea.id,
            claims=claims,
            verdicts=verdicts,
            novelty_confidence=novelty_confidence,
            feasibility_confidence=feasibility_confidence,
            evidence_density=evidence_density,
            contradiction_ratio=contradiction_ratio,
            implementation_support=implementation_support,
            experimental_grounding=experimental_grounding,
            recommended_action=recommended_action,
            refinement_targets=refinement_targets,
            verification_rounds=verification_round,
            total_evidence_count=total_evidence,
            search_budget_used=search_budget_used,
        )

        logger.info(
            f"[ConfidenceEstimator] Result: "
            f"novelty={novelty_confidence:.2f}, "
            f"feasibility={feasibility_confidence:.2f}, "
            f"evidence_density={evidence_density:.2f}, "
            f"contradiction={contradiction_ratio:.2f}, "
            f"action={recommended_action.value}"
        )

        return result

    def _compute_novelty_confidence(
        self,
        claims: list[Claim],
        verdicts: list[ClaimVerdict],
        alignment: dict,
    ) -> float:
        """Compute novelty confidence score.
        
        High novelty confidence means:
        - No prior art found
        - Low semantic overlap
        - Combination is genuinely new
        """
        # Start with base confidence
        base = 0.8

        # Penalize for semantic overlap with prior art
        semantic_overlap = alignment.get("semantic_overlap", 0.0)
        base -= semantic_overlap * 0.4

        # Penalize for method overlap
        method_overlap = alignment.get("method_overlap", 0.0)
        base -= method_overlap * 0.3

        # Check novelty-type claims specifically
        novelty_verdicts = [
            v for v in verdicts
            if any(c.id == v.claim_id and c.claim_type == ClaimType.NOVELTY for c in claims)
        ]
        for v in novelty_verdicts:
            if v.status == VerificationStatus.REFUTED:
                base -= 0.3
            elif v.status == VerificationStatus.PARTIAL_OVERLAP:
                base -= 0.15

        # Bonus from novelty_delta
        novelty_delta = alignment.get("novelty_delta", 0.5)
        base += novelty_delta * 0.2

        base = max(0.0, min(1.0, base))

        # H3d: optimistic-prior guard. An idea with NO grounded evidence has not
        # actually been checked against prior art, so the high base (0.8) is
        # unjustified. Cap such results at a neutral 0.5 instead of letting an
        # unverified idea sail through the novelty gate.
        if self._count_grounded_evidence(verdicts) == 0:
            base = min(base, 0.5)

        return base

    def _compute_feasibility_confidence(
        self,
        claims: list[Claim],
        verdicts: list[ClaimVerdict],
        alignment: dict,
    ) -> float:
        """Compute feasibility confidence score.
        
        High feasibility confidence means:
        - Implementation support found (code, libraries exist)
        - No critical implementation barriers
        - Architecture components are available
        """
        base = 0.6  # Start moderate

        # Boost from implementation support
        impl_support = alignment.get("implementation_support", 0.3)
        base += impl_support * 0.3

        # Check feasibility/architecture claims
        feasibility_verdicts = [
            v for v in verdicts
            if any(
                c.id == v.claim_id and c.claim_type in (ClaimType.FEASIBILITY, ClaimType.ARCHITECTURE)
                for c in claims
            )
        ]
        for v in feasibility_verdicts:
            if v.status == VerificationStatus.VERIFIED:
                base += 0.15
            elif v.status == VerificationStatus.REFUTED:
                base -= 0.25
            # Check for supporting code evidence
            for ev in v.evidence:
                if ev.relation_type == RelationType.SUPPORTS and ev.source in ("github", "search_code"):
                    base += 0.1

        base = max(0.0, min(1.0, base))

        # H3d: optimistic-prior guard. With NO grounded evidence, feasibility was
        # not actually validated (no real code/library/API checks landed), so the
        # 0.6 base is unjustified. Cap at a neutral 0.5.
        if self._count_grounded_evidence(verdicts) == 0:
            base = min(base, 0.5)

        return base

    def _compute_evidence_density(
        self,
        claims: list[Claim],
        verdicts: list[ClaimVerdict],
    ) -> float:
        """Compute evidence density score.

        Measures how well-supported the verification is by evidence.

        H3: counts ONLY grounded evidence items (those reconciled against
        documents the tools actually returned). This closes the gameability
        hole where the LLM inflated the gate by emitting more evidence dicts
        that were never backed by a real retrieval.
        """
        if not claims:
            return 0.0

        total_evidence = self._count_grounded_evidence(verdicts)
        # Ideal: at least 2 pieces of grounded evidence per claim
        ideal_count = len(claims) * 2
        density = total_evidence / max(ideal_count, 1)

        return max(0.0, min(1.0, density))

    def _compute_experimental_grounding(
        self,
        claims: list[Claim],
        verdicts: list[ClaimVerdict],
    ) -> float:
        """Compute experimental grounding score.
        
        Checks if benchmark/dataset claims are validated.
        """
        base = 0.5  # Moderate default

        experiment_verdicts = [
            v for v in verdicts
            if any(
                c.id == v.claim_id and c.claim_type in (ClaimType.BENCHMARK, ClaimType.DATASET)
                for c in claims
            )
        ]

        if not experiment_verdicts:
            return base  # No experiment claims to verify

        for v in experiment_verdicts:
            if v.status == VerificationStatus.VERIFIED:
                base += 0.2
            elif v.status == VerificationStatus.REFUTED:
                base -= 0.3  # Wrong benchmark/dataset is serious

        return max(0.0, min(1.0, base))

    def _determine_action(
        self,
        novelty_confidence: float,
        feasibility_confidence: float,
        evidence_density: float,
        contradiction_ratio: float,
        claims: list[Claim],
        verdicts: list[ClaimVerdict],
    ) -> tuple[VerificationAction, list[str]]:
        """Determine the recommended action based on confidence metrics.
        
        Multi-gate verification:
        - All pass → accept
        - Some fail → targeted_refinement with specific targets
        - Critical fail → reject
        - Insufficient evidence → continue_search
        
        Returns:
            Tuple of (action, refinement_targets)
        """
        settings = self.settings
        refinement_targets = []

        # Check multi-gate conditions
        novelty_pass = novelty_confidence >= settings.verification_novelty_threshold
        feasibility_pass = feasibility_confidence >= settings.verification_feasibility_threshold
        contradiction_pass = contradiction_ratio <= settings.verification_contradiction_max
        evidence_pass = evidence_density >= settings.verification_evidence_min

        # All gates pass → accept
        if novelty_pass and feasibility_pass and contradiction_pass and evidence_pass:
            return VerificationAction.ACCEPT, []

        # Critical failure → reject
        refuted_count = sum(1 for v in verdicts if v.status == VerificationStatus.REFUTED)
        if refuted_count >= len(verdicts) * 0.6:
            return VerificationAction.REJECT, ["多数断言被证伪，建议更换研究方向"]

        if contradiction_ratio > 0.5:
            return VerificationAction.REJECT, ["矛盾证据过多，核心假设可能不成立"]

        # Insufficient evidence → continue search
        insufficient_count = sum(
            1 for v in verdicts
            if v.status == VerificationStatus.INSUFFICIENT_EVIDENCE
        )
        if insufficient_count >= len(verdicts) * 0.5 and evidence_density < 0.3:
            return VerificationAction.CONTINUE_SEARCH, []

        # Partial failures → targeted refinement
        if not novelty_pass:
            refinement_targets.append("novelty:创新性不足，需增加独特技术组件或切换应用场景")
        if not feasibility_pass:
            refinement_targets.append("feasibility:实现可行性存疑，需简化架构或确认关键依赖")
        if not contradiction_pass:
            refinement_targets.append("contradiction:存在矛盾证据，需修改核心假设或限定适用条件")
        if not evidence_pass:
            refinement_targets.append("evidence:证据不足，需更多验证以提高置信度")

        if refinement_targets:
            return VerificationAction.TARGETED_REFINEMENT, refinement_targets

        # Default: continue searching for more evidence
        return VerificationAction.CONTINUE_SEARCH, []
