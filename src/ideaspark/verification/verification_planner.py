"""Verification Planner for Research Verification Runtime.

Decides the next verification action based on current state:
- Continue searching (insufficient evidence)
- Accept (all gates pass)
- Targeted refinement (specific failures)
- Reject (irrecoverable failures)

Also implements termination conditions to prevent infinite loops.
"""

import logging
from typing import Optional

from ideaspark.config.settings import get_settings
from ideaspark.models import VerificationAction, VerificationResult

logger = logging.getLogger(__name__)


class VerificationPlanner:
    """Decision engine for the verification loop.
    
    Implements four termination conditions:
    1. Improvement Plateau: delta_improvement < epsilon
    2. Confidence Threshold: all metrics above thresholds
    3. Retrieval Saturation: consecutive results highly similar
    4. Search Budget: exceeded maximum API calls
    """

    def __init__(self):
        """Initialize Verification Planner."""
        self.settings = get_settings()

    def decide(
        self,
        current_result: VerificationResult,
        history: list[dict],
        search_budget_remaining: int,
    ) -> dict:
        """Make a verification decision.
        
        Args:
            current_result: Current VerificationResult
            history: List of previous verification round summaries
            search_budget_remaining: Remaining search budget
            
        Returns:
            Decision dict with:
                - action: VerificationAction
                - reason: str explanation
                - should_stop: bool
                - refinement_targets: list[str] (if action is refinement)
        """
        # Check termination conditions first
        termination = self._check_termination(
            current_result, history, search_budget_remaining
        )
        if termination:
            return termination

        # Otherwise, use the action from ConfidenceEstimator
        action = current_result.recommended_action
        reason = self._build_reason(current_result)

        return {
            "action": action,
            "reason": reason,
            "should_stop": action == VerificationAction.ACCEPT,
            "refinement_targets": current_result.refinement_targets,
        }

    def _check_termination(
        self,
        current_result: VerificationResult,
        history: list[dict],
        search_budget_remaining: int,
    ) -> Optional[dict]:
        """Check if any termination condition is met.
        
        Returns:
            Decision dict if termination triggered, None otherwise
        """
        settings = self.settings

        # Condition 1: Search Budget Exhausted
        if search_budget_remaining <= 0:
            logger.info("[VerificationPlanner] Termination: Search budget exhausted")
            # Force a decision based on current state
            action = self._force_decision(current_result)
            return {
                "action": action,
                "reason": "搜索预算已耗尽，基于已有证据做最终决策",
                "should_stop": True,
                "refinement_targets": current_result.refinement_targets if action == VerificationAction.TARGETED_REFINEMENT else [],
            }

        # Condition 2: Max Rounds Reached
        if current_result.verification_rounds >= settings.verification_max_rounds:
            logger.info("[VerificationPlanner] Termination: Max rounds reached")
            action = self._force_decision(current_result)
            return {
                "action": action,
                "reason": f"已达到最大验证轮次 ({settings.verification_max_rounds})",
                "should_stop": True,
                "refinement_targets": current_result.refinement_targets if action == VerificationAction.TARGETED_REFINEMENT else [],
            }

        # Condition 3: Improvement Plateau
        if len(history) >= 2:
            recent = history[-2:]
            prev_confidence = recent[0].get("overall_confidence", 0)
            curr_confidence = current_result.overall_confidence
            delta = abs(curr_confidence - prev_confidence)

            if delta < settings.verification_improvement_epsilon:
                logger.info(
                    f"[VerificationPlanner] Termination: Improvement plateau "
                    f"(delta={delta:.4f} < epsilon={settings.verification_improvement_epsilon})"
                )
                action = self._force_decision(current_result)
                return {
                    "action": action,
                    "reason": f"改善已趋于平稳 (Δ={delta:.4f})，停止验证",
                    "should_stop": True,
                    "refinement_targets": current_result.refinement_targets if action == VerificationAction.TARGETED_REFINEMENT else [],
                }

        # Condition 4: Retrieval Saturation (evidence not growing)
        if len(history) >= 3:
            recent_evidence_counts = [h.get("total_evidence_count", 0) for h in history[-3:]]
            current_count = current_result.total_evidence_count
            # If evidence count hasn't grown in 3 rounds
            if all(c >= current_count for c in recent_evidence_counts):
                logger.info("[VerificationPlanner] Termination: Retrieval saturation")
                action = self._force_decision(current_result)
                return {
                    "action": action,
                    "reason": "连续搜索未获得新证据（检索饱和）",
                    "should_stop": True,
                    "refinement_targets": current_result.refinement_targets if action == VerificationAction.TARGETED_REFINEMENT else [],
                }

        # Condition 5: Already accepted by confidence estimator
        if current_result.recommended_action == VerificationAction.ACCEPT:
            return {
                "action": VerificationAction.ACCEPT,
                "reason": "所有验证门控通过",
                "should_stop": True,
                "refinement_targets": [],
            }

        # No termination triggered
        return None

    def _force_decision(self, result: VerificationResult) -> VerificationAction:
        """Force a final decision when termination is triggered.
        
        Uses relaxed thresholds since we're being forced to decide.
        """
        # If overall confidence is reasonable, accept
        if result.overall_confidence >= 0.6:
            return VerificationAction.ACCEPT

        # If novelty is the only issue and it's borderline
        if (
            result.feasibility_confidence >= 0.7
            and result.contradiction_ratio <= 0.3
            and result.novelty_confidence >= 0.5
        ):
            return VerificationAction.ACCEPT

        # If clearly problematic, suggest refinement
        if result.contradiction_ratio > 0.4:
            return VerificationAction.REJECT

        return VerificationAction.TARGETED_REFINEMENT

    def _build_reason(self, result: VerificationResult) -> str:
        """Build a human-readable reason for the current action."""
        action = result.recommended_action
        metrics = (
            f"novelty={result.novelty_confidence:.2f}, "
            f"feasibility={result.feasibility_confidence:.2f}, "
            f"evidence={result.evidence_density:.2f}, "
            f"contradiction={result.contradiction_ratio:.2f}"
        )

        if action == VerificationAction.ACCEPT:
            return f"验证通过 ({metrics})"
        elif action == VerificationAction.REJECT:
            return f"验证失败 ({metrics})"
        elif action == VerificationAction.TARGETED_REFINEMENT:
            targets = ", ".join(result.refinement_targets[:3])
            return f"需定向修复: {targets} ({metrics})"
        else:
            return f"证据不足，继续搜索 ({metrics})"
