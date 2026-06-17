"""Runtime Governor — global runtime control for the verification pipeline.

Pure Python module (no LLM calls) that provides:
- Early stopping: confidence above threshold → accept immediately
- Plateau detection: improvement below epsilon for N rounds → stop
- Pivot decision: repeated refinement below threshold → reject + pivot
- Time budget: total runtime exceeded → force stop
- Budget control: search budget exhausted → force stop

Integrates with VerificationPlanner: Governor runs first; if it says stop,
the planner skips ConfidenceEstimator and returns the Governor's decision.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from ideaspark.config.settings import get_settings

logger = logging.getLogger(__name__)


@dataclass
class GovernorDecision:
    """Decision returned by the Runtime Governor."""

    action: str  # "continue" | "early_stop" | "pivot" | "budget_exhausted" | "plateau" | "max_rounds"
    reason: str
    metrics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "action": self.action,
            "reason": self.reason,
            "metrics": self.metrics,
        }


class RuntimeGovernor:
    """Global runtime control for verification loops.

    Pure Python — no LLM calls, fully testable with pytest.
    """

    def __init__(
        self,
        time_budget_minutes: Optional[int] = None,
        pivot_threshold: Optional[float] = None,
        plateau_window: Optional[int] = None,
    ):
        settings = get_settings()
        self.time_budget_minutes = (
            time_budget_minutes
            if time_budget_minutes is not None
            else getattr(settings, "governor_time_budget_minutes", 30)
        )
        self.pivot_threshold = (
            pivot_threshold
            if pivot_threshold is not None
            else getattr(settings, "governor_pivot_threshold", 0.3)
        )
        self.plateau_window = (
            plateau_window
            if plateau_window is not None
            else getattr(settings, "governor_plateau_window", 2)
        )
        self.epsilon = settings.verification_improvement_epsilon
        self.max_rounds = settings.verification_max_rounds

        self._start_time: float = time.time()

    def reset_clock(self) -> None:
        """Reset the time-budget clock to now.

        The Governor lives inside a lazily-cached planner singleton, so in a
        long-lived process (e.g. the GUI) its clock would otherwise keep
        running across separate research runs and could force-stop a fresh run
        immediately. Call this at the start of each workflow run.
        """
        self._start_time = time.time()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(self, state_snapshot: dict) -> GovernorDecision:
        """Evaluate the current state and return a Governor decision.

        Args:
            state_snapshot: Dict with keys:
                - overall_confidence: float (0-1)
                - verification_round: int
                - remaining_budget: int
                - history: list[dict] with past round summaries
                - refinement_count: int (consecutive refinements without accept)

        Returns:
            GovernorDecision
        """
        metrics = self._build_metrics(state_snapshot)

        # Check 1: Time budget
        decision = self._check_time_budget(metrics)
        if decision:
            return decision

        # Check 2: Search budget exhausted
        decision = self._check_budget(state_snapshot, metrics)
        if decision:
            return decision

        # Check 3: Max rounds reached
        decision = self._check_max_rounds(state_snapshot, metrics)
        if decision:
            return decision

        # Check 4: Early stopping (high confidence)
        decision = self._check_early_stop(state_snapshot, metrics)
        if decision:
            return decision

        # Check 5: Plateau detection
        decision = self._check_plateau(state_snapshot, metrics)
        if decision:
            return decision

        # Check 6: Pivot decision (too many refinements without progress)
        decision = self._check_pivot(state_snapshot, metrics)
        if decision:
            return decision

        # All checks passed — continue
        return GovernorDecision(
            action="continue",
            reason="所有 Governor 检查通过，继续验证",
            metrics=metrics,
        )

    # ------------------------------------------------------------------
    # Individual checks
    # ------------------------------------------------------------------

    def _check_time_budget(self, metrics: dict) -> Optional[GovernorDecision]:
        """Force stop if total runtime exceeds budget."""
        elapsed = metrics.get("elapsed_minutes", 0)
        if elapsed >= self.time_budget_minutes:
            return GovernorDecision(
                action="budget_exhausted",
                reason=f"总运行时间 {elapsed:.1f}min 已超过预算 {self.time_budget_minutes}min",
                metrics=metrics,
            )
        return None

    def _check_budget(
        self, state_snapshot: dict, metrics: dict
    ) -> Optional[GovernorDecision]:
        """Force stop if search budget is exhausted."""
        remaining = state_snapshot.get("remaining_budget", 0)
        if remaining <= 0:
            return GovernorDecision(
                action="budget_exhausted",
                reason="搜索预算已耗尽",
                metrics=metrics,
            )
        return None

    def _check_max_rounds(
        self, state_snapshot: dict, metrics: dict
    ) -> Optional[GovernorDecision]:
        """Force stop if max verification rounds reached."""
        v_round = state_snapshot.get("verification_round", 0)
        if v_round >= self.max_rounds:
            return GovernorDecision(
                action="max_rounds",
                reason=f"已达到最大验证轮次 {self.max_rounds}",
                metrics=metrics,
            )
        return None

    def _check_early_stop(
        self, state_snapshot: dict, metrics: dict
    ) -> Optional[GovernorDecision]:
        """Accept immediately if confidence is high enough."""
        confidence = state_snapshot.get("overall_confidence", 0)
        settings = get_settings()
        # Use a composite threshold: if overall confidence exceeds
        # the weighted average of all gate thresholds, we can stop early.
        gate_avg = (
            settings.verification_novelty_threshold
            + settings.verification_feasibility_threshold
            + settings.verification_evidence_min
        ) / 3.0

        if confidence >= gate_avg:
            return GovernorDecision(
                action="early_stop",
                reason=f"置信度 {confidence:.3f} >= 综合阈值 {gate_avg:.3f}，提前终止",
                metrics=metrics,
            )
        return None

    def _check_plateau(
        self, state_snapshot: dict, metrics: dict
    ) -> Optional[GovernorDecision]:
        """Detect improvement plateau over N consecutive rounds."""
        history = state_snapshot.get("history", [])
        if len(history) < self.plateau_window:
            return None

        recent = history[-self.plateau_window:]
        confidences = [h.get("overall_confidence", 0) for h in recent]
        current = state_snapshot.get("overall_confidence", 0)
        all_vals = confidences + [current]

        # Check if improvement between consecutive rounds is below epsilon
        deltas = [abs(all_vals[i] - all_vals[i - 1]) for i in range(1, len(all_vals))]
        if all(d < self.epsilon for d in deltas):
            return GovernorDecision(
                action="plateau",
                reason=f"连续 {self.plateau_window} 轮改善 < {self.epsilon}，plateau 检测触发",
                metrics=metrics,
            )
        return None

    def _check_pivot(
        self, state_snapshot: dict, metrics: dict
    ) -> Optional[GovernorDecision]:
        """Suggest pivot when too many refinements without progress."""
        refinement_count = state_snapshot.get("refinement_count", 0)
        confidence = state_snapshot.get("overall_confidence", 0)

        # If we've had refinements but confidence is still low, pivot early
        if refinement_count >= 2 and confidence < self.pivot_threshold:
            return GovernorDecision(
                action="pivot",
                reason=(
                    f"连续 {refinement_count} 次 refinement 后置信度仍为 {confidence:.3f} "
                    f"(< {self.pivot_threshold})，建议 pivot"
                ),
                metrics=metrics,
            )
        return None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_metrics(self, state_snapshot: dict) -> dict:
        """Build a metrics dict for the decision."""
        elapsed = (time.time() - self._start_time) / 60.0
        return {
            "elapsed_minutes": round(elapsed, 2),
            "time_budget_remaining": round(self.time_budget_minutes - elapsed, 2),
            "verification_round": state_snapshot.get("verification_round", 0),
            "overall_confidence": state_snapshot.get("overall_confidence", 0),
            "remaining_budget": state_snapshot.get("remaining_budget", 0),
            "refinement_count": state_snapshot.get("refinement_count", 0),
        }
