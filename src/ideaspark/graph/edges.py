"""LangGraph conditional edges for IdeaSpark workflow."""

import logging
from typing import Literal

from ideaspark.config.settings import get_settings
from ideaspark.graph.state import ResearchState

logger = logging.getLogger(__name__)


# ============================================================
# Verification Runtime Conditional Edges
# ============================================================


def route_screening(state: ResearchState) -> Literal["pass", "reject", "give_up"]:
    """Route after Level 0 screening.

    If L0 screening disabled or idea passes, proceed to claim extraction.
    If rejected, go back to select_painpoint for a new iteration — unless we've
    exhausted max_iterations, in which case "give_up" → finalize best-so-far
    (M5: avoids looping to GraphRecursionError on persistent rejection).
    """
    screening_result = state.get("screening_result")
    if screening_result and isinstance(screening_result, dict):
        if screening_result.get("action") == "reject":
            iteration = state.get("iteration", 0)
            max_iterations = state.get("max_iterations", 10)
            if iteration >= max_iterations:
                return "give_up"
            return "reject"
    return "pass"


def route_fast_verify(state: ResearchState) -> Literal["proceed", "preview_stop", "reject", "give_up"]:
    """Route after Level 1 fast verification.

    If L1 disabled or verification passed:
      - output_mode == "fast_preview" → "preview_stop" (skip L2 loop, go straight
        to finalize_idea; output = idea + funnel threats + L1 check)
      - otherwise → "proceed" to full L2 verification.
    If rejected, go back to select_painpoint — unless max_iterations exhausted,
    in which case "give_up" → finalize best-so-far (M5: avoid recursion crash).
    """
    result = state.get("fast_verify_result")
    if result and isinstance(result, dict):
        if result.get("action") == "reject":
            iteration = state.get("iteration", 0)
            max_iterations = state.get("max_iterations", 10)
            if iteration >= max_iterations:
                return "give_up"
            return "reject"
    if state.get("output_mode") == "fast_preview":
        return "preview_stop"
    return "proceed"


def route_after_finalize(
    state: ResearchState,
) -> list[str] | Literal["stop", "proposal", "plan"]:
    """Route after finalize_idea based on output_mode (run depth).

    - "fast_preview" / "validated_idea" → "stop" (END): idea is the deliverable.
    - "proposal" → "proposal": generate the research proposal only.
    - "full" → ["plan", "proposal"]: fan out to experiment planning ∥ proposal.

    Returning a list triggers parallel fan-out to multiple downstream nodes.
    """
    mode = state.get("output_mode", "validated_idea")
    if mode == "proposal":
        return "proposal"
    if mode == "full":
        return ["plan", "proposal"]
    # fast_preview, validated_idea, or anything unexpected → stop
    return "stop"


def route_final_audit(state: ResearchState) -> Literal["pass", "reject", "give_up"]:
    """Route after Level 3 final audit.

    If audit passes (pass or conditional_pass), proceed to finalize_idea.
    If audit rejects, go back to select_painpoint — unless max_iterations
    exhausted, in which case "give_up" → finalize best-so-far (M5).
    """
    result = state.get("audit_result")
    if result and isinstance(result, dict):
        if result.get("verdict") == "reject":
            iteration = state.get("iteration", 0)
            max_iterations = state.get("max_iterations", 10)
            if iteration >= max_iterations:
                return "give_up"
            return "reject"
    return "pass"


def route_verification_decision(
    state: ResearchState,
) -> Literal["accept", "refine", "search", "reject"]:
    """Route based on verification decision action.
    
    Maps VerificationPlanner decision to workflow edges:
    - "accept" → proceed to finalize_idea
    - "refine" → targeted_refine → re-extract claims
    - "search" → verify_claims again (with remaining budget)
    - "reject" → restart from select_painpoint
    
    Includes hard-limit safety nets:
    - iteration >= max_iterations → force accept (business iteration limit)
    - verification_round >= max_rounds → force accept
    - remaining_budget <= 0 and action not accept/reject → conditional_accept
    
    Args:
        state: Current research state
        
    Returns:
        One of: "accept", "refine", "search", "reject"
    """
    # Hard-limit safety nets to prevent infinite loops
    settings = get_settings()
    v_round = state.get("verification_round", 0)
    max_rounds = settings.verification_max_rounds
    remaining_budget = state.get("verification_search_budget", 0)
    iteration = state.get("iteration", 0)
    max_iterations = state.get("max_iterations", 10)

    # Business iteration limit: if we've tried too many painpoints, stop
    if iteration >= max_iterations:
        logger.info(
            f"[route_verification_decision] Iteration {iteration} >= max {max_iterations}, forcing accept"
        )
        return "accept"

    if v_round >= max_rounds:
        # Max rounds reached — check score_threshold before forcing accept
        # score_threshold (1-5) maps to confidence threshold (0.2-1.0)
        score_threshold = state.get("score_threshold", 4.0)
        confidence_threshold = min(1.0, score_threshold / 5.0)
        verification_result = state.get("verification_result")
        if verification_result and isinstance(verification_result, dict):
            overall_conf = verification_result.get("overall_confidence", 0)
            if overall_conf < confidence_threshold:
                logger.info(
                    f"[route_verification_decision] Max rounds reached but confidence "
                    f"{overall_conf:.2f} < threshold {confidence_threshold:.2f}, rejecting"
                )
                return "reject"
        return "accept"

    action = state.get("verification_decision_action", "")

    if action == "verification_failed":
        # H2: verification crashed / produced no result. Fail CLOSED — reject this
        # painpoint and try another rather than force-accepting an unvalidated idea.
        logger.error(
            "[route_verification_decision] verification_failed — verification did not "
            "produce a usable result; rejecting (fail-closed) to try a different painpoint"
        )
        return "reject"

    if action == "accept":
        return "accept"
    elif action == "conditional_accept":
        # CONDITIONAL_ACCEPT: accept but mark as having insufficient evidence
        # Still proceeds to final_audit which will add risk warnings
        return "accept"
    elif action == "targeted_refinement":
        # P0-4: 首轮低置信度直接 pivot，跳过无意义的 refinement
        if v_round == 0:
            vr = state.get("verification_result")
            if vr and isinstance(vr, dict):
                overall_conf = vr.get("overall_confidence", 1.0)
                if overall_conf < settings.governor_pivot_threshold:
                    logger.info(
                        f"[route_verification_decision] 首轮置信度 {overall_conf:.2f} < "
                        f"pivot 阈值 {settings.governor_pivot_threshold:.2f}，直接 pivot"
                    )
                    return "reject"
        # Safety net: no budget remaining, force accept
        if remaining_budget <= 0:
            return "accept"
        return "refine"
    elif action == "continue_search":
        # Safety net: no budget remaining, force accept
        if remaining_budget <= 0:
            return "accept"
        return "search"
    elif action == "reject":
        return "reject"
    else:
        # H2: Unknown/missing action — fail CLOSED. A verification state we don't
        # recognize must NOT be treated as a validated idea; reject and try another
        # painpoint rather than presenting a broken idea as accepted.
        logger.error(
            f"[route_verification_decision] Unrecognized action {action!r}; "
            "rejecting (fail-closed)"
        )
        return "reject"
