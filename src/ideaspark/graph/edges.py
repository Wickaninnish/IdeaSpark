"""LangGraph conditional edges for IdeaSpark workflow."""

from typing import Literal

from ideaspark.graph.state import ResearchState


def should_continue_iteration(state: ResearchState) -> Literal["continue", "finish"]:
    """
    Determine whether to continue iteration or finish.
    """
    if state.get("should_continue", True):
        return "continue"
    else:
        return "finish"


def should_refine_or_proceed(state: ResearchState) -> Literal["refine", "feasibility"]:
    """
    After review, decide whether to refine the idea or proceed to feasibility check.
    
    Refine if:
    - Review decision is 'Revise'
    - Refine count < 2 (max 2 refinement rounds)
    
    Otherwise proceed to code feasibility check.
    """
    review = state.get("review_result")
    refine_count = state.get("refine_count", 0)
    
    if review and review.decision.value == "Revise" and refine_count < 2:
        return "refine"
    return "feasibility"


def check_has_painpoint(state: ResearchState) -> Literal["has_painpoint", "no_painpoint"]:
    """
    Check if a painpoint is selected.
    
    Args:
        state: Current research state
        
    Returns:
        "has_painpoint" if selected, "no_painpoint" otherwise
    """
    if state.get("painpoint"):
        return "has_painpoint"
    return "no_painpoint"


def check_has_idea(state: ResearchState) -> Literal["has_idea", "no_idea"]:
    """
    Check if an idea was generated.
    
    Args:
        state: Current research state
        
    Returns:
        "has_idea" if generated, "no_idea" otherwise
    """
    if state.get("current_idea"):
        return "has_idea"
    return "no_idea"


def check_error(state: ResearchState) -> Literal["error", "ok"]:
    """
    Check if there's an error in the state.
    
    Args:
        state: Current research state
        
    Returns:
        "error" if error occurred, "ok" otherwise
    """
    if state.get("error_message"):
        return "error"
    return "ok"


def route_experiment_type(state: ResearchState) -> Literal["code", "theory"]:
    """
    Route based on experiment type.
    
    Args:
        state: Current research state
        
    Returns:
        "code" for code-required experiments, "theory" for theoretical
    """
    if state.get("experiment_type") == "code_required":
        return "code"
    return "theory"


def route_user_completed(state: ResearchState) -> Literal["done", "wait"]:
    """
    Check if user has completed experiments.
    
    Args:
        state: Current research state
        
    Returns:
        "done" if completed, "wait" if still pending
    """
    if state.get("user_experiment_completed"):
        return "done"
    return "wait"
