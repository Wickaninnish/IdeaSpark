"""State serialization codec for IdeaSpark.

Converges all to_dict/from_dict and object reconstruction logic
into a single module, eliminating scattered serialization code
across nodes, orchestrator, and GUI.

Key responsibilities:
- serialize_state: ResearchState -> JSON-safe dict
- deserialize_state: dict -> ResearchState with restored objects
- restore_idea_proposal: dict -> IdeaProposal (replaces _ensure_idea_proposal)
- serialize_model: single model value -> JSON-safe value
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Model restoration helpers
# ------------------------------------------------------------------

def restore_idea_proposal(data: Any) -> Any:
    """Reconstruct IdeaProposal from dict if needed.

    Replaces the _ensure_idea_proposal() helper that was scattered
    across nodes.py. Handles checkpoint reload and stream accumulation
    scenarios where IdeaProposal may have been serialized to dict.
    """
    if data is None or not isinstance(data, dict):
        return data
    # Only reconstruct if it looks like a serialized IdeaProposal
    if "title" not in data:
        return data

    from ideaspark.models import IdeaProposal, PainPointCategory

    try:
        category_val = data.get("painpoint_category", "model")
        try:
            category = PainPointCategory(category_val)
        except ValueError:
            category = PainPointCategory.MODEL

        return IdeaProposal(
            id=data.get("id", "unknown"),
            title=data.get("title", ""),
            painpoint=data.get("painpoint", ""),
            painpoint_category=category,
            transferred_method=data.get("transferred_method", ""),
            source_domain=data.get("source_domain", ""),
            hypothesis=data.get("hypothesis", ""),
            expected_gain=data.get("expected_gain", ""),
            key_components=data.get("key_components", []),
            technical_approach=data.get("technical_approach", ""),
        )
    except Exception as e:
        logger.warning(f"Failed to restore IdeaProposal from dict: {e}", exc_info=False)
        return data


def restore_review_result(data: Any) -> Any:
    """Reconstruct ReviewResult from dict if needed."""
    if data is None or not isinstance(data, dict):
        return data
    if "idea_id" not in data:
        return data

    from ideaspark.models import ReviewResult, ReviewDecision

    try:
        decision_val = data.get("decision", "Revise")
        try:
            decision = ReviewDecision(decision_val)
        except ValueError:
            decision = ReviewDecision.REVISE

        return ReviewResult(
            idea_id=data.get("idea_id", ""),
            novelty_score=data.get("novelty_score", 3),
            feasibility_score=data.get("feasibility_score", 3),
            impact_score=data.get("impact_score", 3),
            experiment_score=data.get("experiment_score", 3),
            comments=data.get("comments", ""),
            strengths=data.get("strengths", []),
            weaknesses=data.get("weaknesses", []),
            suggestions=data.get("suggestions", []),
        )
    except Exception as e:
        logger.warning(f"Failed to restore ReviewResult from dict: {e}", exc_info=False)
        return data


def restore_code_feasibility(data: Any) -> Any:
    """Reconstruct CodeFeasibility from dict if needed."""
    if data is None or not isinstance(data, dict):
        return data
    if "idea_id" not in data or "is_feasible" not in data:
        return data

    from ideaspark.models import CodeFeasibility

    try:
        return CodeFeasibility(
            idea_id=data.get("idea_id", ""),
            is_feasible=data.get("is_feasible", False),
            available_modules=data.get("available_modules", []),
            implementation_sketch=data.get("implementation_sketch", ""),
            dependencies=data.get("dependencies", []),
            estimated_complexity=data.get("estimated_complexity", "Medium"),
            notes=data.get("notes", ""),
            resource_requirements=data.get("resource_requirements", {}),
            data_availability=data.get("data_availability", {}),
        )
    except Exception as e:
        logger.warning(f"Failed to restore CodeFeasibility from dict: {e}", exc_info=False)
        return data


def restore_painpoint(data: Any) -> Any:
    """Reconstruct PainPoint from dict if needed."""
    if data is None or not isinstance(data, dict):
        return data
    if "id" not in data or "category" not in data:
        return data

    from ideaspark.models import PainPoint, PainPointCategory

    try:
        cat_val = data.get("category", "model")
        try:
            category = PainPointCategory(cat_val)
        except ValueError:
            category = PainPointCategory.MODEL

        return PainPoint(
            id=data.get("id", ""),
            category=category,
            description=data.get("description", ""),
            severity=data.get("severity", 3),
            frequency=data.get("frequency", 0),
            keywords=data.get("keywords", []),
            source_papers=data.get("source_papers", []),
        )
    except Exception as e:
        logger.warning(f"Failed to restore PainPoint from dict: {e}", exc_info=False)
        return data


# ------------------------------------------------------------------
# State-level serialization
# ------------------------------------------------------------------

def serialize_model(value: Any) -> Any:
    """Serialize a single model value to JSON-safe format."""
    if value is None:
        return None
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, list):
        return [
            item.to_dict() if hasattr(item, "to_dict")
            else item if isinstance(item, (dict, str, int, float, bool, type(None)))
            else str(item)
            for item in value
        ]
    if isinstance(value, (str, int, float, bool, dict)):
        return value
    return str(value)


def serialize_state(state: dict) -> dict:
    """Convert ResearchState to a JSON-serializable dict.

    All model objects are converted via their to_dict() method.
    Lists are recursively processed. Non-serializable values are
    converted to strings.
    """
    result = {}
    for key, value in state.items():
        result[key] = serialize_model(value)
    return result


def deserialize_state(data: dict) -> dict:
    """Restore typed objects in a serialized state dict.

    Converts dict representations back to their original model types
    for known state fields.
    """
    restored = dict(data)

    # Restore known model fields
    if "current_idea" in restored:
        restored["current_idea"] = restore_idea_proposal(restored["current_idea"])
    if "final_idea" in restored:
        restored["final_idea"] = restore_idea_proposal(restored["final_idea"])
    if "painpoint" in restored:
        restored["painpoint"] = restore_painpoint(restored["painpoint"])

    # Restore idea_proposals list
    if "idea_proposals" in restored and isinstance(restored["idea_proposals"], list):
        restored["idea_proposals"] = [
            restore_idea_proposal(item) for item in restored["idea_proposals"]
        ]

    return restored
