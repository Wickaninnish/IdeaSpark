"""Unified application service exports for IdeaSpark.

Keep package imports lightweight so submodules like ``state_codec`` do not
eagerly pull in the whole workflow stack and trigger circular imports.
"""

from ideaspark.application.dto import RunResult, WorkflowSummary
from ideaspark.application.state_codec import deserialize_state, restore_idea_proposal, serialize_state

__all__ = [
    "ApplicationService",
    "RunResult",
    "WorkflowSummary",
    "serialize_state",
    "deserialize_state",
    "restore_idea_proposal",
]


def __getattr__(name: str):
    """Lazily import heavy application services on first access."""
    if name == "ApplicationService":
        from ideaspark.application.service import ApplicationService

        return ApplicationService
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
