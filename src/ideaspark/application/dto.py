"""Data Transfer Objects for the ApplicationService layer.

These DTOs decouple CLI/GUI from internal ResearchState,
providing stable, serializable result structures.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class RunResult:
    """Result of a workflow run — returned by ApplicationService.run_workflow()."""

    output_dir: str
    files: dict[str, str] = field(default_factory=dict)
    # Key summary fields
    idea_title: str = ""
    idea_id: str = ""
    score: Optional[float] = None
    decision: str = ""
    iterations: int = 0

    def to_dict(self) -> dict:
        return {
            "output_dir": self.output_dir,
            "files": self.files,
            "idea_title": self.idea_title,
            "idea_id": self.idea_id,
            "score": self.score,
            "decision": self.decision,
            "iterations": self.iterations,
        }


@dataclass
class WorkflowSummary:
    """Human-readable summary built from final state."""

    idea_title: str = ""
    score: Optional[float] = None
    decision: str = ""
    iterations: int = 0
    output_dir: str = ""
    verification_confidence: Optional[float] = None
    verification_rounds: int = 0

    def to_text(self) -> str:
        parts = [f"Final Idea: {self.idea_title}"]
        if self.verification_confidence is not None:
            parts.append(f"Verification Confidence: {self.verification_confidence:.2f}")
        elif self.score is not None:
            parts.append(f"Review Score: {self.score:.2f}/5")
        if self.decision:
            parts.append(f"Decision: {self.decision}")
        parts.append(f"Iterations: {self.iterations}")
        if self.output_dir:
            parts.append(f"Output: {self.output_dir}")
        return "\n".join(parts)
