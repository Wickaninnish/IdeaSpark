"""User feedback store for IdeaSpark.

Persists user ratings of generated ideas to a JSONL file and couples that
feedback back into research memory:

- A positive rating ingests the idea into research memory (so memory reflects
  vetted ideas rather than every generated candidate — see the removed
  auto-ingest in graph.nodes.generate_idea).
- A negative rating records a failure case so future ideation avoids the
  rejected direction.

This is the feedback loop that lets the product measure and improve idea
quality instead of growing an echo chamber of its own unvetted output.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from ideaspark.config.settings import get_settings

logger = logging.getLogger(__name__)


class FeedbackStore:
    """Append-only store for user feedback on generated ideas."""

    def __init__(self):
        self.settings = get_settings()
        self.path: Path = self.settings.data_dir / "feedback.jsonl"

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, record: dict) -> dict:
        """Persist a feedback record and couple it into research memory.

        Args:
            record: dict with keys:
                idea_id, idea_title, experiment_dir, accepted (bool),
                stars (int 1-5 or None), note (str), domain, painpoint,
                idea (optional full idea dict, used for memory ingest)

        Returns:
            The stored record (with timestamp filled in).
        """
        record = dict(record)
        record.setdefault("timestamp", datetime.now().isoformat())

        # Append to JSONL
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except Exception as e:
            logger.warning(f"Failed to persist feedback record: {e}")

        # Couple into research memory (best-effort, never blocks the caller)
        try:
            self._apply_to_memory(record)
        except Exception as e:
            logger.debug(f"Feedback memory coupling failed: {e}")

        return record

    def _apply_to_memory(self, record: dict) -> None:
        """Ingest a vetted idea or record a failure case based on feedback."""
        if not self.settings.memory_auto_ingest:
            return

        idea = record.get("idea") or {}
        idea_id = record.get("idea_id", "") or idea.get("id", "")
        idea_title = record.get("idea_title", "") or idea.get("title", "")
        accepted = bool(record.get("accepted", False))
        stars = record.get("stars")
        note = record.get("note", "")

        # Lazily construct VectorStore to avoid importing the heavy graph.nodes
        from ideaspark.knowledge.vectorstore import VectorStore
        vs = VectorStore()

        if accepted:
            # Map stars (1-5) to a confidence in [0, 1]; default 0.8 if unrated.
            confidence = (stars / 5.0) if isinstance(stars, (int, float)) and stars else 0.8
            if idea:
                vs.add_idea_dict(idea, confidence=confidence, source="user_feedback")
                logger.info(f"Feedback: ingested vetted idea '{idea_title}' (confidence={confidence:.2f})")
        else:
            reason = note.strip() or "用户标记为不满意"
            vs.add_failure_case(idea_id or "unknown", idea_title or "unknown", reason)
            logger.info(f"Feedback: recorded failure case for '{idea_title}'")

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def _read_all(self) -> list[dict]:
        """Read all feedback records (tolerates a missing/partial file)."""
        records: list[dict] = []
        if not self.path.exists():
            return records
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        except Exception as e:
            logger.debug(f"Failed to read feedback store: {e}")
        return records

    def get_for(self, experiment_dir: str = "", idea_id: str = "") -> Optional[dict]:
        """Return the most recent feedback for a given experiment/idea, if any."""
        match = None
        for rec in self._read_all():
            if experiment_dir and rec.get("experiment_dir") != experiment_dir:
                continue
            if idea_id and rec.get("idea_id") != idea_id:
                continue
            match = rec  # keep last (most recent) match
        return match

    def stats(self) -> dict:
        """Aggregate feedback statistics for display."""
        records = self._read_all()
        total = len(records)
        accepted = sum(1 for r in records if r.get("accepted"))
        rated = [r.get("stars") for r in records if isinstance(r.get("stars"), (int, float)) and r.get("stars")]
        avg_stars = round(sum(rated) / len(rated), 2) if rated else None
        return {
            "total": total,
            "accepted": accepted,
            "rejected": total - accepted,
            "avg_stars": avg_stars,
            "acceptance_rate": round(accepted / total, 3) if total else None,
        }

    def recent(self, limit: int = 20) -> list[dict]:
        """Return the most recent feedback records, newest first."""
        records = self._read_all()
        return list(reversed(records[-limit:]))
