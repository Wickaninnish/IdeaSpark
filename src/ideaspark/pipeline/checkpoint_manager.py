"""Checkpoint manager for workflow pause/resume."""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from ideaspark.config.settings import get_settings

logger = logging.getLogger(__name__)


class CheckpointManager:
    """Manage workflow checkpoints for pause/resume functionality."""
    
    def __init__(self, checkpoint_dir: Optional[Path] = None):
        """
        Initialize checkpoint manager.
        
        Args:
            checkpoint_dir: Directory to store checkpoints
        """
        if checkpoint_dir is None:
            settings = get_settings()
            checkpoint_dir = settings.data_dir / "checkpoints"
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    def save(self, state: dict, checkpoint_id: str, research_topic: str = "") -> Path:
        """
        Save workflow state to a checkpoint file.

        Args:
            state: The ResearchState dict to save
            checkpoint_id: Unique identifier for this checkpoint
            research_topic: Research topic/title for this checkpoint

        Returns:
            Path to the saved checkpoint file
        """
        # Try to get research topic from state if not provided
        if not research_topic and state:
            # Try different possible keys for research topic
            research_topic = state.get("research_topic", "")
            if not research_topic:
                research_topic = state.get("domain", "")
            if not research_topic:
                # Try to get from config
                config = state.get("config", {})
                research_topic = config.get("domain", "")

        checkpoint_data = {
            "checkpoint_id": checkpoint_id,
            "timestamp": datetime.now().isoformat(),
            "research_topic": research_topic or "未命名研究",
            "state": self._serialize_state(state),
        }

        filepath = self.checkpoint_dir / f"{checkpoint_id}.json"
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(checkpoint_data, f, ensure_ascii=False, indent=2, default=str)

        logger.info(f"Saved checkpoint: {filepath}")
        return filepath
    
    def load(self, checkpoint_id: str) -> dict:
        """
        Load workflow state from a checkpoint.
        
        Args:
            checkpoint_id: ID of the checkpoint to load
            
        Returns:
            The saved state dict
            
        Raises:
            FileNotFoundError: If checkpoint doesn't exist
        """
        filepath = self.checkpoint_dir / f"{checkpoint_id}.json"
        if not filepath.exists():
            raise FileNotFoundError(f"Checkpoint not found: {filepath}")
        
        with open(filepath, "r", encoding="utf-8") as f:
            checkpoint_data = json.load(f)
        
        logger.info(f"Loaded checkpoint: {checkpoint_id}")
        return checkpoint_data.get("state", {})
    
    def list_checkpoints(self) -> list[dict]:
        """
        List all available checkpoints, sorted by modification time (newest first).
        
        Returns:
            List of checkpoint metadata dicts
        """
        checkpoints = []
        for filepath in self.checkpoint_dir.glob("*.json"):
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                checkpoints.append({
                    "checkpoint_id": data.get("checkpoint_id", filepath.stem),
                    "timestamp": data.get("timestamp", "unknown"),
                    "file": str(filepath),
                    "_mtime": filepath.stat().st_mtime,
                })
            except Exception as e:
                logger.warning(f"Failed to read checkpoint {filepath}: {e}")
        checkpoints.sort(key=lambda c: c["_mtime"], reverse=True)
        for c in checkpoints:
            c.pop("_mtime", None)
        return checkpoints
    
    def get_latest(self) -> Optional[dict]:
        """
        Get the most recent checkpoint state.
        
        Returns:
            Latest state dict, or None if no checkpoints exist
        """
        checkpoints = self.list_checkpoints()
        if not checkpoints:
            return None
        return self.load(checkpoints[0]["checkpoint_id"])
    
    def delete(self, checkpoint_id: str) -> bool:
        """
        Delete a checkpoint.
        
        Args:
            checkpoint_id: ID of the checkpoint to delete
            
        Returns:
            True if deleted, False if not found
        """
        filepath = self.checkpoint_dir / f"{checkpoint_id}.json"
        if filepath.exists():
            filepath.unlink()
            logger.info(f"Deleted checkpoint: {checkpoint_id}")
            return True
        return False
    
    def _serialize_state(self, state: dict) -> dict:
        """Convert state to JSON-serializable dict."""
        result = {}
        for key, value in state.items():
            if hasattr(value, "to_dict"):
                result[key] = value.to_dict()
            elif isinstance(value, list):
                result[key] = [
                    item.to_dict() if hasattr(item, "to_dict") else self._safe_serialize(item)
                    for item in value
                ]
            elif isinstance(value, dict):
                result[key] = {
                    k: v.to_dict() if hasattr(v, "to_dict") else self._safe_serialize(v)
                    for k, v in value.items()
                }
            elif value is None or isinstance(value, (str, int, float, bool)):
                result[key] = value
            else:
                result[key] = str(value)
        return result
    
    def _safe_serialize(self, value: Any) -> Any:
        """Safely serialize a value to JSON-compatible type (recursive)."""
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if hasattr(value, "to_dict"):
            return value.to_dict()
        if isinstance(value, dict):
            return {
                k: self._safe_serialize(v) for k, v in value.items()
            }
        if isinstance(value, list):
            return [self._safe_serialize(item) for item in value]
        return str(value)
