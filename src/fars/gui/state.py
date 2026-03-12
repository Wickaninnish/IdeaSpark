"""GUI state management and async workflow runner for FARS."""

import asyncio
import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from queue import Queue
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


class WorkflowPhase(str, Enum):
    """Workflow execution phases."""
    IDLE = "idle"
    INITIALIZING = "initializing"
    PHASE1_IDEATION = "phase1_ideation"
    PHASE2_PLANNING = "phase2_planning"
    PHASE3_USER_EXPERIMENT = "phase3_user_experiment"
    PHASE4_WRITING = "phase4_writing"
    COMPLETED = "completed"
    ERROR = "error"
    CANCELLED = "cancelled"


class WorkflowStatus(str, Enum):
    """Workflow execution status."""
    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    ERROR = "error"
    CANCELLED = "cancelled"


@dataclass
class ProgressInfo:
    """Progress information for UI display."""
    phase: WorkflowPhase = WorkflowPhase.IDLE
    status: WorkflowStatus = WorkflowStatus.IDLE
    current_step: str = ""
    iteration: int = 0
    max_iterations: int = 10
    progress_percent: float = 0.0
    logs: list[str] = field(default_factory=list)
    current_idea: Optional[dict] = None
    current_review: Optional[dict] = None
    error_message: str = ""
    output_dir: Optional[Path] = None
    # Iteration history for timeline display
    iteration_history: list[dict] = field(default_factory=list)
    
    def add_log(self, message: str):
        """Add a log message with timestamp."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.logs.append(f"[{timestamp}] {message}")
        # Keep only last 200 logs
        if len(self.logs) > 200:
            self.logs = self.logs[-200:]
    
    def add_iteration(self, index: int, idea_title: str = "", score: float = 0.0, 
                     decision: str = "pending", status: str = "running"):
        """Add or update an iteration record."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        
        # Find existing iteration or create new one
        for item in self.iteration_history:
            if item["index"] == index:
                # Update existing
                item.update({
                    "idea_title": idea_title or item.get("idea_title", ""),
                    "score": score or item.get("score", 0.0),
                    "decision": decision,
                    "status": status,
                    "timestamp": timestamp,
                })
                return
        
        # Add new iteration
        self.iteration_history.append({
            "index": index,
            "idea_title": idea_title,
            "score": score,
            "decision": decision,
            "timestamp": timestamp,
            "status": status,
        })
    
    def complete_current_iteration(self, score: float, decision: str):
        """Mark current iteration as completed with score and decision."""
        if self.iteration > 0:
            self.add_iteration(
                index=self.iteration,
                score=score,
                decision=decision,
                status="completed"
            )


class AppState:
    """Global application state for FARS GUI."""
    
    def __init__(self):
        self.progress = ProgressInfo()
        self.research_config: dict = {}
        self.settings_dirty: bool = False
        self._callbacks: list[Callable] = []
    
    def add_callback(self, callback: Callable):
        """Add a callback for state changes."""
        self._callbacks.append(callback)
    
    def notify_change(self):
        """Notify all callbacks of state change."""
        for callback in self._callbacks:
            try:
                callback()
            except Exception as e:
                logger.error(f"Callback error: {e}")


class GUIWorkflowRunner:
    """
    Async workflow runner that integrates with FARS backend.
    Runs the workflow in a background thread and provides progress updates.
    """
    
    def __init__(self):
        self.progress = ProgressInfo()
        self._thread: Optional[threading.Thread] = None
        self._cancel_event = threading.Event()
        self._pause_event = threading.Event()
        self._pause_event.set()  # Initially not paused
        self._message_queue: Queue = Queue()
        self._callbacks: list[Callable[[ProgressInfo], None]] = []
    
    def add_progress_callback(self, callback: Callable[[ProgressInfo], None]):
        """Add callback to be called on progress updates."""
        self._callbacks.append(callback)
    
    def _notify_progress(self):
        """Notify all callbacks of progress update."""
        for callback in self._callbacks:
            try:
                callback(self.progress)
            except Exception as e:
                logger.error(f"Progress callback error: {e}")
    
    def _log(self, message: str):
        """Add log message and notify."""
        self.progress.add_log(message)
        self._notify_progress()
    
    def is_running(self) -> bool:
        """Check if workflow is currently running."""
        return self._thread is not None and self._thread.is_alive()
    
    def start(
        self,
        research_domain: str,
        max_iterations: int = 10,
        score_threshold: float = 4.0,
    ) -> bool:
        """
        Start the research workflow in a background thread.
        
        Returns:
            True if started successfully, False if already running
        """
        if self.is_running():
            return False
        
        self._cancel_event.clear()
        self._pause_event.set()
        
        self.progress = ProgressInfo(
            status=WorkflowStatus.RUNNING,
            phase=WorkflowPhase.INITIALIZING,
            max_iterations=max_iterations,
        )
        
        self._thread = threading.Thread(
            target=self._run_workflow,
            args=(research_domain, max_iterations, score_threshold),
            daemon=True,
        )
        self._thread.start()
        
        return True
    
    def start_init(self, limit: int = 50) -> bool:
        """
        Start knowledge base initialization in background.
        
        Returns:
            True if started successfully
        """
        if self.is_running():
            return False
        
        self._cancel_event.clear()
        
        self.progress = ProgressInfo(
            status=WorkflowStatus.RUNNING,
            phase=WorkflowPhase.INITIALIZING,
            current_step="初始化知识库",
        )
        
        self._thread = threading.Thread(
            target=self._run_init,
            args=(limit,),
            daemon=True,
        )
        self._thread.start()
        
        return True
    
    def pause(self):
        """Pause the workflow execution."""
        if self.is_running():
            self._pause_event.clear()
            self.progress.status = WorkflowStatus.PAUSED
            self._log("工作流已暂停")
            self._notify_progress()
    
    def resume(self):
        """Resume paused workflow."""
        if self.progress.status == WorkflowStatus.PAUSED:
            self._pause_event.set()
            self.progress.status = WorkflowStatus.RUNNING
            self._log("工作流已恢复")
            self._notify_progress()
    
    def cancel(self):
        """Cancel the workflow execution."""
        if self.is_running():
            self._cancel_event.set()
            self._pause_event.set()  # Unblock if paused
            self.progress.status = WorkflowStatus.CANCELLED
            self.progress.phase = WorkflowPhase.CANCELLED
            self._log("工作流已取消")
            self._notify_progress()
    
    def _run_init(self, limit: int):
        """Background thread function for knowledge base initialization."""
        try:
            self._log(f"开始初始化知识库(最多获取 {limit} 篇论文)")
            
            from fars.pipeline.orchestrator import ResearchOrchestrator
            
            orchestrator = ResearchOrchestrator()
            indexed = orchestrator.initialize_knowledge_base(limit=limit)
            
            self.progress.status = WorkflowStatus.COMPLETED
            self.progress.phase = WorkflowPhase.COMPLETED
            self._log(f"知识库初始化完成，已索引 {indexed} 篇论文")
            
        except Exception as e:
            self.progress.status = WorkflowStatus.ERROR
            self.progress.phase = WorkflowPhase.ERROR
            self.progress.error_message = str(e)
            self._log(f"错误: {e}")
            logger.exception("Init workflow error")
        
        self._notify_progress()
    
    def _run_workflow(
        self,
        research_domain: str,
        max_iterations: int,
        score_threshold: float,
    ):
        """Background thread function for main workflow execution."""
        try:
            self._log(f"开始研究工作流")
            self._log(f"研究方向: {research_domain}")
            self._log(f"最大迭代: {max_iterations}, 评分阈值: {score_threshold}")
            
            # Phase 1: Ideation
            self.progress.phase = WorkflowPhase.PHASE1_IDEATION
            self.progress.current_step = "阶段一：创意构思"
            self._notify_progress()
            
            from fars.pipeline.orchestrator import ResearchOrchestrator
            
            orchestrator = ResearchOrchestrator()
            
            # Run with progress tracking
            result = orchestrator.run(
                domain=research_domain,
                max_iterations=max_iterations,
                score_threshold=score_threshold,
            )
            
            if self._cancel_event.is_set():
                return
            
            # Extract output info
            if result:
                self.progress.output_dir = Path(result.get("output_dir", ""))
                self._log(f"输出目录: {self.progress.output_dir}")
            
            # Workflow completed
            self.progress.status = WorkflowStatus.COMPLETED
            self.progress.phase = WorkflowPhase.COMPLETED
            self.progress.progress_percent = 100.0
            self._log("研究工作流完成！")
            
        except Exception as e:
            self.progress.status = WorkflowStatus.ERROR
            self.progress.phase = WorkflowPhase.ERROR
            self.progress.error_message = str(e)
            self._log(f"错误: {e}")
            logger.exception("Workflow error")
        
        self._notify_progress()
    
    def _check_pause(self):
        """Wait if paused, return True if should cancel."""
        while not self._pause_event.is_set():
            if self._cancel_event.is_set():
                return True
            self._pause_event.wait(timeout=0.1)
        return self._cancel_event.is_set()


# Global workflow runner instance
_workflow_runner: Optional[GUIWorkflowRunner] = None


def get_workflow_runner() -> GUIWorkflowRunner:
    """Get the global workflow runner instance."""
    global _workflow_runner
    if _workflow_runner is None:
        _workflow_runner = GUIWorkflowRunner()
    return _workflow_runner
