"""GUI state management and async workflow runner for IdeaSpark."""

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
                     decision: str = "pending", status: str = "running", **kwargs):
        """Add or update an iteration record with extended details."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        
        # Build record with all fields
        record = {
            "index": index,
            "idea_title": idea_title,
            "score": score,
            "decision": decision,
            "timestamp": timestamp,
            "status": status,
            # Extended fields from kwargs
            "idea_hypothesis": kwargs.get("idea_hypothesis", ""),
            "idea_key_components": kwargs.get("idea_key_components", []),
            "painpoint": kwargs.get("painpoint", ""),
            "novelty_score": kwargs.get("novelty_score", 0.0),
            "review_comments": kwargs.get("review_comments", ""),
            "review_strengths": kwargs.get("review_strengths", []),
            "review_weaknesses": kwargs.get("review_weaknesses", []),
            "review_suggestions": kwargs.get("review_suggestions", []),
            "feasibility_score": kwargs.get("feasibility_score", 0.0),
            "feasibility_analysis": kwargs.get("feasibility_analysis", ""),
            "decision_reasons": kwargs.get("decision_reasons", []),
        }
        
        # Find existing iteration or create new one
        for i, item in enumerate(self.iteration_history):
            if item["index"] == index:
                # Merge: keep existing non-empty values, update with new non-empty values
                for key, value in record.items():
                    if value or key in ("index", "timestamp", "status", "decision"):
                        item[key] = value
                    elif key not in item:
                        item[key] = value
                return
        
        # Add new iteration
        self.iteration_history.append(record)
    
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
    """Global application state for IdeaSpark GUI."""
    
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
    Async workflow runner that integrates with IdeaSpark backend.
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
        
        # API Key 预检
        from ideaspark.config.settings import get_settings
        settings = get_settings()
        if not settings.deepseek_api_key:
            self.progress = ProgressInfo(
                status=WorkflowStatus.ERROR,
                phase=WorkflowPhase.ERROR,
                error_message="未配置 DeepSeek API Key，请前往设置页面配置",
            )
            self.progress.add_log("错误：未配置 DeepSeek API Key")
            logger.error("Workflow start aborted: DeepSeek API Key not configured")
            self._notify_progress()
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
    
    def start_update_knowledge(self, limit: int = 10) -> bool:
        """
        Start survey-driven knowledge base update in background.
        
        Returns:
            True if started successfully
        """
        if self.is_running():
            return False
        
        self._cancel_event.clear()
        
        self.progress = ProgressInfo(
            status=WorkflowStatus.RUNNING,
            phase=WorkflowPhase.INITIALIZING,
            current_step="综述驱动知识库更新",
        )
        
        self._thread = threading.Thread(
            target=self._run_update_knowledge,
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
            from ideaspark.config.settings import get_settings
            from ideaspark.config.disciplines import get_discipline
    
            settings = get_settings()
            discipline_id = settings.discipline
            discipline = get_discipline(discipline_id)
    
            self._log(f"开始初始化知识库(学科: {discipline.name}, 最多获取 {limit} 篇论文)")
    
            from ideaspark.pipeline.orchestrator import ResearchOrchestrator
    
            orchestrator = ResearchOrchestrator()
            indexed = orchestrator.initialize_knowledge_base(limit=limit, discipline_id=discipline_id)
    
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
    
    def _run_update_knowledge(self, limit: int):
        """Background thread function for survey-driven knowledge base update."""
        try:
            self._log(f"开始综述驱动知识库更新(最多处理 {limit} 篇综述)")
            
            from ideaspark.pipeline.orchestrator import ResearchOrchestrator
            
            orchestrator = ResearchOrchestrator()
            report = orchestrator.update_knowledge_from_surveys(limit=limit)
            
            # Log the results
            if report.get("status") in ("no_surveys_found", "all_processed"):
                self._log(f"更新跳过: {report.get('status', 'unknown')}")
            else:
                pp = report.get("pain_points", {})
                bl = report.get("baselines", {})
                ds = report.get("datasets", {})
                tp = report.get("tech_patterns", {})
                self._log(
                    f"更新完成 - 痛点:+{pp.get('added',0)}/~{pp.get('updated',0)}, "
                    f"基线:+{bl.get('added',0)}/~{bl.get('updated',0)}, "
                    f"数据集:+{ds.get('added',0)}, "
                    f"迁移模式:+{tp.get('added',0)}"
                )
            
            self.progress.status = WorkflowStatus.COMPLETED
            self.progress.phase = WorkflowPhase.COMPLETED
        
        except Exception as e:
            self.progress.status = WorkflowStatus.ERROR
            self.progress.phase = WorkflowPhase.ERROR
            self.progress.error_message = str(e)
            self._log(f"错误: {e}")
            logger.exception("Update knowledge workflow error")
        
        self._notify_progress()
    
    def _run_workflow(
        self,
        research_domain: str,
        max_iterations: int,
        score_threshold: float,
    ):
        """Background thread function for main workflow execution."""
        try:
            self._log("开始研究工作流")
            self._log(f"研究方向: {research_domain}")
            self._log(f"最大迭代: {max_iterations}, 评分阈值: {score_threshold}")
            
            self.progress.phase = WorkflowPhase.PHASE1_IDEATION
            self.progress.current_step = "阶段一：创意构思"
            self.progress.max_iterations = max_iterations
            self._notify_progress()
            
            from ideaspark.config.settings import get_settings
            from ideaspark.graph.workflow import ResearchWorkflow
            from ideaspark.pipeline.orchestrator import ResearchOrchestrator
            
            settings = get_settings()
            settings.ensure_directories()
            
            # Initialize agentic search tools
            if settings.agent_search_enabled:
                try:
                    from ideaspark.tools.search_toolkit import initialize_search_tools
                    initialize_search_tools()
                except Exception as e:
                    logger.warning(f"Failed to initialize search tools: {e}")
            
            workflow = ResearchWorkflow()
            
            # Initialize accumulated state for tracking
            self._accumulated_state = {}
            
            final_state = None
            
            # Use stream mode to get each node's state updates
            for event in workflow.stream(
                research_domain=research_domain,
                max_iterations=max_iterations,
                score_threshold=score_threshold,
            ):
                if self._cancel_event.is_set():
                    return
                
                # Check pause
                if self._check_pause():
                    return
                
                # Parse event and update progress
                self._process_workflow_event(event)
                final_state = event  # Save the last event
            
            if self._cancel_event.is_set():
                return
            
            # Save outputs
            if final_state:
                orchestrator = ResearchOrchestrator()
                # Get actual state from final event - stream returns event format {node_name: state_update}
                # Need to accumulate all updates into a final state
                result = orchestrator._save_outputs(self._accumulated_state, orchestrator._create_output_dir(self._accumulated_state))
                self.progress.output_dir = Path(result.get("output_dir", ""))
                self._log(f"输出目录: {self.progress.output_dir}")
            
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

    def _process_workflow_event(self, event: dict):
        """Parse workflow event and update progress info.
        
        LangGraph stream event format: {node_name: state_update_dict}
        """
        for node_name, state_update in event.items():
            if not isinstance(state_update, dict):
                continue
            
            # Accumulate state updates
            self._accumulated_state.update(state_update)
            
            self._log(f"节点完成: {node_name}")
            self.progress.current_step = self._get_step_display_name(node_name)
            
            # Update iteration info
            if "iteration" in state_update:
                self.progress.iteration = state_update["iteration"]
            
            # Update current idea
            if "current_idea" in state_update and state_update["current_idea"]:
                idea = state_update["current_idea"]
                if hasattr(idea, "title"):
                    self.progress.current_idea = {"title": idea.title, "id": idea.id}
                elif isinstance(idea, dict):
                    self.progress.current_idea = idea
            
            # Update review result
            if "review_result" in state_update and state_update["review_result"]:
                review = state_update["review_result"]
                if hasattr(review, "overall_score"):
                    self.progress.current_review = {
                        "score": review.overall_score,
                        "decision": review.decision.value,
                    }
                elif isinstance(review, dict):
                    self.progress.current_review = review
            
            # === Enhanced iteration data capture ===

            # Capture idea generation data
            if node_name == "generate_idea":
                idea = state_update.get("current_idea")
                if idea:
                    hypothesis = ""
                    key_components = []
                    if hasattr(idea, "hypothesis"):
                        hypothesis = idea.hypothesis
                    elif isinstance(idea, dict):
                        hypothesis = idea.get("hypothesis", "")
                    if hasattr(idea, "key_components"):
                        key_components = idea.key_components or []
                    elif isinstance(idea, dict):
                        key_components = idea.get("key_components", [])
                    
                    self.progress.add_iteration(
                        index=self.progress.iteration,
                        idea_title=self.progress.current_idea.get("title", "") if self.progress.current_idea else "",
                        idea_hypothesis=hypothesis,
                        idea_key_components=key_components,
                        status="running",
                    )

            # Capture painpoint data  
            if node_name == "select_painpoint":
                painpoint = state_update.get("painpoint")
                if painpoint:
                    pp_desc = ""
                    if hasattr(painpoint, "description"):
                        pp_desc = painpoint.description
                    elif isinstance(painpoint, dict):
                        pp_desc = painpoint.get("description", "")
                    if self.progress.iteration > 0:
                        self.progress.add_iteration(
                            index=self.progress.iteration,
                            painpoint=pp_desc,
                        )

            # Capture novelty data
            if node_name == "check_novelty":
                novelty = state_update.get("novelty_result")
                if novelty and isinstance(novelty, dict):
                    self.progress.add_iteration(
                        index=self.progress.iteration,
                        novelty_score=novelty.get("novelty_score", 0.0),
                    )

            # Capture review data
            if node_name == "review_idea":
                review = state_update.get("review_result")
                if review:
                    review_data = {}
                    if hasattr(review, "overall_score"):
                        review_data["score"] = review.overall_score
                        review_data["review_comments"] = getattr(review, "comments", "")
                        review_data["review_strengths"] = getattr(review, "strengths", []) or []
                        review_data["review_weaknesses"] = getattr(review, "weaknesses", []) or []
                        review_data["review_suggestions"] = getattr(review, "suggestions", []) or []
                    elif isinstance(review, dict):
                        review_data["score"] = review.get("overall_score", 0)
                        review_data["review_comments"] = review.get("comments", "")
                        review_data["review_strengths"] = review.get("strengths", [])
                        review_data["review_weaknesses"] = review.get("weaknesses", [])
                        review_data["review_suggestions"] = review.get("suggestions", [])
                    
                    self.progress.add_iteration(
                        index=self.progress.iteration,
                        **review_data,
                    )

            # Capture feasibility data
            if node_name == "check_code_feasibility":
                feasibility = state_update.get("code_feasibility")
                if feasibility:
                    feas_data = {}
                    if hasattr(feasibility, "feasibility_score"):
                        feas_data["feasibility_score"] = feasibility.feasibility_score
                        feas_data["feasibility_analysis"] = getattr(feasibility, "analysis", "")
                    elif isinstance(feasibility, dict):
                        feas_data["feasibility_score"] = feasibility.get("feasibility_score", 0)
                        feas_data["feasibility_analysis"] = feasibility.get("analysis", "")
                    
                    self.progress.add_iteration(
                        index=self.progress.iteration,
                        **feas_data,
                    )

            # Update iteration history on decision (enhanced version)
            if node_name == "decide_next_action":
                should_continue = state_update.get("should_continue", True)
                decision = "reject" if should_continue else "accept"
                review_metrics = state_update.get("evaluation_metrics", {})
                score = review_metrics.get("review_score", 0)
                decision_reasons = state_update.get("decision_reason", [])
                
                self.progress.add_iteration(
                    index=self.progress.iteration,
                    idea_title=self.progress.current_idea.get("title", "") if self.progress.current_idea else "",
                    score=score,
                    decision=decision,
                    status="completed",
                    decision_reasons=decision_reasons if isinstance(decision_reasons, list) else [],
                )
            
            # Infer phase
            phase = self._infer_phase_from_node(node_name)
            if phase:
                self.progress.phase = phase
            
            # Calculate progress percentage
            self.progress.progress_percent = self._calculate_progress(node_name)
            
            self._notify_progress()

    def _get_step_display_name(self, node_name: str) -> str:
        """Convert node name to user-friendly display name."""
        name_map = {
            "select_painpoint": "选择研究痛点",
            "retrieve_papers": "检索相关论文",
            "generate_idea": "生成研究想法",
            "check_novelty": "检查新颖性",
            "review_idea": "学术评审",
            "check_code_feasibility": "代码可行性检查",
            "decide_next_action": "智能决策",
            "finalize_idea": "确认最终想法",
            "plan_experiment": "规划实验方案",
            "generate_proposal": "生成研究提案",
            "generate_scaffold": "生成代码脚手架",
        }
        return name_map.get(node_name, node_name)

    def _infer_phase_from_node(self, node_name: str) -> Optional[WorkflowPhase]:
        """Infer current phase from node name."""
        phase1_nodes = {"select_painpoint", "retrieve_papers", "generate_idea", "check_novelty", "review_idea", "check_code_feasibility", "decide_next_action"}
        phase2_nodes = {"finalize_idea", "plan_experiment", "generate_proposal", "generate_scaffold"}
        
        if node_name in phase1_nodes:
            return WorkflowPhase.PHASE1_IDEATION
        elif node_name in phase2_nodes:
            return WorkflowPhase.PHASE2_PLANNING
        return None

    def _calculate_progress(self, node_name: str) -> float:
        """Calculate progress percentage based on current node."""
        # Node progress mapping - 创意构思阶段 5%~50%，实验规划阶段 55%~95%
        node_progress = {
            "select_painpoint": 5, "retrieve_papers": 10, "generate_idea": 15,
            "check_novelty": 20, "review_idea": 25, "check_code_feasibility": 28,
            "decide_next_action": 30, "finalize_idea": 35,
            "plan_experiment": 55, "generate_proposal": 70, "generate_scaffold": 85,
        }
        return node_progress.get(node_name, self.progress.progress_percent)
    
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
