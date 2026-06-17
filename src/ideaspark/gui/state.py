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


_APPLICATION_SERVICE_FACTORY = None
_APPLICATION_SERVICE_IMPORT_ERROR: Optional[Exception] = None
_APPLICATION_SERVICE_IMPORT_LOCK = threading.Lock()
_APPLICATION_SERVICE_IMPORT_READY = threading.Event()
_APPLICATION_SERVICE_INSTANCE = None
_APPLICATION_SERVICE_INSTANCE_LOCK = threading.Lock()
_APPLICATION_SERVICE_START_TIMEOUT_SECONDS = 15.0
_APPLICATION_SERVICE_START_RETRIES = 1


def _prewarm_application_service(force_restart: bool = False) -> None:
    """Import ApplicationService on a background thread before workflow execution."""
    global _APPLICATION_SERVICE_FACTORY, _APPLICATION_SERVICE_IMPORT_ERROR
    with _APPLICATION_SERVICE_IMPORT_LOCK:
        if _APPLICATION_SERVICE_IMPORT_READY.is_set() and not force_restart:
            return
        if force_restart:
            _APPLICATION_SERVICE_FACTORY = None
            _APPLICATION_SERVICE_IMPORT_ERROR = None
            _APPLICATION_SERVICE_IMPORT_READY.clear()
        elif _APPLICATION_SERVICE_FACTORY is not None:
            return

        def worker() -> None:
            global _APPLICATION_SERVICE_FACTORY, _APPLICATION_SERVICE_IMPORT_ERROR
            try:
                from ideaspark.application.service import ApplicationService

                _APPLICATION_SERVICE_FACTORY = ApplicationService
                _APPLICATION_SERVICE_IMPORT_ERROR = None
            except Exception as exc:
                _APPLICATION_SERVICE_IMPORT_ERROR = exc
            finally:
                _APPLICATION_SERVICE_IMPORT_READY.set()

        threading.Thread(target=worker, name="ideaspark-service-prewarm", daemon=True).start()


def _get_application_service(timeout_seconds: float, retries: int):
    """Get a cached ApplicationService instance with timeout and retry protection."""
    last_error: Optional[Exception] = None
    for attempt in range(retries + 1):
        _prewarm_application_service(force_restart=attempt > 0)
        if not _APPLICATION_SERVICE_IMPORT_READY.wait(timeout_seconds):
            last_error = TimeoutError(
                f"工作流初始化超时：{timeout_seconds:.0f} 秒内未完成服务加载"
            )
            continue
        if _APPLICATION_SERVICE_IMPORT_ERROR is not None:
            last_error = RuntimeError(
                f"工作流初始化失败：{_APPLICATION_SERVICE_IMPORT_ERROR}"
            )
            continue
        with _APPLICATION_SERVICE_INSTANCE_LOCK:
            global _APPLICATION_SERVICE_INSTANCE
            if _APPLICATION_SERVICE_INSTANCE is None:
                assert _APPLICATION_SERVICE_FACTORY is not None
                _APPLICATION_SERVICE_INSTANCE = _APPLICATION_SERVICE_FACTORY()
            return _APPLICATION_SERVICE_INSTANCE
    assert last_error is not None
    raise last_error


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
    # Run depth — controls which nodes execute and how progress scales to 100%
    output_mode: str = "validated_idea"
    # 【已废弃】Iteration history — UI 层已改用 verification_history + overturn_events
    iteration_history: list[dict] = field(default_factory=list)
    # Verification loop tracking
    verification_round: int = 0
    verification_max_rounds: int = 5
    verification_history: list[dict] = field(default_factory=list)
    # 每条记录: {round, confidence, evidence_count, action, timestamp}
    verification_status: str = ""  # current verification status text
    verification_budget_remaining: int = 30
    verification_budget_total: int = 30
    claims_count: int = 0
    # === 自我推翻事件追踪 ===
    # 每条记录: {round, claim_id, statement, verdict_status, weakness, contradiction_source, confidence_before, confidence_after, timestamp}
    overturn_events: list[dict] = field(default_factory=list)
    # 当前轮次的断言及其裁决
    current_verification_claims: list[dict] = field(default_factory=list)
    # 各类状态计数
    refuted_claims_count: int = 0
    partial_overlap_count: int = 0
    verified_count: int = 0
    first_event_received: bool = False
    # === 创意迭代历程（跨想法的外层循环）===
    # 每条记录: {attempt, painpoint, idea_title, stage, verdict,
    #            reject_stage, reason, confidence}
    # stage: generating|screening|verifying|auditing|done
    # verdict: pending|rejected|accepted
    attempt_history: list[dict] = field(default_factory=list)

    def start_attempt(self, attempt: int, painpoint: str = ""):
        """Open a new idea-attempt record (outer generate→evaluate→regenerate loop)."""
        # Avoid duplicating an attempt already opened for this iteration.
        for rec in self.attempt_history:
            if rec["attempt"] == attempt:
                if painpoint:
                    rec["painpoint"] = painpoint
                return
        self.attempt_history.append({
            "attempt": attempt,
            "painpoint": painpoint,
            "idea_title": "",
            "stage": "generating",
            "verdict": "pending",
            "reject_stage": "",
            "reason": "",
            "confidence": 0.0,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
        })

    def _current_attempt(self) -> Optional[dict]:
        """Return the most recent attempt record, if any."""
        return self.attempt_history[-1] if self.attempt_history else None

    def update_attempt(self, **changes):
        """Patch the current attempt record."""
        rec = self._current_attempt()
        if rec is not None:
            rec.update(changes)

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
        retrieve_top_k: int = 0,
        output_mode: str = "validated_idea",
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
            current_step="正在加载工作流组件...",
            max_iterations=max_iterations,
            output_mode=output_mode,
        )
        _prewarm_application_service()
        self._notify_progress()

        self._thread = threading.Thread(
            target=self._run_workflow,
            args=(research_domain, max_iterations, score_threshold, retrieve_top_k, output_mode),
            daemon=True,
        )
        self._thread.start()

        return True
    
    def start_output_only(self, seed_state: dict, output_mode: str = "full") -> bool:
        """
        Start a follow-up, output-only run seeded with an already-validated idea.

        Re-enters the graph at finalize_idea to generate proposal / experiment
        plan / code scaffold without repeating ideation or verification.

        Returns:
            True if started successfully, False if already running or no idea.
        """
        if self.is_running():
            return False

        if not (seed_state.get("final_idea") or seed_state.get("current_idea")):
            self.progress = ProgressInfo(
                status=WorkflowStatus.ERROR,
                phase=WorkflowPhase.ERROR,
                error_message="未找到可用于生成后续内容的想法",
            )
            self.progress.add_log("错误：缺少已验证想法，无法生成后续内容")
            self._notify_progress()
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
            self._notify_progress()
            return False

        self._cancel_event.clear()
        self._pause_event.set()

        self.progress = ProgressInfo(
            status=WorkflowStatus.RUNNING,
            phase=WorkflowPhase.PHASE2_PLANNING,
            current_step="正在准备生成后续内容...",
            output_mode=output_mode,
        )
        _prewarm_application_service()
        self._notify_progress()

        self._thread = threading.Thread(
            target=self._run_output_workflow,
            args=(seed_state, output_mode),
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
    
            from ideaspark.application.service import ApplicationService

            service = ApplicationService()
            indexed = service.initialize_knowledge_base(limit=limit, discipline_id=discipline_id)
    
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
            
            from ideaspark.application.service import ApplicationService
            
            service = ApplicationService()
            report = service.update_knowledge_from_surveys(limit=limit)
            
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
        retrieve_top_k: int = 0,
        output_mode: str = "validated_idea",
    ):
        """Background thread function for main workflow execution."""
        try:
            self._log("开始研究工作流")
            self._log(f"研究方向: {research_domain}")
            mode_display = {
                "fast_preview": "快速预览",
                "validated_idea": "验证想法",
                "proposal": "含研究提案",
                "full": "完整流程",
            }.get(output_mode, output_mode)
            self._log(f"最大迭代: {max_iterations}, 评分阈值: {score_threshold}, 论文检索数: {retrieve_top_k or '默认'}, 输出深度: {mode_display}")
            
            self.progress.phase = WorkflowPhase.PHASE1_IDEATION
            self.progress.current_step = "正在加载工作流组件..."
            self.progress.max_iterations = max_iterations
            self._notify_progress()
            
            from ideaspark.config.settings import get_settings
            
            settings = get_settings()
            settings.ensure_directories()
            
            service = None
            for attempt in range(_APPLICATION_SERVICE_START_RETRIES + 1):
                try:
                    if attempt > 0:
                        self._log(f"工作流组件加载重试 {attempt}/{_APPLICATION_SERVICE_START_RETRIES}")
                    service = _get_application_service(
                        timeout_seconds=_APPLICATION_SERVICE_START_TIMEOUT_SECONDS,
                        retries=0,
                    )
                    break
                except Exception as service_error:
                    if attempt >= _APPLICATION_SERVICE_START_RETRIES:
                        raise service_error
                    logger.warning("ApplicationService warmup failed, retrying: %s", service_error)
            assert service is not None
            
            self.progress.current_step = "阶段一：创意构思"
            self._notify_progress()
            
            # Initialize accumulated state for tracking
            self._accumulated_state = {}
            
            # Fields using Annotated[..., operator.add] in ResearchState
            # These must be APPENDED, not overwritten, when accumulating stream deltas
            self._additive_fields = {
                "logs", "painpoints_tried", "idea_proposals", "search_history",
            }
            
            final_state = None
            
            # Use stream mode to get each node's state updates
            for event in service.stream_workflow(
                domain=research_domain,
                max_iterations=max_iterations,
                score_threshold=score_threshold,
                retrieve_top_k=retrieve_top_k,
                output_mode=output_mode,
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

            # Stream finished — generation is done. Switch the step label off the
            # last node's "生成…" text so the Progress view doesn't read as still
            # generating while we persist outputs below.
            self.progress.current_step = "正在保存输出..."
            self._notify_progress()

            # Save outputs via ApplicationService (public API, not private method)
            if final_state:
                output_dir = service.create_output_dir(self._accumulated_state)
                result = service.save_outputs(self._accumulated_state, output_dir)
                self.progress.output_dir = Path(result.get("output_dir", ""))
                self._log(f"输出目录: {self.progress.output_dir}")

            self.progress.status = WorkflowStatus.COMPLETED
            self.progress.phase = WorkflowPhase.COMPLETED
            self.progress.progress_percent = 100.0
            self.progress.current_step = "已完成"
            self._log("研究工作流完成！")
            
        except Exception as e:
            self.progress.status = WorkflowStatus.ERROR
            self.progress.phase = WorkflowPhase.ERROR
            self.progress.error_message = str(e)
            self._log(f"错误: {e}")
            logger.exception("Workflow error")
        
        self._notify_progress()

    def _run_output_workflow(self, seed_state: dict, output_mode: str = "full"):
        """Background thread function for follow-up, output-only generation."""
        try:
            self._log("开始生成后续内容（提案 / 实验方案 / 代码脚手架）")
            idea = seed_state.get("final_idea") or seed_state.get("current_idea") or {}
            idea_title = idea.get("title", "") if isinstance(idea, dict) else getattr(idea, "title", "")
            if idea_title:
                self._log(f"基于已验证想法: {idea_title}")

            self.progress.phase = WorkflowPhase.PHASE2_PLANNING
            self.progress.current_step = "正在加载工作流组件..."
            self._notify_progress()

            from ideaspark.config.settings import get_settings

            settings = get_settings()
            settings.ensure_directories()

            service = None
            for attempt in range(_APPLICATION_SERVICE_START_RETRIES + 1):
                try:
                    if attempt > 0:
                        self._log(f"工作流组件加载重试 {attempt}/{_APPLICATION_SERVICE_START_RETRIES}")
                    service = _get_application_service(
                        timeout_seconds=_APPLICATION_SERVICE_START_TIMEOUT_SECONDS,
                        retries=0,
                    )
                    break
                except Exception as service_error:
                    if attempt >= _APPLICATION_SERVICE_START_RETRIES:
                        raise service_error
                    logger.warning("ApplicationService warmup failed, retrying: %s", service_error)
            assert service is not None

            self.progress.current_step = "生成后续内容"
            self._notify_progress()

            # Pre-seed accumulated state with the carried-over fields so the saved
            # final_state.json stays complete (idea + verification + papers + new outputs).
            self._accumulated_state = dict(seed_state)
            self._accumulated_state["output_mode"] = output_mode
            self._additive_fields = {
                "logs", "painpoints_tried", "idea_proposals", "search_history",
            }

            final_state = None
            for event in service.stream_output_workflow(
                seed_state=seed_state,
                output_mode=output_mode,
            ):
                if self._cancel_event.is_set():
                    return
                if self._check_pause():
                    return
                self._process_workflow_event(event)
                final_state = event

            if self._cancel_event.is_set():
                return

            # Stream finished — generation is done. Update the step label before
            # the (possibly slow) save so Progress doesn't keep showing "生成…".
            self.progress.current_step = "正在保存输出..."
            self._notify_progress()

            if final_state:
                # Reuse the original experiment directory when the seed carries one,
                # so follow-up artifacts are appended in-place rather than creating
                # a new timestamped directory that looks like a brand-new run.
                source_dir = seed_state.get("_source_experiment_dir", "")
                if source_dir:
                    output_dir = Path(source_dir)
                    output_dir.mkdir(parents=True, exist_ok=True)
                else:
                    output_dir = service.create_output_dir(self._accumulated_state)
                result = service.save_outputs(self._accumulated_state, output_dir)
                self.progress.output_dir = Path(result.get("output_dir", ""))
                self._log(f"输出目录: {self.progress.output_dir}")

            self.progress.status = WorkflowStatus.COMPLETED
            self.progress.phase = WorkflowPhase.COMPLETED
            self.progress.progress_percent = 100.0
            self.progress.current_step = "已完成"
            self._log("后续内容生成完成！")

        except Exception as e:
            self.progress.status = WorkflowStatus.ERROR
            self.progress.phase = WorkflowPhase.ERROR
            self.progress.error_message = str(e)
            self._log(f"错误: {e}")
            logger.exception("Output-only workflow error")

        self._notify_progress()

    def _process_workflow_event(self, event: dict):
        """Parse workflow event and update progress info.
        
        LangGraph stream event format: {node_name: state_update_dict}
        """
        for node_name, state_update in event.items():
            if not isinstance(state_update, dict):
                continue
            
            # Accumulate state updates — handle Annotated[..., operator.add] fields correctly
            for key, value in state_update.items():
                if key in self._additive_fields and isinstance(value, list):
                    existing = self._accumulated_state.get(key, [])
                    self._accumulated_state[key] = existing + value
                else:
                    self._accumulated_state[key] = value
            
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
            
            # Update review result (from generate_idea candidate ranking)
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

                    # Outer loop: record the idea title for the current attempt.
                    idea_title = ""
                    if hasattr(idea, "title"):
                        idea_title = idea.title
                    elif isinstance(idea, dict):
                        idea_title = idea.get("title", "")
                    self.progress.update_attempt(
                        idea_title=idea_title, stage="screening"
                    )

            # Capture painpoint data
            if node_name == "select_painpoint":
                painpoint = state_update.get("painpoint")
                # A new painpoint selection = a new idea attempt in the outer loop.
                new_iter = state_update.get("iteration", self.progress.iteration)
                pp_desc = ""
                if painpoint is not None:
                    if hasattr(painpoint, "description"):
                        pp_desc = painpoint.description
                    elif isinstance(painpoint, dict):
                        pp_desc = painpoint.get("description", "")
                if new_iter and new_iter > 0:
                    self.progress.start_attempt(new_iter, pp_desc)
                if pp_desc and self.progress.iteration > 0:
                    self.progress.add_iteration(
                        index=self.progress.iteration,
                        painpoint=pp_desc,
                    )
            
            # === Verification system data capture ===

            # L0 screening verdict (outer loop): reject → idea discarded, regenerate
            if node_name == "screen_idea":
                sr = state_update.get("screening_result")
                if sr and isinstance(sr, dict):
                    if sr.get("action") == "reject":
                        self.progress.update_attempt(
                            stage="done",
                            verdict="rejected",
                            reject_stage="L0 新颖性筛查",
                            reason=sr.get("reason", "")
                            or f"与已有论文重叠度过高 ({sr.get('overlap_score', 0):.2f})",
                            confidence=sr.get("overlap_score", 0.0),
                        )
                    else:
                        self.progress.update_attempt(stage="verifying")

            # L1 fast-verify verdict (outer loop)
            if node_name == "fast_verify":
                fr = state_update.get("fast_verify_result")
                if fr and isinstance(fr, dict):
                    if fr.get("action") == "reject":
                        red_flags = fr.get("red_flags", [])
                        reason = fr.get("reason", "")
                        if not reason and red_flags:
                            reason = "；".join(str(r) for r in red_flags[:2])
                        self.progress.update_attempt(
                            stage="done",
                            verdict="rejected",
                            reject_stage="L1 快速验证",
                            reason=reason or "快速验证发现硬伤",
                            confidence=fr.get("quick_confidence", 0.0),
                        )
                    else:
                        self.progress.update_attempt(stage="verifying")

            # L3 final audit verdict (outer loop)
            if node_name == "final_audit":
                ar = state_update.get("audit_result")
                if ar and isinstance(ar, dict):
                    if ar.get("verdict") == "reject":
                        self.progress.update_attempt(
                            stage="done",
                            verdict="rejected",
                            reject_stage="L3 终审",
                            reason=ar.get("summary", "") or "终审未通过",
                            confidence=ar.get("confidence", 0.0),
                        )

            # Capture claims extraction data
            if node_name == "extract_claims":
                claims = state_update.get("claims", [])
                # extract_claims does not emit verification_round; the round is
                # incremented later in verify_claims. Show the *upcoming* round
                # (current + 1) rather than a misleading 0.
                upcoming_round = self.progress.verification_round + 1
                self.progress.claims_count = len(claims)
                self.progress.verification_status = (
                    f"已提取 {len(claims)} 条断言，开始第 {upcoming_round} 轮验证"
                )
            
            # Capture verification results
            if node_name == "verify_claims":
                v_result = state_update.get("verification_result")
                v_history = state_update.get("verification_history", [])
                remaining = state_update.get("verification_search_budget")

                # The backend increments the round inside verify_claims itself, so
                # the authoritative round number lives in this state update — not in
                # extract_claims (which never emits it). Without this, every round
                # records round 0 in the timeline.
                v_round = state_update.get("verification_round")
                if v_round is not None:
                    self.progress.verification_round = v_round

                if v_result and isinstance(v_result, dict):
                    confidence = v_result.get("overall_confidence", 0)
                    evidence_count = v_result.get("total_evidence_count", 0)
                    action = v_result.get("recommended_action", "")
                    
                    # Update progress verification history
                    round_record = {
                        "round": self.progress.verification_round,
                        "confidence": round(confidence, 3),
                        "evidence_count": evidence_count,
                        "action": action,
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                    }
                    self.progress.verification_history.append(round_record)
                    self.progress.verification_status = (
                        f"第 {self.progress.verification_round} 轮验证完成 | "
                        f"置信度: {confidence:.2f} | 证据: {evidence_count}"
                    )
                
                if remaining is not None:
                    self.progress.verification_budget_remaining = remaining
                
                # === 捕获自我推翻事件 ===
                claim_verdicts = state_update.get("claim_verdicts", [])
                if claim_verdicts:
                    prev_confidence = 0
                    if len(self.progress.verification_history) >= 2:
                        prev_confidence = self.progress.verification_history[-2].get("confidence", 0)
                    
                    # prev_confidence: 上一轮验证历史中的置信度（轮次开始前）
                    # current_confidence: 本轮刚完成的置信度
                    current_confidence = 0
                    if self.progress.verification_history:
                        current_confidence = self.progress.verification_history[-1].get("confidence", 0)
                    
                    for cv_dict in claim_verdicts:
                        status = cv_dict.get("status", "")
                        if status in ("refuted", "partial_overlap"):
                            # 这是一次自我推翻事件
                            weaknesses = cv_dict.get("weakness", [])
                            contradiction_src = ""
                            for ev in cv_dict.get("evidence", []):
                                if ev.get("relation_type") == "contradicts":
                                    contradiction_src = ev.get("title", ev.get("source", ""))
                                    break
                            
                            self.progress.overturn_events.append({
                                "round": self.progress.verification_round,
                                "claim_id": cv_dict.get("claim_id", ""),
                                "statement": cv_dict.get("statement", "")[:120],
                                "verdict_status": status,
                                "weakness": " | ".join(weaknesses[:3]) if weaknesses else "",
                                "contradiction_source": contradiction_src,
                                "confidence_before": round(prev_confidence, 3),
                                "confidence_after": round(current_confidence, 3),
                                "timestamp": datetime.now().strftime("%H:%M:%S"),
                            })
                    
                    # 统计各类状态数量
                    refuted = sum(1 for cv in claim_verdicts if cv.get("status") == "refuted")
                    partial = sum(1 for cv in claim_verdicts if cv.get("status") == "partial_overlap")
                    verified = sum(1 for cv in claim_verdicts if cv.get("status") == "verified")
                    self.progress.refuted_claims_count = refuted
                    self.progress.partial_overlap_count = partial
                    self.progress.verified_count = verified
                    self.progress.current_verification_claims = claim_verdicts
            
            # Capture verification decision
            if node_name == "verification_decision":
                action = state_update.get("verification_decision_action", "")
                action_display = {
                    "accept": "接受",
                    "targeted_refinement": "定向优化",
                    "continue_search": "继续搜索",
                    "reject": "拒绝",
                }.get(action, action)
                self.progress.verification_status = f"验证决策: {action_display}"
                
                # If accepted, mark iteration as completed
                if action == "accept":
                    confidence = 0
                    if self.progress.verification_history:
                        confidence = self.progress.verification_history[-1].get("confidence", 0)
                    self.progress.add_iteration(
                        index=self.progress.iteration or 1,
                        idea_title=self.progress.current_idea.get("title", "") if self.progress.current_idea else "",
                        score=confidence,
                        decision="accept",
                        status="completed",
                        decision_reasons=[f"验证通过 (置信度: {confidence:.2f}, 轮次: {self.progress.verification_round})"],
                    )
                    # Outer loop: this attempt survived L2 → accepted.
                    self.progress.update_attempt(
                        stage="done", verdict="accepted", confidence=confidence
                    )
                elif action == "reject":
                    confidence = 0
                    if self.progress.verification_history:
                        confidence = self.progress.verification_history[-1].get("confidence", 0)
                    self.progress.update_attempt(
                        stage="done",
                        verdict="rejected",
                        reject_stage="L2 对抗性验证",
                        reason=f"多轮验证后置信度不足 ({confidence:.2f})",
                        confidence=confidence,
                    )
                
                # === 追踪轮次间决策变化（模型改变主意） ===
                prev_action = ""
                if len(self.progress.verification_history) >= 2:
                    prev_action = self.progress.verification_history[-2].get("action", "")
                current_action = (
                    self.progress.verification_history[-1].get("action", "")
                    if self.progress.verification_history else action
                )
                if prev_action and current_action and prev_action != current_action:
                    # 模型改变了决策 —— 标记最新的推翻事件
                    if self.progress.overturn_events:
                        self.progress.overturn_events[-1]["decision_changed"] = True
                        self.progress.overturn_events[-1]["prev_action"] = prev_action
                        self.progress.overturn_events[-1]["new_action"] = current_action
            
            # Capture targeted refinement
            if node_name == "targeted_refine":
                self.progress.verification_status = "定向优化中，即将开始新一轮验证..."
            
            # Infer phase
            phase = self._infer_phase_from_node(node_name)
            if phase:
                self.progress.phase = phase
            
            # Calculate progress percentage
            self.progress.progress_percent = self._calculate_progress(node_name)
            self.progress.first_event_received = True
            
            self._notify_progress()

    def _get_step_display_name(self, node_name: str) -> str:
        """Convert node name to user-friendly display name."""
        name_map = {
            "select_painpoint": "选择研究痛点",
            "retrieve_papers": "检索相关论文",
            "generate_idea": "生成研究想法",
            "finalize_idea": "确认最终想法",
            "plan_experiment": "规划实验方案",
            "generate_proposal": "生成研究提案",
            "generate_scaffold": "生成代码脚手架",
            # Verification system nodes
            "funnel_recall": "漏斗检索",
            "screen_idea": "L0 筛查",
            "extract_claims": "提取可验证断言",
            "fast_verify": "L1 快速验证",
            "verify_claims": "对抗性验证断言",
            "verification_decision": "验证决策",
            "targeted_refine": "定向优化想法",
            "final_audit": "L3 终审",
        }
        return name_map.get(node_name, node_name)

    def _infer_phase_from_node(self, node_name: str) -> Optional[WorkflowPhase]:
        """Infer current phase from node name."""
        phase1_nodes = {
            "select_painpoint", "retrieve_papers", "generate_idea",
            # Verification system nodes
            "funnel_recall", "screen_idea", "extract_claims", "fast_verify",
            "verify_claims", "verification_decision", "targeted_refine", "final_audit",
        }
        phase2_nodes = {"finalize_idea", "plan_experiment", "generate_proposal", "generate_scaffold"}
        
        if node_name in phase1_nodes:
            return WorkflowPhase.PHASE1_IDEATION
        elif node_name in phase2_nodes:
            return WorkflowPhase.PHASE2_PLANNING
        return None

    def _calculate_progress(self, node_name: str) -> float:
        """Calculate progress percentage based on current node and run depth.

        The raw node map below is the *full*-pipeline scale (terminal node
        generate_scaffold ≈ 85). Shallower output_modes finish earlier, so we
        rescale by the terminal node of the active mode — otherwise a fast
        preview would freeze at 45% when it is actually done.
        """
        # Node progress mapping - 创意构思阶段 5%~50%，实验规划阶段 55%~95%
        node_progress = {
            "select_painpoint": 5, "retrieve_papers": 10, "generate_idea": 15,
            "funnel_recall": 18, "screen_idea": 20,
            "extract_claims": 22, "fast_verify": 24,
            "verify_claims": 28, "verification_decision": 32,
            "targeted_refine": 34, "final_audit": 38,
            "finalize_idea": 45,
            "plan_experiment": 55, "generate_proposal": 70, "generate_scaffold": 85,
        }
        raw = node_progress.get(node_name)
        if raw is None:
            return self.progress.progress_percent

        # Terminal node (raw value) for each mode — what should map to ~100%.
        mode_terminal = {
            "fast_preview": 45,    # preview_stop → finalize_idea
            "validated_idea": 45,  # finalize_idea
            "proposal": 70,        # generate_proposal
            "full": 85,            # generate_scaffold
        }
        terminal = mode_terminal.get(self.progress.output_mode, 85)
        scaled = min(100.0, raw * 100.0 / terminal)
        return scaled
    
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
