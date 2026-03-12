"""Progress page component for FARS GUI - Workflow execution monitoring."""

import asyncio
from typing import Optional
from urllib.parse import parse_qs, urlparse

from nicegui import app, ui

from fars.gui.state import (
    GUIWorkflowRunner,
    ProgressInfo,
    WorkflowPhase,
    WorkflowStatus,
    get_workflow_runner,
)


class ProgressPage:
    """Progress page component for monitoring workflow execution."""
    
    def __init__(self):
        self.runner = get_workflow_runner()
        self.log_area: Optional[ui.log] = None
        self.phase_labels: dict = {}
        self.progress_bar: Optional[ui.linear_progress] = None
        self.status_label: Optional[ui.label] = None
        self.iteration_cards: list = []
        self.timeline_container: Optional[ui.row] = None
        
        self._build_ui()
        
        # Set up progress callback
        self.runner.add_progress_callback(self._on_progress_update)
        
        # Start periodic UI update
        self._timer = ui.timer(1.0, self._update_ui)
        
        # Check action after a short delay to ensure UI is ready
        ui.timer(0.1, self._check_action, once=True)
    
    def _build_ui(self):
        """Build the progress page UI."""
        with ui.column().classes("w-full max-w-6xl mx-auto p-6"):
            # Header with status
            self._build_header_section()
            
            # Phase visualization - compact horizontal
            self._build_phase_section()
            
            # Iteration timeline - new feature
            self._build_iteration_timeline()
            
            # Current iteration details
            self._build_current_iteration()
            
            # Log output
            self._build_log_section()
            
            # Control buttons
            self._build_control_section()
    
    def _build_header_section(self):
        """Build compact header with status and progress."""
        with ui.card().classes("w-full mb-3"):
            with ui.card_section().classes("w-full p-3"):
                with ui.row().classes("items-center justify-between w-full"):
                    # Left: Title and status
                    with ui.column().classes("gap-1"):
                        with ui.row().classes("items-center gap-3"):
                            ui.label("工作流执行").classes("text-xl font-bold")
                            self.status_badge = ui.badge("空闲").props("color=grey")
                        self.step_label = ui.label("等待开始...").classes("text-sm text-gray-500")
                    
                    # Right: Progress info
                    with ui.column().classes("items-end gap-1"):
                        self.iteration_label = ui.label("迭代: 0 / 10").classes("text-base font-medium")
                        self.status_label = ui.label("状态: 就绪").classes("text-sm text-gray-600")
                
                # Progress bar
                self.progress_bar = ui.linear_progress(value=0, show_value=False).classes("mt-2")
    
    def _build_phase_section(self):
        """Build compact phase visualization."""
        with ui.card().classes("w-full mb-3"):
            with ui.card_section().classes("w-full p-3"):
                ui.label("工作流阶段").classes("text-base font-bold mb-2")
                
                phases = [
                    ("phase1", "创意构思", "lightbulb", "#fbbf24"),
                    ("phase2", "实验规划", "science", "#60a5fa"),
                    ("phase3", "用户实验", "build", "#a78bfa"),
                    ("phase4", "论文写作", "edit_document", "#34d399"),
                ]
                
                with ui.row().classes("gap-2 w-full justify-between"):
                    for phase_id, phase_name, icon, color in phases:
                        with ui.card().classes("flex-1 p-2 text-center transition-all duration-300") as card:
                            self.phase_labels[phase_id] = card
                            with ui.row().classes("items-center justify-center gap-1"):
                                ui.icon(icon, size="sm").classes(f"text-gray-400")
                                ui.label(phase_name).classes("text-xs font-medium")
    
    def _build_iteration_timeline(self):
        """Build iteration timeline with visual cards."""
        with ui.card().classes("w-full mb-3"):
            with ui.card_section().classes("w-full p-3"):
                with ui.row().classes("items-center justify-between mb-2"):
                    ui.label("迭代历程").classes("text-base font-bold")
                    ui.label().bind_text_from(
                        self.runner.progress, "iteration",
                        backward=lambda x: f"第 {x} 轮"
                    ).classes("text-sm text-gray-500")
                
                # Timeline container - scrollable horizontal
                with ui.scroll_area().classes("w-full h-32"):
                    self.timeline_container = ui.row().classes("gap-2 w-full")
                    
                    # Placeholder for empty state
                    self.empty_timeline_label = ui.label("暂无迭代记录，等待工作流启动...").classes(
                        "text-gray-400 text-sm w-full text-center py-4"
                    )
    
    def _build_current_iteration(self):
        """Build current iteration details section."""
        with ui.card().classes("w-full mb-3"):
            with ui.card_section().classes("w-full p-3"):
                ui.label("当前迭代详情").classes("text-base font-bold mb-2")
                
                with ui.grid().classes("grid-cols-4 gap-4 w-full"):
                    # Idea title
                    with ui.column().classes("gap-1"):
                        ui.label("想法标题").classes("text-xs text-gray-500")
                        self.idea_label = ui.label("-").classes("text-sm font-medium truncate")
                    
                    # Score
                    with ui.column().classes("gap-1"):
                        ui.label("评分").classes("text-xs text-gray-500")
                        self.score_label = ui.label("-").classes("text-sm font-medium")
                    
                    # Decision
                    with ui.column().classes("gap-1"):
                        ui.label("决策").classes("text-xs text-gray-500")
                        self.decision_label = ui.label("-").classes("text-sm font-medium")
                    
                    # Phase
                    with ui.column().classes("gap-1"):
                        ui.label("当前阶段").classes("text-xs text-gray-500")
                        self.phase_detail_label = ui.label("-").classes("text-sm font-medium")
    
    def _build_log_section(self):
        """Build log output section."""
        with ui.card().classes("w-full mb-3"):
            with ui.card_section().classes("w-full p-3"):
                with ui.row().classes("items-center justify-between mb-2"):
                    ui.label("运行日志").classes("text-base font-bold")
                    ui.button(
                        icon="clear_all",
                        on_click=self._clear_logs
                    ).props("flat dense size=sm").tooltip("清空日志")
                
                self.log_area = ui.log(max_lines=100).classes("w-full h-48 bg-gray-900 text-green-400 font-mono text-xs")
    
    def _build_control_section(self):
        """Build control buttons section."""
        with ui.row().classes("gap-3 justify-center w-full"):
            self.pause_btn = ui.button(
                "暂停",
                icon="pause",
                on_click=self._pause_workflow
            ).props("color=orange unelevated")
            self.pause_btn.set_enabled(False)
            
            self.resume_btn = ui.button(
                "继续",
                icon="play_arrow",
                on_click=self._resume_workflow
            ).props("color=green unelevated")
            self.resume_btn.set_enabled(False)
            
            self.cancel_btn = ui.button(
                "取消",
                icon="stop",
                on_click=self._cancel_workflow
            ).props("color=red unelevated")
            self.cancel_btn.set_enabled(False)
            
            self.view_results_btn = ui.button(
                "查看结果",
                icon="description",
                on_click=lambda: ui.navigate.to("/results")
            ).props("outline")
            self.view_results_btn.set_enabled(False)
    
    def _check_action(self):
        """Check URL parameters and storage for action to perform."""
        try:
            action = None
            
            # Try to get action from URL query string
            try:
                # NiceGUI stores query params in context
                context = ui.context
                if hasattr(context, 'client') and context.client:
                    # Get the full URL from client
                    client = context.client
                    if hasattr(client, 'page_route'):
                        route = client.page_route or ""
                        if "?" in route:
                            from urllib.parse import parse_qs
                            params = parse_qs(route.split("?")[1])
                            action = params.get("action", [None])[0]
            except Exception:
                pass
            
            # Fallback to storage (from home page navigation)
            if not action:
                action = app.storage.user.get("pending_action")
                if action:
                    del app.storage.user["pending_action"]
            
            if action:
                if action == "run":
                    ui.timer(0.1, lambda: self._start_workflow(), once=True)
                elif action == "init":
                    ui.timer(0.1, lambda: self._start_init(), once=True)
                elif action == "resume":
                    ui.timer(0.1, lambda: self._resume_from_checkpoint(), once=True)
        except Exception:
            pass
    
    async def _start_workflow(self):
        """Start the research workflow."""
        config = app.storage.user.get("research_config", {})
        domain = config.get("domain", "遥感建筑物提取")
        max_iterations = config.get("max_iterations", 10)
        score_threshold = config.get("score_threshold", 4.0)
        
        if self.runner.start(domain, max_iterations, score_threshold):
            self._log(f"工作流已启动: {domain}")
            self._update_button_states()
        else:
            ui.notify("工作流已在运行中", type="warning")
    
    async def _start_init(self):
        """Start knowledge base initialization."""
        if self.runner.start_init(limit=50):
            self._log("知识库初始化已启动")
            self._update_button_states()
        else:
            ui.notify("初始化已在运行中", type="warning")
    
    async def _resume_from_checkpoint(self):
        """Resume workflow from a checkpoint."""
        checkpoint_id = app.storage.user.get("resume_checkpoint")
        if not checkpoint_id:
            ui.notify("未指定要恢复的检查点", type="warning")
            return
        
        try:
            from fars.pipeline.checkpoint_manager import CheckpointManager
            from fars.pipeline.orchestrator import ResearchOrchestrator
            
            checkpoint_mgr = CheckpointManager()
            state = checkpoint_mgr.load(checkpoint_id)
            
            self._log(f"从检查点恢复: {checkpoint_id}")
            
            orchestrator = ResearchOrchestrator()
            result = orchestrator.resume_from_state(state)
            
            if result:
                self._log(f"恢复完成，输出目录: {result.get('output_dir')}")
                ui.notify("工作流恢复完成", type="positive")
            
        except Exception as e:
            self._log(f"恢复失败: {e}")
            ui.notify(f"恢复失败: {e}", type="negative")
    
    async def _pause_workflow(self):
        """Pause the workflow."""
        self.runner.pause()
        self._update_button_states()
    
    async def _resume_workflow(self):
        """Resume paused workflow."""
        self.runner.resume()
        self._update_button_states()
    
    async def _cancel_workflow(self):
        """Cancel the workflow."""
        self.runner.cancel()
        self._update_button_states()
    
    def _clear_logs(self):
        """Clear the log area."""
        if self.log_area:
            self.log_area.clear()
    
    def _log(self, message: str):
        """Add a log message."""
        if self.log_area:
            self.log_area.push(message)
    
    def _on_progress_update(self, progress: ProgressInfo):
        """Callback for progress updates from runner."""
        pass
    
    def _infer_phase_from_runner(self) -> WorkflowPhase:
        """根据 runner 的进度信息推断实际工作流阶段。"""
        progress = self.runner.progress
        
        # 如果工作流已完成或出错，返回对应状态
        if progress.status == WorkflowStatus.COMPLETED:
            return WorkflowPhase.COMPLETED
        if progress.status == WorkflowStatus.ERROR:
            return WorkflowPhase.ERROR
        if progress.status == WorkflowStatus.CANCELLED:
            return WorkflowPhase.CANCELLED
        
        # 基于迭代历史和当前状态推断阶段
        # 如果有迭代历史，说明阶段一至少已开始或已完成
        has_iterations = len(progress.iteration_history) > 0 or progress.iteration > 0
        
        # 根据 current_step 或日志内容推断阶段
        current_step = progress.current_step or ""
        step_lower = current_step.lower()
        
        # 阶段四关键词
        if any(kw in step_lower for kw in ["论文", "写作", "paper", "writing", "section", "polish", "evaluate"]):
            return WorkflowPhase.PHASE4_WRITING
        
        # 阶段三关键词
        if any(kw in step_lower for kw in ["实验", "experiment", "user", "等待用户", "parse result"]):
            return WorkflowPhase.PHASE3_USER_EXPERIMENT
        
        # 阶段二关键词
        if any(kw in step_lower for kw in ["规划", "plan", "proposal", "scaffold", "脚手架", "方案"]):
            return WorkflowPhase.PHASE2_PLANNING
        
        # 阶段一关键词
        if any(kw in step_lower for kw in ["构思", "ideation", "idea", "painpoint", "novelty", "review", "feasibility"]):
            return WorkflowPhase.PHASE1_IDEATION
        
        # 如果有迭代历史但没有明确阶段信息，默认阶段一
        if has_iterations:
            return WorkflowPhase.PHASE1_IDEATION
        
        # 默认返回 runner 报告的 phase
        return progress.phase
    
    def _update_ui(self):
        """Periodic UI update."""
        progress = self.runner.progress
        
        # Update status
        status_map = {
            WorkflowStatus.IDLE: ("空闲", "grey"),
            WorkflowStatus.RUNNING: ("运行中", "blue"),
            WorkflowStatus.PAUSED: ("已暂停", "orange"),
            WorkflowStatus.COMPLETED: ("已完成", "green"),
            WorkflowStatus.ERROR: ("错误", "red"),
            WorkflowStatus.CANCELLED: ("已取消", "grey"),
        }
        status_text, status_color = status_map.get(progress.status, ("未知", "grey"))
        
        if self.status_label:
            self.status_label.text = f"状态: {status_text}"
        if self.status_badge:
            self.status_badge.text = status_text
            self.status_badge.props(f"color={status_color}")
        
        # Update step
        if hasattr(self, "step_label") and self.step_label:
            self.step_label.text = progress.current_step or "等待中..."
        
        # Update progress bar with animation
        if self.progress_bar:
            self.progress_bar.value = progress.progress_percent / 100.0
        
        # Update iteration label
        if hasattr(self, "iteration_label"):
            self.iteration_label.text = f"迭代: {progress.iteration} / {progress.max_iterations}"
        
        # Update phase highlighting with animation
        # 使用推断的阶段而不是 runner 报告的阶段
        inferred_phase = self._infer_phase_from_runner()
        
        phase_map = {
            WorkflowPhase.PHASE1_IDEATION: "phase1",
            WorkflowPhase.PHASE2_PLANNING: "phase2",
            WorkflowPhase.PHASE3_USER_EXPERIMENT: "phase3",
            WorkflowPhase.PHASE4_WRITING: "phase4",
        }
        phase_name_map = {
            WorkflowPhase.PHASE1_IDEATION: "创意构思",
            WorkflowPhase.PHASE2_PLANNING: "实验规划",
            WorkflowPhase.PHASE3_USER_EXPERIMENT: "用户实验",
            WorkflowPhase.PHASE4_WRITING: "论文写作",
        }
        current_phase = phase_map.get(inferred_phase)
        
        # 确定已完成的阶段
        completed_phases = set()
        if inferred_phase in [WorkflowPhase.PHASE2_PLANNING, WorkflowPhase.PHASE3_USER_EXPERIMENT, 
                              WorkflowPhase.PHASE4_WRITING, WorkflowPhase.COMPLETED]:
            completed_phases.add("phase1")
        if inferred_phase in [WorkflowPhase.PHASE3_USER_EXPERIMENT, WorkflowPhase.PHASE4_WRITING, 
                              WorkflowPhase.COMPLETED]:
            completed_phases.add("phase2")
        if inferred_phase in [WorkflowPhase.PHASE4_WRITING, WorkflowPhase.COMPLETED]:
            completed_phases.add("phase3")
        if inferred_phase == WorkflowPhase.COMPLETED:
            completed_phases.add("phase4")
        
        for phase_id, card in self.phase_labels.items():
            if phase_id == current_phase:
                # 当前阶段 - 蓝色高亮
                card.classes(remove="bg-white border-gray-200 bg-green-50 border-green-300", 
                           add="bg-blue-50 border-blue-400 border-2")
            elif phase_id in completed_phases:
                # 已完成的阶段 - 绿色标记
                card.classes(remove="bg-white border-gray-200 bg-blue-50 border-blue-400 border-2", 
                           add="bg-green-50 border-green-300")
            else:
                # 未开始的阶段 - 默认样式
                card.classes(remove="bg-blue-50 border-blue-400 border-2 bg-green-50 border-green-300", 
                           add="bg-white border-gray-200")
        
        # Update phase detail label
        if hasattr(self, "phase_detail_label"):
            self.phase_detail_label.text = phase_name_map.get(progress.phase, "-")
        
        # Update iteration timeline
        self._update_iteration_timeline(progress)
        
        # Update current iteration details
        if progress.current_idea:
            idea_title = progress.current_idea.get("title", "-")
            if len(idea_title) > 30:
                idea_title = idea_title[:30] + "..."
            self.idea_label.text = idea_title
        
        if progress.current_review:
            score = progress.current_review.get("score", "-")
            decision = progress.current_review.get("decision", "-")
            self.score_label.text = f"{score}" if score != "-" else "-"
            
            decision_map = {"accept": "接受", "reject": "拒绝", "revise": "修改"}
            self.decision_label.text = decision_map.get(decision, decision)
            
            # Color coding for decision
            if decision == "accept":
                self.decision_label.classes(remove="text-red-500 text-gray-500", add="text-green-500")
            elif decision == "reject":
                self.decision_label.classes(remove="text-green-500 text-gray-500", add="text-red-500")
            else:
                self.decision_label.classes(remove="text-green-500 text-red-500", add="text-gray-500")
        
        # Update logs
        for log in progress.logs[-10:]:
            if log not in getattr(self, "_shown_logs", set()):
                self._log(log)
                if not hasattr(self, "_shown_logs"):
                    self._shown_logs = set()
                self._shown_logs.add(log)
        
        # Update button states
        self._update_button_states()
    
    def _update_iteration_timeline(self, progress: ProgressInfo):
        """Update the iteration timeline visualization."""
        if not self.timeline_container:
            return
        
        # Hide empty label if we have iterations
        if progress.iteration_history or progress.status != WorkflowStatus.IDLE:
            if hasattr(self, "empty_timeline_label") and self.empty_timeline_label:
                self.empty_timeline_label.visible = False
        
        # Clear and rebuild timeline
        self.timeline_container.clear()
        
        with self.timeline_container:
            for iter_info in progress.iteration_history:
                self._create_iteration_card(iter_info, is_current=False)
            
            # Add current running iteration if any
            if progress.status == WorkflowStatus.RUNNING and progress.iteration > 0:
                # Check if current iteration already in history
                current_in_history = any(
                    i["index"] == progress.iteration for i in progress.iteration_history
                )
                if not current_in_history:
                    self._create_iteration_card({
                        "index": progress.iteration,
                        "idea_title": progress.current_idea.get("title", "生成中...") if progress.current_idea else "生成中...",
                        "score": 0,
                        "decision": "pending",
                        "status": "running"
                    }, is_current=True)
    
    def _create_iteration_card(self, iter_info: dict, is_current: bool = False):
        """Create a single iteration card for the timeline."""
        index = iter_info.get("index", 0)
        idea_title = iter_info.get("idea_title", "-")
        score = iter_info.get("score", 0)
        decision = iter_info.get("decision", "pending")
        status = iter_info.get("status", "completed")
        
        # Truncate title
        if len(idea_title) > 20:
            idea_title = idea_title[:20] + "..."
        
        # Determine card style based on status
        if is_current or status == "running":
            card_classes = "p-2 min-w-32 bg-blue-50 border-2 border-blue-400 rounded-lg animate-pulse"
            icon_name = "sync"
            icon_color = "text-blue-500"
        elif decision == "accept":
            card_classes = "p-2 min-w-32 bg-green-50 border border-green-300 rounded-lg"
            icon_name = "check_circle"
            icon_color = "text-green-500"
        elif decision == "reject":
            card_classes = "p-2 min-w-32 bg-red-50 border border-red-300 rounded-lg"
            icon_name = "cancel"
            icon_color = "text-red-500"
        else:
            card_classes = "p-2 min-w-32 bg-gray-50 border border-gray-300 rounded-lg"
            icon_name = "help"
            icon_color = "text-gray-500"
        
        with ui.card().classes(card_classes):
            with ui.row().classes("items-center gap-1"):
                ui.icon(icon_name, size="sm").classes(icon_color)
                ui.label(f"#{index}").classes("text-xs font-bold")
            
            ui.label(idea_title).classes("text-xs truncate mt-1")
            
            if score > 0:
                with ui.row().classes("items-center gap-1 mt-1"):
                    ui.icon("star", size="xs").classes("text-yellow-500")
                    ui.label(f"{score:.1f}").classes("text-xs")
    
    def _update_button_states(self):
        """Update control button states based on workflow status."""
        status = self.runner.progress.status
        is_running = status == WorkflowStatus.RUNNING
        is_paused = status == WorkflowStatus.PAUSED
        is_completed = status == WorkflowStatus.COMPLETED
        is_active = is_running or is_paused
        
        if hasattr(self, "pause_btn"):
            self.pause_btn.set_enabled(is_running)
        if hasattr(self, "resume_btn"):
            self.resume_btn.set_enabled(is_paused)
        if hasattr(self, "cancel_btn"):
            self.cancel_btn.set_enabled(is_active)
        if hasattr(self, "view_results_btn"):
            self.view_results_btn.set_enabled(is_completed)
