"""Progress page component for IdeaSpark GUI - Workflow execution monitoring."""

import asyncio
import csv
import io
import logging
from typing import Optional
from urllib.parse import parse_qs

from nicegui import app, ui

logger = logging.getLogger(__name__)

from ideaspark.gui.state import (
    GUIWorkflowRunner,
    ProgressInfo,
    WorkflowPhase,
    WorkflowStatus,
    get_workflow_runner,
)
from ideaspark.gui.design_system import DesignSystem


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
        self.card_view_container: Optional[ui.scroll_area] = None
        self.table_view_container: Optional[ui.column] = None
        self.current_view: str = "card"  # "card" or "table"
        self._completion_notified: bool = False
        self._error_shown: bool = False
        self._action_checked: bool = False
        
        self._build_ui()
        
        # Set up progress callback
        self.runner.add_progress_callback(self._on_progress_update)
        
        # Start periodic UI update
        self._timer = ui.timer(1.0, self._update_ui)
        
        # Check action after a short delay to ensure UI is ready
        ui.timer(0.1, self._check_action, once=True)
    
    def _build_ui(self):
        """Build the progress page UI with responsive design."""
        # Loading overlay - shown during initialization
        self.loading_container = ui.column().classes("items-center justify-center w-full py-8")
        with self.loading_container:
            ui.spinner("dots", size="xl")
            ui.label("正在初始化工作流...").classes("text-gray-500 mt-4")
        
        # Idle state container - shown when no workflow is running
        self.idle_container = ui.column().classes("items-center justify-center w-full py-16")
        self.idle_container.set_visibility(False)
        with self.idle_container:
            ui.icon("hourglass_empty", size="xl").classes("text-gray-300")
            ui.label("暂无运行中的工作流").classes("text-xl font-medium text-gray-500 mt-4")
            ui.label("请前往首页配置研究参数并启动工作流").classes("text-sm text-gray-400 mt-2")
            ui.button(
                "前往首页",
                icon="home",
                on_click=lambda: ui.navigate.to("/")
            ).props("unelevated color=primary").classes("mt-6")
        
        # Main progress content - hidden until workflow starts
        self.main_content = ui.column().classes("w-full gap-4")
        self.main_content.set_visibility(False)
        
        with self.main_content:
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
        
        # Error dialog (pre-built, opened on demand)
        self._build_error_dialog()
    
    def _build_header_section(self):
        """Build compact header with status and progress."""
        with ui.card().classes("w-full shadow-md border border-gray-200"):
            with ui.card_section().classes("w-full p-4"):
                with ui.row().classes("items-center justify-between w-full flex-wrap gap-4"):
                    # Left: Title and status
                    with ui.column().classes("gap-1 flex-1 min-w-0"):
                        with ui.row().classes("items-center gap-3"):
                            ui.label("工作流执行").classes("text-xl font-bold")
                            self.status_badge = ui.badge("空闲").props("color=grey")
                        self.step_label = ui.label("等待开始...").classes("text-sm text-gray-500 truncate")
                    
                    # Right: Progress info
                    with ui.column().classes("items-end gap-1"):
                        self.iteration_label = ui.label("迭代: 0 / 10").classes("text-base font-medium")
                        self.status_label = ui.label("状态: 就绪").classes("text-sm text-gray-600")
                
                # Progress bar
                self.progress_bar = ui.linear_progress(value=0, show_value=False).classes("mt-3")
    
    def _build_phase_section(self):
        """Build compact phase visualization."""
        with ui.card().classes("w-full shadow-md border border-gray-200"):
            with ui.card_section().classes("w-full p-4"):
                ui.label("工作流阶段").classes("text-base font-bold mb-3")
                
                phases = [
                    ("phase1", "创意构思", "lightbulb", "#fbbf24"),
                    ("phase2", "实验规划", "science", "#60a5fa"),
                ]
                
                with ui.row().classes("gap-2 w-full justify-between flex-wrap"):
                    for phase_id, phase_name, icon, color in phases:
                        with ui.card().classes("flex-1 min-w-[120px] p-3 text-center transition-all duration-300 border border-gray-200 rounded-lg hover:shadow-sm") as card:
                            self.phase_labels[phase_id] = card
                            with ui.row().classes("items-center justify-center gap-2"):
                                ui.icon(icon, size="sm").classes(f"text-gray-400")
                                ui.label(phase_name).classes("text-sm font-medium")
    
    def _build_iteration_timeline(self):
        """Build iteration timeline with visual cards and table view."""
        with ui.card().classes("w-full shadow-md border border-gray-200"):
            with ui.card_section().classes("w-full p-4"):
                with ui.row().classes("items-center justify-between mb-3 flex-wrap gap-2"):
                    with ui.row().classes("items-center gap-3"):
                        ui.label("迭代历程").classes("text-base font-bold")
                        ui.label().bind_text_from(
                            self.runner.progress, "iteration",
                            backward=lambda x: f"第 {x} 轮"
                        ).classes("text-sm text-gray-500")
                    
                    # View toggle buttons
                    with ui.button_group().classes("ml-auto"):
                        self.card_view_btn = ui.button(
                            icon="view_module",
                            on_click=lambda: self._show_view("card")
                        ).props("flat dense").tooltip("卡片视图")
                        self.table_view_btn = ui.button(
                            icon="table_rows",
                            on_click=lambda: self._show_view("table")
                        ).props("flat dense").tooltip("表格视图")
                
                # Card view container (scrollable horizontal)
                self.card_view_container = ui.scroll_area().classes("w-full h-64")
                with self.card_view_container:
                    self.timeline_container = ui.row().classes("gap-3 w-full")
                    
                    # Placeholder for empty state
                    self.empty_timeline_label = ui.label("暂无迭代记录，等待工作流启动...").classes(
                        "text-gray-400 text-sm w-full text-center py-8"
                    )
                
                # Table view container (hidden by default)
                self.table_view_container = ui.column().classes("w-full hidden")
                with self.table_view_container:
                    self.table_placeholder = ui.label("点击表格视图按钮查看数据").classes(
                        "text-gray-400 text-sm w-full text-center py-8"
                    )
    
    def _build_current_iteration(self):
        """Build current iteration details section."""
        with ui.card().classes("w-full shadow-md border border-gray-200"):
            with ui.card_section().classes("w-full p-4"):
                ui.label("当前迭代详情").classes("text-base font-bold mb-3")
                
                # Flex layout: title takes remaining space, metadata fields are compact
                with ui.row().classes("w-full gap-4 items-start flex-wrap"):
                    # Idea title - flex-1 takes all available space; min-w-0 enables line-clamp
                    with ui.column().classes("gap-1 flex-1 min-w-0"):
                        ui.label("想法标题").classes("text-xs text-gray-500")
                        self.idea_label = ui.label("-").classes("text-sm font-medium line-clamp-2")
                    
                    # Score - flex-none with fixed width, compact
                    with ui.column().classes("gap-1 flex-none w-20 text-center"):
                        ui.label("评分").classes("text-xs text-gray-500")
                        self.score_label = ui.label("-").classes("text-sm font-semibold")
                    
                    # Decision - flex-none with fixed width, use badge for visual emphasis
                    with ui.column().classes("gap-1 flex-none w-20 items-center"):
                        ui.label("决策").classes("text-xs text-gray-500")
                        self.decision_label = ui.label("-").classes("text-sm font-medium px-2 py-0.5 rounded-full text-center")
                    
                    # Phase - flex-none with fixed width
                    with ui.column().classes("gap-1 flex-none w-24 text-center"):
                        ui.label("当前阶段").classes("text-xs text-gray-500")
                        self.phase_detail_label = ui.label("-").classes("text-sm font-medium")
    

    
    def _build_log_section(self):
        """Build log output section."""
        with ui.card().classes("w-full shadow-md border border-gray-200"):
            with ui.card_section().classes("w-full p-4"):
                with ui.row().classes("items-center justify-between mb-3 flex-wrap gap-2"):
                    ui.label("运行日志").classes("text-base font-bold")
                    ui.button(
                        icon="clear_all",
                        on_click=self._clear_logs
                    ).props("flat dense size=sm").tooltip("清空日志")
                
                self.log_area = ui.log(max_lines=100).classes("w-full h-64 bg-gray-900 text-green-400 font-mono text-xs rounded-lg")
    
    def _build_control_section(self):
        """Build control buttons section."""
        with ui.row().classes("gap-3 justify-center w-full flex-wrap mt-2"):
            self.pause_btn = ui.button(
                "暂停",
                icon="pause",
                on_click=self._pause_workflow
            ).props("color=orange unelevated").classes("transition-all duration-200 hover:shadow-md active:scale-95")
            self.pause_btn.set_enabled(False)
            
            self.resume_btn = ui.button(
                "继续",
                icon="play_arrow",
                on_click=self._resume_workflow
            ).props("color=green unelevated").classes("transition-all duration-200 hover:shadow-md active:scale-95")
            self.resume_btn.set_enabled(False)
            
            self.cancel_btn = ui.button(
                "取消",
                icon="stop",
                on_click=self._cancel_workflow
            ).props("color=red unelevated").classes("transition-all duration-200 hover:shadow-md active:scale-95")
            self.cancel_btn.set_enabled(False)
            
            self.view_results_btn = ui.button(
                "查看结果",
                icon="description",
                on_click=lambda: ui.navigate.to("/results")
            ).props("outline").classes("transition-all duration-200 hover:shadow-sm active:scale-95")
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
                elif action == "update_knowledge":
                    ui.timer(0.1, lambda: self._start_update_knowledge(), once=True)
                elif action == "resume":
                    ui.timer(0.1, lambda: self._resume_from_checkpoint(), once=True)
            else:
                # No action found - if workflow is idle, show idle state immediately
                if self.runner.progress.status == WorkflowStatus.IDLE:
                    self._show_idle_state()
        except Exception:
            pass
        finally:
            self._action_checked = True
    
    async def _start_workflow(self):
        """Start the research workflow."""
        config = app.storage.user.get("research_config", {})
        logger.debug(f"research_config: {config}")
        domain = config.get("domain", "")
        if not domain:
            ui.notify("未找到研究方向，请返回首页重新输入", type="negative")
            return
        max_iterations = config.get("max_iterations", 10)
        score_threshold = config.get("score_threshold", 4.0)
        
        await asyncio.sleep(0.5)  # Small delay for better user experience
        started = self.runner.start(domain, max_iterations, score_threshold)
        if started:
            self._log(f"工作流已启动: {domain}")
            ui.notify(f"工作流已启动: {domain}", type="positive")
            self._update_button_states()
        else:
            progress = self.runner.progress
            # 如果是错误状态，提示具体错误
            if progress.status == WorkflowStatus.ERROR and progress.error_message:
                ui.notify(progress.error_message, type="negative")
                self._show_error_dialog(progress.error_message)
            else:
                ui.notify("工作流已在运行中", type="warning")
    
    async def _start_update_knowledge(self):
        """Start survey-driven knowledge base update."""
        await asyncio.sleep(0.5)
        if self.runner.start_update_knowledge(limit=10):
            self._log("综述驱动知识库更新已启动")
            ui.notify("知识库更新已启动", type="positive")
            self._update_button_states()
        else:
            ui.notify("更新已在运行中", type="warning")
    
    async def _resume_from_checkpoint(self):
        """Resume workflow from a checkpoint."""
        checkpoint_id = app.storage.user.get("resume_checkpoint")
        if not checkpoint_id:
            ui.notify("未指定要恢复的检查点", type="warning")
            return
        
        try:
            from ideaspark.pipeline.checkpoint_manager import CheckpointManager
            from ideaspark.pipeline.orchestrator import ResearchOrchestrator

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
    
    def _build_error_dialog(self):
        """Pre-build error dialog for workflow failures."""
        self._error_dialog = ui.dialog()
        self._error_card = None
    
    def _show_error_dialog(self, error_message: str):
        """Show the error dialog with the given message."""
        with ui.dialog() as dialog, ui.card().classes("w-96"):
            ui.label("工作流执行出错").classes("text-xl font-bold text-red-600")
            ui.label(error_message).classes("text-gray-700 my-4")
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("查看日志", on_click=lambda: dialog.close()).props("flat")
                ui.button("返回首页", on_click=lambda: ui.navigate.to("/")).props("outline")
                ui.button("重试", on_click=lambda: self._retry_workflow(dialog)).props("color=primary")
        dialog.open()
    
    async def _retry_workflow(self, dialog):
        """Retry the workflow after an error."""
        dialog.close()
        self._error_shown = False
        self._completion_notified = False
        await self._start_workflow()
    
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
    
    def _show_idle_state(self):
        """Show the idle state when no workflow is running."""
        self.loading_container.set_visibility(False)
        self.idle_container.set_visibility(True)
        self.main_content.set_visibility(False)
    
    def _update_ui(self):
        """Periodic UI update."""
        progress = self.runner.progress
        
        # Toggle loading/main content visibility
        is_active = progress.status not in (WorkflowStatus.IDLE,)
        if is_active:
            if self.loading_container.visible or self.idle_container.visible:
                self.loading_container.set_visibility(False)
                self.idle_container.set_visibility(False)
                self.main_content.set_visibility(True)
        
        # Detect completion
        if progress.status == WorkflowStatus.COMPLETED and not self._completion_notified:
            self._completion_notified = True
            ui.notify("研究工作流已完成！", type="positive", position="top")
        
        # Detect error (show dialog only once)
        if progress.status == WorkflowStatus.ERROR and not self._error_shown:
            self._error_shown = True
            error_msg = (
                progress.error_message  # 优先用后端提供的错误信息
                or progress.current_step
                or "未知错误"
            )
            self._show_error_dialog(error_msg)
        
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
        }
        phase_name_map = {
            WorkflowPhase.PHASE1_IDEATION: "创意构思",
            WorkflowPhase.PHASE2_PLANNING: "实验规划",
        }
        current_phase = phase_map.get(inferred_phase)
        
        # 确定已完成的阶段
        completed_phases = set()
        if inferred_phase in [WorkflowPhase.PHASE2_PLANNING, WorkflowPhase.COMPLETED]:
            completed_phases.add("phase1")
        if inferred_phase == WorkflowPhase.COMPLETED:
            completed_phases.add("phase2")
        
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
            # Let CSS line-clamp-2 handle overflow; no manual truncation needed
            self.idea_label.text = idea_title
        
        if progress.current_review:
            score = progress.current_review.get("score", "-")
            decision = progress.current_review.get("decision", "-")
            self.score_label.text = f"{score}" if score != "-" else "-"
            
            decision_map = {"accept": "接受", "reject": "拒绝", "revise": "修改"}
            self.decision_label.text = decision_map.get(decision, decision)
            
            # Color coding for decision - pill badge style with background
            if decision == "accept":
                self.decision_label.classes(remove="text-red-500 text-gray-500 bg-red-50 bg-gray-100", add="text-green-700 bg-green-100")
            elif decision == "reject":
                self.decision_label.classes(remove="text-green-500 text-gray-500 bg-green-100 bg-gray-100", add="text-red-600 bg-red-50")
            else:
                self.decision_label.classes(remove="text-green-500 text-red-500 bg-green-100 bg-red-50", add="text-gray-500 bg-gray-100")
        
        # Update logs
        for log in progress.logs[-10:]:
            if log not in getattr(self, "_shown_logs", set()):
                self._log(log)
                if not hasattr(self, "_shown_logs"):
                    self._shown_logs = set()
                self._shown_logs.add(log)
        
        # Update button states
        self._update_button_states()
    
    def _show_view(self, view_type: str):
        """Switch between card and table view."""
        self.current_view = view_type
        
        if view_type == "card":
            self.card_view_container.set_visibility(True)
            self.table_view_container.set_visibility(False)
            # Update button styles
            self.card_view_btn.props("color=primary")
            self.table_view_btn.props("color=default")
        else:
            self.card_view_container.set_visibility(False)
            self.table_view_container.set_visibility(True)
            # Update button styles
            self.card_view_btn.props("color=default")
            self.table_view_btn.props("color=primary")
            # Update table content
            self._update_table_view()
    
    def _update_table_view(self):
        """Update the table view with iteration history data."""
        if not self.table_view_container:
            return
        
        progress = self.runner.progress
        
        # Clear existing content
        self.table_view_container.clear()
        
        with self.table_view_container:
            # Check if we have data
            if not progress.iteration_history and progress.status == WorkflowStatus.IDLE:
                ui.label("暂无迭代记录，等待工作流启动...").classes(
                    "text-gray-400 text-sm w-full text-center py-8"
                )
                return
            
            # Prepare table columns
            columns = [
                {"name": "index", "label": "#", "field": "index", "align": "center", "sortable": True},
                {"name": "painpoint", "label": "痛点", "field": "painpoint", "align": "left"},
                {"name": "idea", "label": "想法", "field": "idea_title", "align": "left"},
                {"name": "score", "label": "评分", "field": "score", "align": "center", "sortable": True},
                {"name": "feasibility", "label": "可行性", "field": "feasibility_score", "align": "center", "sortable": True},
                {"name": "decision", "label": "决策", "field": "decision", "align": "center"},
            ]
            
            # Prepare table rows
            rows = []
            for iter_info in progress.iteration_history:
                # Get painpoint description
                painpoint = iter_info.get("painpoint") or "-"
                if isinstance(painpoint, dict):
                    painpoint = painpoint.get("description") or "-"
                
                idea_title_raw = iter_info.get("idea_title") or "N/A"
                score_val = iter_info.get("score")
                feasibility_val = iter_info.get("feasibility_score")
                
                row = {
                    "index": iter_info.get("index", 0),
                    "painpoint": str(painpoint)[:30] + "..." if len(str(painpoint)) > 30 else str(painpoint),
                    "idea_title": idea_title_raw[:40] + "..." if len(idea_title_raw) > 40 else idea_title_raw,
                    "score": f"{score_val:.1f}" if score_val else "--",
                    "feasibility_score": f"{feasibility_val:.1f}" if feasibility_val else "--",
                    "decision": iter_info.get("decision") or "未知",
                }
                rows.append(row)
            
            # Add current running iteration if any
            if progress.status == WorkflowStatus.RUNNING and progress.iteration > 0:
                current_in_history = any(
                    i["index"] == progress.iteration for i in progress.iteration_history
                )
                if not current_in_history:
                    rows.append({
                        "index": progress.iteration,
                        "painpoint": "-",
                        "idea_title": progress.current_idea.get("title", "生成中...") if progress.current_idea else "生成中...",
                        "score": "-",
                        "feasibility_score": "-",
                        "decision": "running",
                    })
            
            # Create table with row styling
            table = ui.table(
                columns=columns,
                rows=rows,
                row_key="index"
            ).classes("w-full")
            
            # Apply row styling based on decision
            table.props("dense")
            
            # Add CSV export button
            with ui.row().classes("w-full justify-end mt-3"):
                ui.button(
                    "导出 CSV",
                    icon="download",
                    on_click=lambda: self._export_csv(rows)
                ).props("flat dense").classes("text-primary")
    
    async def _export_csv(self, rows: list):
        """Export iteration history to CSV file (with save dialog)."""
        try:
            output = io.StringIO()
            writer = csv.writer(output)
            
            # Write header
            writer.writerow(["#", "痛点", "想法", "评分", "可行性", "决策"])
            
            # Write data
            for row in rows:
                writer.writerow([
                    row["index"],
                    row["painpoint"],
                    row["idea_title"],
                    row["score"],
                    row["feasibility_score"],
                    row["decision"],
                ])
            
            csv_bytes = output.getvalue().encode("utf-8-sig")
            output.close()
            
            default_name = "iteration_history.csv"

            # 使用 tkinter 弹出“另存为”对话框（避免 pywebview 多进程 pickle 问题）
            def _ask_save_path() -> str:
                try:
                    import tkinter as tk
                    from tkinter import filedialog
                    root = tk.Tk()
                    root.withdraw()
                    root.attributes("-topmost", True)
                    path = filedialog.asksaveasfilename(
                        title="导出 CSV",
                        initialfile=default_name,
                        defaultextension=".csv",
                        filetypes=[("CSV", "*.csv"), ("所有文件", "*.*")],
                    )
                    root.destroy()
                    return path or ""
                except Exception:
                    return ""

            import asyncio
            path = await asyncio.to_thread(_ask_save_path)

            if not path:
                ui.notify("已取消导出", type="info")
                return

            try:
                from pathlib import Path as _Path
                _Path(path).write_bytes(csv_bytes)
                ui.notify(f"已保存到: {path}", type="positive")
            except Exception as e:
                logger.error(f"Write CSV failed: {e}")
                # 写入失败时回退到浏览器下载
                ui.download(csv_bytes, default_name)
                ui.notify("文件写入失败，已触发浏览器下载", type="warning")
        except Exception as e:
            ui.notify(f"导出失败: {e}", type="negative")
    
    def _update_iteration_timeline(self, progress: ProgressInfo):
        """Update the iteration timeline visualization."""
        if not self.timeline_container:
            return
        
        # Hide empty label if we have iterations
        if progress.iteration_history or progress.status != WorkflowStatus.IDLE:
            if hasattr(self, "empty_timeline_label") and self.empty_timeline_label:
                self.empty_timeline_label.visible = False
        
        # Clear and rebuild timeline (card view)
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
        
        # Update table view if it's currently visible
        if self.current_view == "table" and self.table_view_container:
            self._update_table_view()
    
    def _create_iteration_card(self, iter_info: dict, is_current: bool = False):
        """Create a single iteration card with expandable details."""
        index = iter_info.get("index", 0)
        idea_title = iter_info.get("idea_title") or "N/A"
        score = iter_info.get("score") or 0
        decision = iter_info.get("decision") or "未知"
        status = iter_info.get("status") or "completed"
        
        # Extended data with fallback
        hypothesis = iter_info.get("idea_hypothesis") or ""
        key_components = iter_info.get("idea_key_components") or []
        painpoint = iter_info.get("painpoint") or "N/A"
        novelty_score = iter_info.get("novelty_score") or 0.0
        review_comments = iter_info.get("review_comments") or ""
        review_strengths = iter_info.get("review_strengths") or []
        review_weaknesses = iter_info.get("review_weaknesses") or []
        review_suggestions = iter_info.get("review_suggestions") or []
        feasibility_score = iter_info.get("feasibility_score") or 0.0
        feasibility_analysis = iter_info.get("feasibility_analysis") or ""
        decision_reasons = iter_info.get("decision_reasons") or []
        
        # Display title (CSS line-clamp handles overflow)
        display_title = idea_title
        
        # Determine card style based on status
        if is_current or status == "running":
            card_classes = "p-3 min-w-44 max-w-72 bg-blue-50 border border-blue-300 rounded-lg shadow-sm border-l-4 border-l-blue-500"
            icon_name = "sync"
            icon_color = "text-blue-500"
        elif decision == "accept":
            card_classes = "p-3 min-w-44 max-w-72 bg-green-50 border border-green-300 rounded-lg shadow-sm border-l-4 border-l-green-500"
            icon_name = "check_circle"
            icon_color = "text-green-500"
        elif decision == "reject":
            card_classes = "p-3 min-w-44 max-w-72 bg-red-50 border border-red-300 rounded-lg shadow-sm border-l-4 border-l-red-500"
            icon_name = "cancel"
            icon_color = "text-red-500"
        else:
            card_classes = "p-3 min-w-44 max-w-72 bg-gray-50 border border-gray-300 rounded-lg shadow-sm border-l-4 border-l-gray-400"
            icon_name = "help"
            icon_color = "text-gray-500"
        
        with ui.card().classes(card_classes):
            # Header row
            with ui.row().classes("items-center gap-2"):
                ui.icon(icon_name, size="sm").classes(icon_color)
                ui.label(f"#{index}").classes("text-xs font-bold")
            
            ui.label(display_title).classes("text-xs line-clamp-2 mt-2")
            
            # Score row
            if score > 0:
                with ui.row().classes("items-center gap-1 mt-2"):
                    ui.icon("star", size="xs").classes("text-yellow-500")
                    ui.label(f"{score:.1f}").classes("text-xs font-medium")
                    if novelty_score > 0:
                        ui.label(f"新颖: {novelty_score:.1f}").classes("text-xs text-purple-500 ml-1")
                    if feasibility_score > 0:
                        ui.label(f"可行: {feasibility_score:.1f}").classes("text-xs text-blue-500 ml-1")
            
            # Expandable details (only if we have extended data and not running)
            has_details = any([hypothesis, review_comments, review_strengths, 
                              review_weaknesses, review_suggestions, decision_reasons,
                              key_components, painpoint, feasibility_analysis])
            
            if has_details and status != "running":
                with ui.expansion("详情", icon="info").classes("w-full mt-2 text-xs"):
                    # Hypothesis
                    if hypothesis:
                        ui.label("假设").classes("text-xs font-bold text-gray-600 mt-1")
                        ui.label(hypothesis[:200] + ("..." if len(hypothesis) > 200 else "")).classes("text-xs text-gray-500")
                    
                    # Key components
                    if key_components:
                        ui.label("关键组件").classes("text-xs font-bold text-gray-600 mt-1")
                        for comp in key_components[:5]:
                            comp_text = comp if isinstance(comp, str) else str(comp)
                            ui.label(f"• {comp_text[:80]}").classes("text-xs text-gray-500")
                    
                    # Review strengths
                    if review_strengths:
                        ui.label("优势").classes("text-xs font-bold text-green-600 mt-1")
                        for s in review_strengths[:3]:
                            s_text = s if isinstance(s, str) else str(s)
                            ui.label(f"✓ {s_text[:100]}").classes("text-xs text-green-500")
                    
                    # Review weaknesses
                    if review_weaknesses:
                        ui.label("劣势").classes("text-xs font-bold text-red-600 mt-1")
                        for w in review_weaknesses[:3]:
                            w_text = w if isinstance(w, str) else str(w)
                            ui.label(f"✗ {w_text[:100]}").classes("text-xs text-red-500")
                    
                    # Review suggestions
                    if review_suggestions:
                        ui.label("建议").classes("text-xs font-bold text-blue-600 mt-1")
                        for sg in review_suggestions[:3]:
                            sg_text = sg if isinstance(sg, str) else str(sg)
                            ui.label(f"→ {sg_text[:100]}").classes("text-xs text-blue-500")
                    
                    # Decision reasons
                    if decision_reasons:
                        ui.label("决策原因").classes("text-xs font-bold text-gray-600 mt-1")
                        for r in decision_reasons[:3]:
                            r_text = r if isinstance(r, str) else str(r)
                            ui.label(f"• {r_text[:100]}").classes("text-xs text-gray-500")
    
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
