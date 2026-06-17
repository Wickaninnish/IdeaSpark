"""Progress page component for IdeaSpark GUI - Workflow execution monitoring."""

import asyncio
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
        self.verification_card: Optional[ui.card] = None
        self._completion_notified: bool = False
        self._error_shown: bool = False
        self._action_checked: bool = False
        self._client_alive: bool = True  # 客户端存活标记
        self._timer: Optional[ui.timer] = None
        
        self._build_ui()
        
        # Set up progress callback
        self.runner.add_progress_callback(self._on_progress_update)
        
        # Start periodic UI update
        self._timer = ui.timer(1.0, self._safe_update_ui)
        
        # Check action after a short delay to ensure UI is ready
        ui.timer(0.1, self._check_action, once=True)
        
        # Register client disconnect handler to clean up resources.
        # Scope it to THIS client (not app-wide) — app.on_disconnect registers a
        # global handler that is never removed, so a new handler accumulates on
        # every visit to /progress and fires against the wrong (current) instance
        # when an *earlier* page's client tears down, killing this page's update
        # timer and freezing it on the loading overlay. The per-client handler is
        # bound to this connection and auto-removed when it disconnects.
        try:
            ui.context.client.on_disconnect(self._on_client_disconnect)
        except Exception:
            # Fallback for environments without an active client context.
            app.on_disconnect(self._on_client_disconnect)
    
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

            # Idea iteration journey — the outer generate→evaluate→regenerate loop
            self._build_attempt_section()

            # Verification progress - per-round iterative review timeline
            self._build_verification_section()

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
                            self.mode_badge = ui.badge("").props("color=blue-6 outline")
                            self.mode_badge.set_visibility(False)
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
    
    def _build_attempt_section(self):
        """Build the outer-loop showcase: the system generating an idea, putting
        it through the L0→L1→L2→L3 gauntlet, and — if it fails — discarding it and
        regenerating from a fresh painpoint. Makes the 'generate → evaluate →
        rethink' cycle visible rather than presenting one idea as done."""
        self.attempt_card = ui.card().classes("w-full shadow-md border border-gray-200")
        self.attempt_card.set_visibility(False)  # Hidden until the first attempt starts

        with self.attempt_card:
            with ui.card_section().classes("w-full p-4"):
                with ui.row().classes("items-center justify-between mb-1 flex-wrap gap-2"):
                    with ui.row().classes("items-center gap-2 min-w-0"):
                        ui.icon("psychology", size="sm").classes("text-amber-500")
                        ui.label("创意迭代历程").classes("text-base font-bold")
                    self.attempt_count_label = ui.badge("尝试 0").props("color=amber outline")
                ui.label(
                    "系统生成想法 → 多级评审 → 不通过则换个角度重新构思，直到找到经得起验证的想法"
                ).classes("text-xs text-gray-400 mb-3")

                self.attempt_timeline_container = ui.column().classes("w-full gap-0")
                with self.attempt_timeline_container:
                    ui.label("等待第一个想法...").classes("text-gray-400 text-sm py-2")

    def _build_verification_section(self):
        """Build the iterative-review showcase: a per-round timeline narrating
        how each review round critiqued the idea, how confidence moved, and what
        the system did in response (refine / search more / accept / reject)."""
        self.verification_card = ui.card().classes("w-full shadow-md border border-gray-200")
        self.verification_card.set_visibility(False)  # Hidden until verification starts

        with self.verification_card:
            with ui.card_section().classes("w-full p-4"):
                # Header: title + idea under review + round/budget chips
                with ui.row().classes("items-center justify-between mb-1 flex-wrap gap-2"):
                    with ui.row().classes("items-center gap-2 min-w-0"):
                        ui.icon("autorenew", size="sm").classes("text-indigo-500")
                        ui.label("迭代验证").classes("text-base font-bold")
                    with ui.row().classes("items-center gap-2 flex-wrap"):
                        self.verification_round_label = ui.badge("轮次 0/5").props(
                            "color=indigo outline"
                        )
                        self.verification_budget_label = ui.badge("预算 -").props(
                            "color=grey outline"
                        )

                # Idea being reviewed
                with ui.row().classes("items-baseline gap-2 mb-1 w-full"):
                    ui.label("验证想法:").classes("text-xs text-gray-400 flex-none")
                    self.idea_label = ui.label("-").classes(
                        "text-sm font-medium text-gray-700 truncate"
                    )

                # Single status line — the current state of the loop
                self.verification_status_label = ui.label("等待验证开始...").classes(
                    "text-sm text-indigo-600 mb-3"
                )

                # The timeline — the centerpiece. Each round is a node.
                self.verification_timeline_container = ui.column().classes("w-full gap-0")
                with self.verification_timeline_container:
                    self.verification_timeline_placeholder = ui.label(
                        "等待第一轮审阅..."
                    ).classes("text-gray-400 text-sm py-2")

    def _decision_style(self, action: str) -> dict:
        """Visual tokens for a verification decision/action."""
        return {
            "accept": {
                "label": "接受", "icon": "check_circle", "color": "green",
                "dot": "bg-green-500", "text": "text-green-700",
            },
            "reject": {
                "label": "拒绝", "icon": "cancel", "color": "red",
                "dot": "bg-red-500", "text": "text-red-700",
            },
            "targeted_refinement": {
                "label": "定向优化", "icon": "build", "color": "orange",
                "dot": "bg-orange-400", "text": "text-orange-700",
            },
            "continue_search": {
                "label": "继续搜索", "icon": "search", "color": "blue",
                "dot": "bg-blue-400", "text": "text-blue-700",
            },
        }.get(action, {
            "label": action or "进行中", "icon": "hourglass_top", "color": "indigo",
            "dot": "bg-indigo-500", "text": "text-indigo-700",
        })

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
                elif action == "generate_followup":
                    ui.timer(0.1, lambda: self._start_output_workflow(), once=True)
                elif action == "update_knowledge":
                    ui.timer(0.1, lambda: self._start_update_knowledge(), once=True)
                elif action == "init_knowledge":
                    ui.timer(0.1, lambda: self._start_init(), once=True)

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
        try:
            config = app.storage.user.get("research_config", {})
            logger.debug(f"research_config: {config}")
            domain = config.get("domain", "")
            if not domain:
                self._show_idle_state()
                ui.notify("未找到研究方向，请返回首页重新输入", type="negative")
                return
            max_iterations = config.get("max_iterations", 10)
            score_threshold = config.get("score_threshold", 4.0)
            retrieve_top_k = config.get("retrieve_top_k", 0)
            output_mode = config.get("output_mode", "validated_idea")

            await asyncio.sleep(0.5)  # Small delay for better user experience
            started = self.runner.start(domain, max_iterations, score_threshold, retrieve_top_k, output_mode)
            if started:
                self._log(f"工作流已启动: {domain}")
                ui.notify(f"工作流已启动: {domain}", type="positive")
                self._update_ui()
                self._update_button_states()
            else:
                progress = self.runner.progress
                if progress.status == WorkflowStatus.ERROR and progress.error_message:
                    self._update_ui()
                    ui.notify(progress.error_message, type="negative")
                    self._show_error_dialog(progress.error_message)
                else:
                    if progress.status == WorkflowStatus.IDLE:
                        self._show_idle_state()
                    ui.notify("工作流已在运行中", type="warning")
        except Exception as e:
            logger.exception("Failed to start workflow from progress page")
            self._show_idle_state()
            ui.notify(f"工作流初始化失败：{e}", type="negative")
            self._show_error_dialog(f"工作流初始化失败：{e}")
    
    async def _start_output_workflow(self):
        """Start a follow-up, output-only generation seeded with an approved idea."""
        try:
            seed = app.storage.user.get("followup_seed")
            if seed:
                # One-shot: clear so a page refresh doesn't re-trigger generation.
                try:
                    del app.storage.user["followup_seed"]
                except Exception:
                    pass
            if not seed or not (seed.get("final_idea") or seed.get("current_idea")):
                self._show_idle_state()
                ui.notify("未找到已验证想法，请返回结果页重试", type="negative")
                return

            await asyncio.sleep(0.5)  # Small delay for better user experience
            started = self.runner.start_output_only(seed, output_mode="full")
            if started:
                self._log("后续内容生成已启动")
                ui.notify("开始生成后续内容（提案 + 实验方案 + 代码脚手架）", type="positive")
                self._update_ui()
                self._update_button_states()
            else:
                progress = self.runner.progress
                if progress.status == WorkflowStatus.ERROR and progress.error_message:
                    self._update_ui()
                    ui.notify(progress.error_message, type="negative")
                    self._show_error_dialog(progress.error_message)
                else:
                    if progress.status == WorkflowStatus.IDLE:
                        self._show_idle_state()
                    ui.notify("已有任务在运行中", type="warning")
        except Exception as e:
            logger.exception("Failed to start output-only workflow from progress page")
            self._show_idle_state()
            ui.notify(f"后续内容生成启动失败：{e}", type="negative")
            self._show_error_dialog(f"后续内容生成启动失败：{e}")

    async def _start_update_knowledge(self):
        await asyncio.sleep(0.5)
        if self.runner.start_update_knowledge(limit=10):
            self._log("综述驱动知识库更新已启动")
            ui.notify("知识库更新已启动", type="positive")
            self._update_button_states()
        else:
            ui.notify("更新已在运行中", type="warning")

    async def _start_init(self):
        """Start knowledge base initialization (online crawl + index)."""
        await asyncio.sleep(0.5)
        if self.runner.start_init(limit=50):
            self._log("知识库初始化已启动")
            ui.notify("知识库初始化已启动", type="positive")
            self._update_ui()
            self._update_button_states()
        else:
            ui.notify("已有任务在运行中", type="warning")
    

    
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
    
    def _on_client_disconnect(self):
        """Handle client disconnect: stop timer and unregister callbacks.
        
        Prevents 'Client has been deleted but is still being used' errors
        when the browser tab is closed while the workflow is still running.
        """
        logger.info("Client disconnected, cleaning up progress page resources")
        self._client_alive = False
        
        # Stop the periodic UI update timer
        if self._timer is not None:
            self._timer.active = False
            self._timer = None
        
        # Unregister progress callback to prevent further calls
        try:
            if self._on_progress_update in self.runner._callbacks:
                self.runner._callbacks.remove(self._on_progress_update)
        except Exception:
            pass
    
    def _safe_update_ui(self):
        """Timer callback wrapper that checks client liveness before updating UI.
        
        This prevents updating UI components after the client has disconnected,
        which would cause 'Client has been deleted' crashes.
        """
        if not self._client_alive:
            return
        
        try:
            self._update_ui()
        except Exception as e:
            # If the client was deleted between our check and the UI update,
            # catch the error and mark the client as dead
            error_str = str(e)
            if "deleted" in error_str.lower() or "client" in error_str.lower():
                logger.warning(f"Client appears deleted during UI update: {e}")
                self._client_alive = False
                if self._timer is not None:
                    self._timer.active = False
                    self._timer = None
            else:
                logger.error(f"UI update error: {e}")
    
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
        
        # 阶段一关键词（包含验证系统节点）
        if any(kw in step_lower for kw in [
            "构思", "ideation", "idea", "painpoint", "novelty", "review", "feasibility",
            "验证", "断言", "优化", "verification", "claims", "refine",
        ]):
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
        
        # Update iteration label - show verification round when in verification phase
        if hasattr(self, "iteration_label"):
            if progress.verification_round > 0:
                self.iteration_label.text = (
                    f"验证轮次: {progress.verification_round}/{progress.verification_max_rounds}"
                )
            elif progress.iteration > 0:
                self.iteration_label.text = f"迭代: {progress.iteration} / {progress.max_iterations}"
            else:
                self.iteration_label.text = "准备中..."
        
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

        # Run depth — shallow modes never execute phase 2 (实验规划)
        mode_labels = {
            "fast_preview": "快速预览",
            "validated_idea": "验证想法",
            "proposal": "含研究提案",
            "full": "完整流程",
        }
        output_mode = getattr(progress, "output_mode", "validated_idea")
        phase2_runs = output_mode in ("full",)
        if hasattr(self, "mode_badge"):
            label = mode_labels.get(output_mode)
            if label and progress.status != WorkflowStatus.IDLE:
                self.mode_badge.text = f"深度: {label}"
                self.mode_badge.set_visibility(True)
            else:
                self.mode_badge.set_visibility(False)

        # 确定已完成的阶段
        completed_phases = set()
        if inferred_phase in [WorkflowPhase.PHASE2_PLANNING, WorkflowPhase.COMPLETED]:
            completed_phases.add("phase1")
        if inferred_phase == WorkflowPhase.COMPLETED:
            completed_phases.add("phase1")
            if phase2_runs:
                completed_phases.add("phase2")

        for phase_id, card in self.phase_labels.items():
            # Phase 2 is not part of shallow runs — render it as inactive/skipped
            if phase_id == "phase2" and not phase2_runs:
                card.classes(remove="bg-blue-50 border-blue-400 border-2 bg-green-50 border-green-300",
                           add="bg-gray-50 border-gray-200 opacity-50")
                continue
            if phase_id == current_phase:
                # 当前阶段 - 蓝色高亮
                card.classes(remove="bg-white border-gray-200 bg-green-50 border-green-300 bg-gray-50 opacity-50",
                           add="bg-blue-50 border-blue-400 border-2")
            elif phase_id in completed_phases:
                # 已完成的阶段 - 绿色标记
                card.classes(remove="bg-white border-gray-200 bg-blue-50 border-blue-400 border-2 bg-gray-50 opacity-50",
                           add="bg-green-50 border-green-300")
            else:
                # 未开始的阶段 - 默认样式
                card.classes(remove="bg-blue-50 border-blue-400 border-2 bg-green-50 border-green-300 bg-gray-50 opacity-50",
                           add="bg-white border-gray-200")
        
        # Update idea-iteration journey (outer loop) then verification (inner loop)
        self._update_attempt_section(progress)
        self._update_verification_section(progress)

        # Update logs
        for log in progress.logs[-10:]:
            if log not in getattr(self, "_shown_logs", set()):
                self._log(log)
                if not hasattr(self, "_shown_logs"):
                    self._shown_logs = set()
                self._shown_logs.add(log)
        
        # Update button states
        self._update_button_states()

    def _update_attempt_section(self, progress: ProgressInfo):
        """Render the outer generate→evaluate→regenerate loop as a timeline."""
        if not hasattr(self, "attempt_card"):
            return

        attempts = progress.attempt_history
        if not attempts:
            self.attempt_card.set_visibility(False)
            return

        self.attempt_card.set_visibility(True)

        # Count only the attempts that actually produced/are producing an idea.
        total = len(attempts)
        accepted = sum(1 for a in attempts if a.get("verdict") == "accepted")
        rejected = sum(1 for a in attempts if a.get("verdict") == "rejected")
        label = f"尝试 {total}"
        if rejected:
            label += f" · 淘汰 {rejected}"
        if accepted:
            label += f" · 通过 {accepted}"
        self.attempt_count_label.text = label

        self.attempt_timeline_container.clear()
        with self.attempt_timeline_container:
            for i, attempt in enumerate(attempts):
                self._build_attempt_node(attempt, is_last=(i == total - 1))

    def _build_attempt_node(self, attempt: dict, is_last: bool):
        """One idea attempt: generated → evaluated → accepted/rejected, with the
        rejection gate + reason and a 'rethink' link into the next attempt."""
        verdict = attempt.get("verdict", "pending")
        stage = attempt.get("stage", "generating")
        idea_title = attempt.get("idea_title", "") or "（构思中…）"
        painpoint = attempt.get("painpoint", "")
        reject_stage = attempt.get("reject_stage", "")
        reason = attempt.get("reason", "")
        attempt_num = attempt.get("attempt", 0)

        if verdict == "accepted":
            dot, badge_color, badge_text = "bg-green-500 shadow-sm", "green", "通过验证"
        elif verdict == "rejected":
            dot, badge_color, badge_text = "bg-red-400 shadow-sm", "red", "已淘汰"
        else:
            dot, badge_color, badge_text = (
                "bg-amber-400 shadow-sm animate-pulse", "amber", "评审中",
            )

        with ui.row().classes("w-full gap-3 items-stretch flex-nowrap"):
            # Left rail: dot + connector
            with ui.column().classes("items-center flex-none w-6 gap-0"):
                ui.element("div").classes(f"w-4 h-4 rounded-full {dot} mt-1")
                if not is_last:
                    ui.element("div").classes("w-0.5 flex-1 bg-gray-200 my-1 min-h-[16px]")

            # Right: attempt card
            border = {
                "accepted": "border-green-200 bg-green-50/40",
                "rejected": "border-red-200 bg-red-50/30",
            }.get(verdict, "border-amber-200 bg-amber-50/30")
            with ui.column().classes(
                f"flex-1 min-w-0 border {border} rounded-lg p-3 mb-2 gap-1"
            ):
                with ui.row().classes("items-center gap-2 w-full flex-wrap"):
                    ui.label(f"想法 #{attempt_num}").classes(
                        "text-sm font-bold text-gray-700"
                    )
                    ui.badge(badge_text).props(f"color={badge_color}")
                    # Stage progression hint for in-flight attempts
                    if verdict == "pending":
                        stage_text = {
                            "generating": "正在生成想法",
                            "screening": "L0 新颖性筛查",
                            "verifying": "L1/L2 验证中",
                            "auditing": "L3 终审中",
                        }.get(stage, "")
                        if stage_text:
                            ui.label(stage_text).classes(
                                "text-xs text-amber-600 animate-pulse"
                            )

                ui.label(idea_title).classes(
                    "text-sm font-medium text-gray-800 line-clamp-2"
                )
                if painpoint:
                    ui.label(f"针对痛点: {painpoint}").classes(
                        "text-xs text-gray-400 line-clamp-1"
                    )

                # Rejection detail — the "why it didn't pass" that drives a rethink
                if verdict == "rejected" and (reject_stage or reason):
                    with ui.row().classes("items-start gap-1 mt-1 flex-nowrap"):
                        ui.icon("close", size="xs").classes("text-red-500 mt-0.5")
                        with ui.column().classes("gap-0 min-w-0"):
                            if reject_stage:
                                ui.label(f"在「{reject_stage}」被否决").classes(
                                    "text-xs text-red-600 font-medium"
                                )
                            if reason:
                                ui.label(reason).classes(
                                    "text-xs text-gray-500 line-clamp-2"
                                )
                    if not is_last:
                        ui.label("→ 换个角度重新构思").classes(
                            "text-xs text-amber-600 mt-1 font-medium"
                        )
                elif verdict == "accepted":
                    ui.label("→ 进入实验规划与方案生成").classes(
                        "text-xs text-green-600 mt-1 font-medium"
                    )

    def _update_verification_section(self, progress: ProgressInfo):
        """Update the iterative-review timeline."""
        if not hasattr(self, "verification_card"):
            return

        # Show/hide the card based on whether verification has started
        has_verification = (
            progress.verification_round > 0
            or progress.verification_history
            or progress.verification_status
        )

        if not has_verification:
            self.verification_card.set_visibility(False)
            return

        self.verification_card.set_visibility(True)

        # Idea under review
        if progress.current_idea:
            self.idea_label.text = progress.current_idea.get("title", "-")

        # Round chip
        max_rounds = progress.verification_max_rounds
        self.verification_round_label.text = f"轮次 {progress.verification_round}/{max_rounds}"

        # Budget chip
        remaining = progress.verification_budget_remaining
        total = progress.verification_budget_total
        self.verification_budget_label.text = f"预算 {remaining}/{total}"

        # Status line
        if progress.verification_status:
            self.verification_status_label.text = progress.verification_status

        # Rebuild the per-round timeline
        self._rebuild_verification_timeline(progress)

    def _rebuild_verification_timeline(self, progress: ProgressInfo):
        """Render each verification round as a timeline node that narrates the
        review loop: the decision reached, how confidence moved versus the prior
        round, the weaknesses the reviewer caught, and what happened next."""
        if not hasattr(self, "verification_timeline_container"):
            return

        history = progress.verification_history

        # Guard against the 1s UI timer destroying user interaction state: the
        # timeline is rebuilt from scratch (clear() + recreate) on every tick, so
        # any open ui.expansion ("查看本轮发现") would snap shut within a second.
        # Only rebuild when the data that drives the timeline actually changed.
        signature = self._verification_timeline_signature(progress)
        if signature == getattr(self, "_verification_timeline_sig", None):
            return
        self._verification_timeline_sig = signature

        self.verification_timeline_container.clear()

        with self.verification_timeline_container:
            if not history:
                ui.label("等待第一轮审阅...").classes("text-gray-400 text-sm py-2")
                return

            # Index overturn events by round so each node can show what was caught.
            events_by_round: dict = {}
            for e in progress.overturn_events:
                events_by_round.setdefault(e.get("round"), []).append(e)

            for i, record in enumerate(history):
                confidence = record.get("confidence", 0)
                action = record.get("action", "")
                round_num = record.get("round", i + 1)
                evidence = record.get("evidence_count", 0)
                prev_conf = history[i - 1].get("confidence", 0) if i > 0 else None
                is_last = i == len(history) - 1
                style = self._decision_style(action)
                round_events = events_by_round.get(round_num, [])

                self._build_timeline_node(
                    round_num=round_num,
                    style=style,
                    confidence=confidence,
                    prev_conf=prev_conf,
                    evidence=evidence,
                    events=round_events,
                    is_last=is_last and not self._is_round_in_progress(progress),
                )

            # If a new round is mid-flight (not yet decided), append a live node.
            if self._is_round_in_progress(progress):
                self._build_timeline_node(
                    round_num=progress.verification_round + 1,
                    style=self._decision_style(""),
                    confidence=None,
                    prev_conf=history[-1].get("confidence", 0) if history else None,
                    evidence=None,
                    events=[],
                    is_last=True,
                    in_progress=True,
                )

    def _verification_timeline_signature(self, progress: ProgressInfo) -> tuple:
        """Build a hashable signature of everything the timeline renders.

        Used to skip the destructive clear()+rebuild when nothing changed, so an
        expansion the user opened isn't torn down on the next 1s timer tick.
        """
        history = progress.verification_history or []
        hist_sig = tuple(
            (
                r.get("round"),
                r.get("confidence"),
                r.get("action"),
                r.get("evidence_count"),
            )
            for r in history
        )
        events_sig = tuple(
            (
                e.get("round"),
                e.get("verdict_status"),
                e.get("statement"),
                e.get("decision_changed"),
            )
            for e in (progress.overturn_events or [])
        )
        # The live (in-progress) node appears/disappears based on this flag.
        return (hist_sig, events_sig, self._is_round_in_progress(progress))

    def _is_round_in_progress(self, progress: ProgressInfo) -> bool:
        """True when a verification round is actively running but undecided."""
        current_step = progress.current_step or ""
        is_verifying = any(kw in current_step for kw in ["验证", "断言", "优化"])
        if not is_verifying or not progress.verification_history:
            return False
        latest_action = progress.verification_history[-1].get("action", "")
        return latest_action not in ("accept", "reject")

    def _build_timeline_node(
        self,
        round_num: int,
        style: dict,
        confidence,
        prev_conf,
        evidence,
        events: list,
        is_last: bool,
        in_progress: bool = False,
    ):
        """Render one round of the timeline: a colored dot + connecting rail on
        the left, a narrative card on the right."""
        with ui.row().classes("w-full gap-3 items-stretch flex-nowrap"):
            # Left rail: dot + vertical connector
            with ui.column().classes("items-center flex-none w-6 gap-0"):
                dot_extra = "animate-pulse ring-2 ring-blue-200" if in_progress else "shadow-sm"
                ui.element("div").classes(
                    f"w-4 h-4 rounded-full {style['dot']} {dot_extra} mt-1"
                )
                if not is_last:
                    # Connector line down to the next node
                    ui.element("div").classes("w-0.5 flex-1 bg-gray-200 my-1 min-h-[12px]")

            # Right: the round's story
            card_border = "border-gray-200" if not events else "border-orange-200"
            card_bg = "bg-white" if not events else "bg-orange-50/40"
            with ui.column().classes(
                f"flex-1 min-w-0 border {card_border} {card_bg} rounded-lg p-3 mb-2 gap-1"
            ):
                # Header: round number + decision + confidence movement
                with ui.row().classes("items-center gap-2 w-full flex-wrap"):
                    ui.label(f"第 {round_num} 轮").classes("text-sm font-bold text-gray-700")
                    ui.badge(style["label"]).props(f"color={style['color']}")

                    if in_progress:
                        ui.label("审阅中...").classes("text-xs text-blue-500 animate-pulse")
                    elif confidence is not None:
                        # Confidence value + delta vs previous round
                        ui.label(f"置信度 {confidence:.2f}").classes(
                            f"text-sm font-semibold {style['text']}"
                        )
                        if prev_conf is not None:
                            delta = confidence - prev_conf
                            if abs(delta) >= 0.005:
                                if delta > 0:
                                    ui.label(f"↑{delta:.2f}").classes(
                                        "text-xs font-bold text-green-600"
                                    )
                                else:
                                    ui.label(f"↓{abs(delta):.2f}").classes(
                                        "text-xs font-bold text-red-500"
                                    )
                        if evidence:
                            ui.label(f"· {evidence} 条证据").classes("text-xs text-gray-400")

                # Weaknesses caught this round (the heart of "iterative review")
                if events:
                    refuted = sum(1 for e in events if e.get("verdict_status") == "refuted")
                    partial = sum(
                        1 for e in events if e.get("verdict_status") == "partial_overlap"
                    )
                    summary_bits = []
                    if refuted:
                        summary_bits.append(f"{refuted} 条断言被证伪")
                    if partial:
                        summary_bits.append(f"{partial} 条部分存疑")
                    decision_changed = any(e.get("decision_changed") for e in events)

                    with ui.row().classes("items-center gap-2 mt-1 flex-wrap"):
                        ui.icon("warning_amber", size="xs").classes("text-orange-500")
                        ui.label("审阅发现：" + "，".join(summary_bits)).classes(
                            "text-xs text-orange-700 font-medium"
                        )
                        if decision_changed:
                            ui.badge("自我推翻").props("color=purple")

                    # Detail of each caught claim, folded to keep the node compact
                    with ui.expansion("查看本轮发现", icon="search").classes(
                        "w-full mt-1 text-xs"
                    ):
                        for e in events[:6]:
                            statement = e.get("statement", "")
                            weakness = e.get("weakness", "")
                            source = e.get("contradiction_source", "")
                            status = e.get("verdict_status", "")
                            tag = "被证伪" if status == "refuted" else "部分存疑"
                            tag_color = "text-red-600" if status == "refuted" else "text-orange-600"
                            with ui.column().classes("w-full gap-0.5 mb-2 border-l-2 border-orange-300 pl-2"):
                                if statement:
                                    ui.label(f"[{tag}] {statement}").classes(
                                        f"text-xs {tag_color} font-medium line-clamp-2"
                                    )
                                if weakness:
                                    ui.label(f"弱点: {weakness}").classes(
                                        "text-xs text-gray-600 line-clamp-2"
                                    )
                                if source:
                                    ui.label(f"反证来源: {source}").classes(
                                        "text-xs text-gray-400"
                                    )

                # What the system did next (the "loop closes" line)
                if not in_progress:
                    raw = {
                        "接受": "accept", "拒绝": "reject",
                        "定向优化": "targeted_refinement", "继续搜索": "continue_search",
                    }.get(style["label"], "")
                    next_action_text = {
                        "accept": "→ 置信度达标，接受该想法",
                        "reject": "→ 多轮验证仍未通过，拒绝该想法",
                        "targeted_refinement": "→ 针对薄弱断言定向优化想法，进入下一轮",
                        "continue_search": "→ 扩大检索范围补充证据，进入下一轮",
                    }.get(raw, "")
                    if next_action_text:
                        ui.label(next_action_text).classes("text-xs text-gray-500 mt-1")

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
