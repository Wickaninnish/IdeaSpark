"""Home page component for FARS GUI - Research direction input."""

from nicegui import app, ui


class HomePage:
    """Home page component for starting new research."""
    
    def __init__(self):
        self.research_domain = ""
        self.max_iterations = 10
        self.score_threshold = 4.0
        self._build_ui()
    
    def _build_ui(self):
        """Build the home page UI."""
        with ui.column().classes("w-full max-w-4xl mx-auto p-8"):
            # Welcome section
            self._build_welcome_section()
            
            # Main input form
            self._build_input_form()
            
            # Recent results section
            self._build_recent_section()
    
    def _build_welcome_section(self):
        """Build the welcome section."""
        with ui.card().classes("w-full mb-6"):
            with ui.card_section():
                ui.label("开始新的研究").classes("text-2xl font-bold")
                ui.label(
                    "输入您的研究方向，FARS将自动为您生成创新想法、实验方案和论文框架"
                ).classes("text-gray-600")
    
    def _build_input_form(self):
        """Build the main input form."""
        with ui.card().classes("w-full"):
            with ui.card_section().classes("gap-4"):
                ui.label("研究配置").classes("text-lg font-bold")
                
                # Research domain input
                self.domain_input = ui.input(
                    label="研究方向",
                    placeholder="例如：遥感建筑物提取、医学图像分割、自然语言处理...",
                    validation={"请输入研究方向": lambda v: len(v) > 0}
                ).classes("w-full").props("outlined")
                self.domain_input.bind_value(self, "research_domain")
                
                # Advanced options (collapsible)
                with ui.expansion("高级参数", icon="tune").classes("w-full"):
                    with ui.row().classes("gap-4 w-full"):
                        iterations_input = ui.number(
                            label="最大迭代次数",
                            value=10,
                            min=1,
                            max=50,
                        ).classes("w-1/2")
                        iterations_input.bind_value(self, "max_iterations")
                        
                        threshold_input = ui.number(
                            label="评分阈值",
                            value=4.0,
                            min=1.0,
                            max=5.0,
                            step=0.1,
                        ).classes("w-1/2")
                        threshold_input.bind_value(self, "score_threshold")
                    
                    # Help text
                    ui.label(
                        "最大迭代次数：系统尝试生成满意想法的最大轮数\n"
                        "评分阈值：想法被接受的最低评分（1-5分）"
                    ).classes("text-sm text-gray-500 mt-2")
                
                # Action buttons
                with ui.row().classes("gap-4 mt-4 justify-end"):
                    ui.button(
                        "开始研究",
                        icon="rocket_launch",
                        on_click=self._start_research
                    ).props("color=primary unelevated")
    
    def _build_recent_section(self):
        """Build the recent research section."""
        with ui.card().classes("w-full mt-6"):
            with ui.card_section():
                ui.label("最近的研究").classes("text-lg font-bold mb-4")
                self._load_recent_checkpoints()
    
    def _load_recent_checkpoints(self):
        """Load and display recent checkpoints."""
        try:
            from fars.pipeline.checkpoint_manager import CheckpointManager
            checkpoint_mgr = CheckpointManager()
            checkpoints = checkpoint_mgr.list_checkpoints()[:5]
            
            if checkpoints:
                with ui.column().classes("gap-2 w-full"):
                    for cp in checkpoints:
                        self._create_checkpoint_row(cp)
            else:
                ui.label("暂无研究记录").classes("text-gray-500")
        except Exception as e:
            ui.label(f"加载失败: {e}").classes("text-red-500")
    
    def _create_checkpoint_row(self, checkpoint: dict):
        """Create a row for a checkpoint."""
        with ui.row().classes("items-center justify-between w-full p-2 bg-gray-50 rounded"):
            with ui.column().classes("gap-0"):
                ui.label(checkpoint["checkpoint_id"]).classes("font-medium")
                ui.label(checkpoint["timestamp"]).classes("text-sm text-gray-500")
            
            with ui.row().classes("gap-2"):
                ui.button(
                    icon="visibility",
                    on_click=lambda c=checkpoint: self._view_checkpoint(c)
                ).props("flat dense").tooltip("查看详情")
                ui.button(
                    icon="play_arrow",
                    on_click=lambda c=checkpoint: self._resume_checkpoint(c)
                ).props("flat dense").tooltip("恢复工作流")
    
    async def _start_research(self):
        """Start the research workflow."""
        if not self.research_domain:
            ui.notify("请输入研究方向", type="warning")
            return
        
        # Store parameters
        app.storage.user["research_config"] = {
            "domain": self.research_domain,
            "max_iterations": int(self.max_iterations),
            "score_threshold": float(self.score_threshold),
        }
        # Set pending action to auto-start workflow
        app.storage.user["pending_action"] = "run"
        
        ui.notify(f"开始研�? {self.research_domain}", type="positive")
        ui.navigate.to("/progress")
    
    def _view_checkpoint(self, checkpoint: dict):
        """Navigate to view checkpoint details."""
        app.storage.user["selected_checkpoint"] = checkpoint["checkpoint_id"]
        ui.navigate.to("/results")
    
    def _resume_checkpoint(self, checkpoint: dict):
        """Resume workflow from checkpoint."""
        app.storage.user["resume_checkpoint"] = checkpoint["checkpoint_id"]
        app.storage.user["pending_action"] = "resume"
        ui.navigate.to("/progress")
