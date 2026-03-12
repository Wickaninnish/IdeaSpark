"""FARS GUI Application main entry point using NiceGUI."""

import sys
from pathlib import Path

from nicegui import app, ui

from fars.gui.state import AppState


def setup_app_state() -> AppState:
    """Initialize and return the application state."""
    state = AppState()
    app.storage.user["app_state"] = state
    return state


def create_header():
    """Create the application header."""
    with ui.header().classes("bg-blue-900 text-white items-center justify-between"):
        with ui.row().classes("items-center gap-4"):
            ui.icon("science", size="md")
            ui.label("IRIS - 智能研究创新系统").classes("text-xl font-bold")
        
        with ui.row().classes("items-center gap-2"):
            ui.button(icon="home", on_click=lambda: ui.navigate.to("/")).props("flat color=white")
            ui.button(icon="settings", on_click=lambda: ui.navigate.to("/settings")).props("flat color=white")


def create_sidebar():
    """Create the navigation sidebar."""
    with ui.left_drawer().classes("bg-gray-100 p-4") as drawer:
        ui.label("导航").classes("text-lg font-bold mb-4")
        
        with ui.column().classes("gap-2 w-full"):
            ui.button("首页", icon="home", on_click=lambda: ui.navigate.to("/")).classes("w-full justify-start")
            ui.button("运行进度", icon="play_circle", on_click=lambda: ui.navigate.to("/progress")).classes("w-full justify-start")
            ui.button("结果查看", icon="description", on_click=lambda: ui.navigate.to("/results")).classes("w-full justify-start")
            ui.button("设置", icon="settings", on_click=lambda: ui.navigate.to("/settings")).classes("w-full justify-start")
        
        ui.separator().classes("my-4")
        
        with ui.column().classes("gap-2"):
            ui.label("快速操作").classes("text-sm font-medium text-gray-600")
            ui.button("初始化知识库", icon="cloud_download", on_click=lambda: [app.storage.user.update({"pending_action": "init"}), ui.navigate.to("/progress")]).classes("w-full justify-start").props("outline")
    
    return drawer


@ui.page("/")
def home_page():
    """Home page - Research direction input."""
    create_header()
    drawer = create_sidebar()
    
    with ui.column().classes("w-full max-w-4xl mx-auto p-8"):
        # Welcome section
        with ui.card().classes("w-full mb-6"):
            with ui.card_section().classes("w-full"):
                ui.label("开始新的研究").classes("text-2xl font-bold")
                ui.label("输入您的研究方向，IRIS将自动为您生成创新想法、实验方案和论文框架").classes("text-gray-600")
        
        # Main input form
        with ui.card().classes("w-full"):
            with ui.card_section().classes("w-full gap-4"):
                ui.label("研究配置").classes("text-lg font-bold")
                
                # Research domain input
                research_domain = ui.input(
                    label="研究方向",
                    placeholder="例如：遥感建筑物提取、医学图像分割、自然语言处理...",
                    validation={"请输入研究方向": lambda v: len(v) > 0}
                ).classes("w-full").props("outlined")
                
                # Advanced options (collapsible)
                with ui.expansion("高级参数", icon="tune").classes("w-full"):
                    with ui.row().classes("gap-4 w-full"):
                        max_iterations = ui.number(
                            label="最大迭代次数",
                            value=10,
                            min=1,
                            max=50,
                        ).classes("w-1/2")
                        
                        score_threshold = ui.number(
                            label="评分阈值",
                            value=4.0,
                            min=1.0,
                            max=5.0,
                            step=0.1,
                        ).classes("w-1/2")
                
                # Action buttons
                with ui.row().classes("gap-4 mt-4 justify-end"):
                    async def start_research():
                        if not research_domain.value:
                            ui.notify("请输入研究方向", type="warning")
                            return
                        
                        # Store parameters and navigate
                        app.storage.user["research_config"] = {
                            "domain": research_domain.value,
                            "max_iterations": int(max_iterations.value),
                            "score_threshold": float(score_threshold.value),
                        }
                        app.storage.user["pending_action"] = "run"
                        ui.navigate.to("/progress")
                    
                    ui.button("开始研究", icon="rocket_launch", on_click=start_research).props("color=primary unelevated")
        
        # Recent results section
        with ui.card().classes("w-full mt-6"):
            with ui.card_section().classes("w-full"):
                ui.label("最近的研究").classes("text-lg font-bold mb-4")
                
                from fars.pipeline.checkpoint_manager import CheckpointManager
                try:
                    checkpoint_mgr = CheckpointManager()
                    checkpoints = checkpoint_mgr.list_checkpoints()[:5]
                    
                    if checkpoints:
                        with ui.column().classes("gap-2 w-full"):
                            for cp in checkpoints:
                                with ui.row().classes("items-center justify-between w-full p-2 bg-gray-50 rounded"):
                                    with ui.column().classes("gap-0"):
                                        ui.label(cp["checkpoint_id"]).classes("font-medium")
                                        ui.label(cp["timestamp"]).classes("text-sm text-gray-500")
                                    ui.button(icon="open_in_new", on_click=lambda c=cp: view_checkpoint(c)).props("flat")
                    else:
                        ui.label("暂无研究记录").classes("text-gray-500")
                except Exception:
                    ui.label("暂无研究记录").classes("text-gray-500")


def view_checkpoint(checkpoint: dict):
    """View a specific checkpoint."""
    app.storage.user["selected_checkpoint"] = checkpoint["checkpoint_id"]
    ui.navigate.to("/results")


@ui.page("/progress")
def progress_page():
    """Progress page - Show workflow execution progress."""
    create_header()
    create_sidebar()
    
    from fars.gui.pages.progress import ProgressPage
    ProgressPage()


@ui.page("/results")
def results_page():
    """Results page - Show research outputs."""
    create_header()
    create_sidebar()
    
    from fars.gui.pages.results import ResultsPage
    ResultsPage()


@ui.page("/settings")
def settings_page():
    """Settings page - Configure API keys and paths."""
    create_header()
    create_sidebar()
    
    from fars.gui.pages.settings import SettingsPage
    SettingsPage()


def main():
    """Main entry point for FARS GUI application."""
    # Ensure data directories exist
    from fars.config.settings import get_settings
    settings = get_settings()
    settings.ensure_directories()
    
    # Try to use native mode, fall back to browser mode
    try:
        import webview  # noqa: F401
        native_mode = True
    except ImportError:
        native_mode = False
    
    # Configure NiceGUI
    ui.run(
        title="IRIS - 智能研究创新系统",
        favicon="🔬",
        port=8080,
        reload=False,
        show=True,
        native=native_mode,
        window_size=(1280, 800) if native_mode else None,
        storage_secret="fars_secret_key_2024",
    )


if __name__ in {"__main__", "__mp_main__"}:
    main()
