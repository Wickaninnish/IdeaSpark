"""Home page component for IdeaSpark GUI - Research direction input."""

import asyncio

from nicegui import app, ui


def _check_api_key_configured() -> bool:
    """Check if DeepSeek API key is configured."""
    try:
        from ideaspark.config.settings import get_settings
        settings = get_settings()
        return bool(settings.deepseek_api_key and settings.deepseek_api_key.strip())
    except Exception:
        return False


def _build_api_key_warning():
    """Build a warning banner when DeepSeek API key is not configured."""
    with ui.card().classes(
        "w-full mb-6 shadow-md border-2 border-amber-400 bg-amber-50"
    ):
        with ui.card_section().classes("w-full p-4"):
            with ui.row().classes("items-center gap-3 w-full"):
                ui.icon("warning", size="sm").classes("text-amber-600")
                with ui.column().classes("flex-1 gap-1"):
                    ui.label("未检测到 DeepSeek API Key").classes(
                        "text-lg font-bold text-amber-800"
                    )
                    ui.label(
                        "IdeaSpark 需要 DeepSeek API 才能正常工作。"
                        "请先获取 API Key 并在设置中配置。"
                    ).classes("text-sm text-amber-700")
            with ui.row().classes("gap-3 mt-3 flex-wrap"):
                ui.button(
                    "获取 API Key",
                    icon="open_in_new",
                    on_click=lambda: ui.run_javascript(
                        'window.open("https://platform.deepseek.com/api_keys", "_blank")'
                    ),
                ).props("unelevated color=amber-8").classes(
                    "text-white"
                ).tooltip("前往 DeepSeek 开放平台申请 API Key")
                ui.button(
                    "前往设置",
                    icon="settings",
                    on_click=lambda: ui.navigate.to("/settings"),
                ).props("outline color=amber-8").tooltip(
                    "在设置页面配置 API Key"
                )


def create_home_content():
    """Create the home page content."""
    # API Key check warning
    if not _check_api_key_configured():
        _build_api_key_warning()

    # Welcome section
    with ui.card().classes("w-full mb-6 shadow-md border border-gray-200"):
        with ui.card_section().classes("w-full"):
            ui.label("开始新的研究").classes("text-2xl font-bold mb-2")
            ui.label(
                "输入您的遥感研究方向，IdeaSpark将自动为您生成创新的研究想法和可执行的实验方案"
            ).classes("text-gray-600")
    
    # Main input form
    with ui.card().classes("w-full shadow-md border border-gray-200"):
        with ui.card_section().classes("w-full gap-4"):
            ui.label("研究配置").classes("text-lg font-bold mb-2")
            
            # Research domain input
            research_domain = ui.input(
                label="研究方向",
                placeholder="例如：建筑物提取、变化检测、地物分类、目标检测",
                validation={"请输入研究方向": lambda v: len(v) > 0}
            ).classes("w-full focus:ring-2 focus:ring-primary focus:ring-opacity-50").props("outlined aria-label='研究方向输入框' aria-required='true'")
            
            # Advanced options (collapsible)
            with ui.expansion("高级参数", icon="tune").classes("w-full"):
                with ui.row().classes("gap-4 w-full flex-wrap"):
                    max_iterations = ui.number(
                        label="最大迭代次数",
                        value=10,
                        min=1,
                        max=50,
                    ).classes("w-full sm:w-1/3 focus:ring-2 focus:ring-primary focus:ring-opacity-50").props("outlined aria-label='最大迭代次数输入框'")
                    
                    score_threshold = ui.number(
                        label="评分阈值",
                        value=4.0,
                        min=1.0,
                        max=5.0,
                        step=0.1,
                    ).classes("w-full sm:w-1/3 focus:ring-2 focus:ring-primary focus:ring-opacity-50").props("outlined aria-label='评分阈值输入框'")
                    
                    retrieve_top_k = ui.number(
                        label="论文检索数量",
                        value=5,
                        min=1,
                        max=20,
                        step=1,
                    ).classes("w-full sm:w-1/3 focus:ring-2 focus:ring-primary focus:ring-opacity-50").props("outlined aria-label='论文检索数量输入框'")
                
                # Help text
                ui.label(
                    "最大迭代次数：系统尝试生成满意想法的最大轮数\n"
                    "评分阈值：想法被接受的最低评分（1-5分）\n"
                    "论文检索数量：检索相关论文的数量"
                ).classes("text-sm text-gray-500 mt-2")
            
            # Action buttons
            with ui.row().classes("gap-4 mt-4 justify-end flex-wrap"):
                async def start_research():
                    if not _check_api_key_configured():
                        ui.notify(
                            "请先配置 DeepSeek API Key，前往 设置 页面配置",
                            type="warning",
                            position="top",
                            timeout=5000,
                        )
                        return
                    if not research_domain.value:
                        ui.notify("请输入研究方向", type="warning")
                        return
                    
                    # Disable button to prevent duplicate clicks
                    start_btn.disable()
                    start_btn.props("loading")
                    
                    # Store parameters and navigate
                    app.storage.user["research_config"] = {
                        "discipline": "remote_sensing",
                        "domain": research_domain.value,
                        "max_iterations": int(max_iterations.value),
                        "score_threshold": float(score_threshold.value),
                        "retrieve_top_k": int(retrieve_top_k.value),
                    }
                    app.storage.user["pending_action"] = "run"
                    await asyncio.sleep(0.5)  # Small delay for better user experience
                    ui.notify(f"开始研究: {research_domain.value}", type="positive")
                    ui.navigate.to("/progress")
                
                start_btn = ui.button(
                    "开始研究", 
                    icon="rocket_launch", 
                    on_click=start_research
                ).props("color=primary unelevated").classes("focus:ring-2 focus:ring-primary focus:ring-opacity-50 transition-all duration-200 hover:shadow-md").props("aria-label='开始研究按钮' aria-describedby='研究方向输入框' tabindex='0'")


class HomePage:
    """Home page component for starting new research."""
    
    def __init__(self):
        """Initialize and build the home page."""
        create_home_content()
