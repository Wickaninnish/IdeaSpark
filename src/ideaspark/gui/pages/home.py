"""Home page component for IdeaSpark GUI - Research direction input."""

import asyncio

from nicegui import app, ui


def create_home_content():
    """Create the home page content."""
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
                    if not research_domain.value:
                        ui.notify("请输入研究方向", type="warning")
                        return
                    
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
                
                ui.button(
                    "开始研究", 
                    icon="rocket_launch", 
                    on_click=start_research
                ).props("color=primary unelevated").classes("focus:ring-2 focus:ring-primary focus:ring-opacity-50 transition-all duration-200 hover:shadow-md").props("aria-label='开始研究按钮' aria-describedby='研究方向输入框' tabindex='0'")


class HomePage:
    """Home page component for starting new research."""
    
    def __init__(self):
        """Initialize and build the home page."""
        create_home_content()
