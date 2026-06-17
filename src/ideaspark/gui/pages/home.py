"""Home page component for IdeaSpark GUI - Research direction input."""

import asyncio

from nicegui import app, ui

from ideaspark.config.settings import get_settings


def _check_api_key_configured() -> bool:
    """Check if DeepSeek API key is configured."""
    try:
        from ideaspark.config.settings import get_settings
        settings = get_settings()
        return bool(settings.deepseek_api_key and settings.deepseek_api_key.strip())
    except Exception:
        return False


def _knowledge_base_doc_count() -> int:
    """Return the number of indexed papers in the local vector store.

    Returns -1 if the count cannot be determined (e.g. store not yet created),
    which callers treat the same as "empty" for the purposes of the hint banner.
    """
    try:
        from ideaspark.knowledge.vectorstore import check_vectorstore_status
        return check_vectorstore_status()
    except Exception:
        return -1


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


def _build_empty_kb_hint():
    """Build an informational (non-blocking) banner when the local knowledge base is empty.

    Unlike the API-key gate, an empty knowledge base does NOT prevent the
    workflow from running: retrieval self-bootstraps via live online search and
    caches results locally. Initializing up front simply makes first runs faster,
    eases search-budget pressure, and gives the novelty screen a local corpus to
    compare against (more robust when offline / when the search API rate-limits).
    """
    async def _init_kb():
        from ideaspark.gui.state import get_workflow_runner

        runner = get_workflow_runner()
        if runner.is_running():
            ui.notify("已有任务在运行中，请稍后再试", type="warning")
            return
        app.storage.user["pending_action"] = "init_knowledge"
        ui.notify("开始初始化知识库，可在进度页查看", type="positive")
        ui.navigate.to("/progress")

    with ui.card().classes(
        "w-full mb-6 shadow-sm border border-blue-200 bg-blue-50"
    ):
        with ui.card_section().classes("w-full p-4"):
            with ui.row().classes("items-center gap-3 w-full"):
                ui.icon("info", size="sm").classes("text-blue-600")
                with ui.column().classes("flex-1 gap-1"):
                    ui.label("本地知识库为空（可选初始化）").classes(
                        "text-base font-bold text-blue-800"
                    )
                    ui.label(
                        "现在就能开始研究：系统会在首次检索时自动联网获取并缓存论文。"
                        "预先初始化知识库可让检索更快、更省搜索预算，并在离线或检索接口限流时提供更稳健的新颖性判断。"
                    ).classes("text-sm text-blue-700")
            with ui.row().classes("gap-3 mt-3 flex-wrap"):
                ui.button(
                    "初始化知识库",
                    icon="library_add",
                    on_click=_init_kb,
                ).props("unelevated color=blue-7").classes("text-white").tooltip(
                    "联网抓取遥感领域论文并建立本地向量索引（约需数分钟）"
                )
                ui.button(
                    "更新知识库",
                    icon="autorenew",
                    on_click=lambda: ui.navigate.to("/settings"),
                ).props("outline color=blue-7").tooltip(
                    "综述驱动的增量知识更新可在侧边栏触发"
                )


def create_home_content():
    """Create the home page content."""
    # API Key check warning
    if not _check_api_key_configured():
        _build_api_key_warning()

    # Empty knowledge-base hint (informational, non-blocking)
    if _knowledge_base_doc_count() <= 0:
        _build_empty_kb_hint()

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

            # Output depth selector — controls where the workflow stops
            output_mode = ui.select(
                label="输出深度",
                options={
                    "fast_preview": "快速预览（想法 + 威胁论文，跳过深度验证，最快）",
                    "validated_idea": "验证想法（完整验证后停止，默认）",
                    "proposal": "含研究提案（验证 + 提案）",
                    "full": "完整流程（提案 + 实验方案 + 代码脚手架）",
                },
                value="validated_idea",
            ).classes("w-full focus:ring-2 focus:ring-primary focus:ring-opacity-50").props("outlined aria-label='输出深度选择'")
            ui.label(
                "输出深度决定工作流在何处停止：预览最快、完整流程最慢。"
                "可先用较浅深度快速迭代想法，满意后再生成完整方案。"
            ).classes("text-sm text-gray-500")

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
                    
                    # P1-1: 默认值从 settings 读取，单一事实来源
                    _default_top_k = get_settings().retrieve_top_k
                    retrieve_top_k = ui.number(
                        label="论文检索数量",
                        value=_default_top_k,
                        min=1,
                        max=100,
                        step=1,
                    ).classes("w-full sm:w-1/3 focus:ring-2 focus:ring-primary focus:ring-opacity-50").props("outlined aria-label='论文检索数量输入框'")
                
                # Help text
                ui.label(
                    "最大迭代次数：系统尝试生成满意想法的最大轮数（达到上限后强制接受当前最优结果）\n"
                    "评分阈值：想法被接受的最低评分（1-5分，映射为0.2-1.0置信度阈值）\n"
                    f"论文检索数量：检索相关论文的数量（默认{_default_top_k}，越多结果越丰富但速度越慢）"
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
                        "output_mode": output_mode.value or "validated_idea",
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
