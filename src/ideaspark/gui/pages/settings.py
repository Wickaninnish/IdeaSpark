"""Settings page component for IdeaSpark GUI - Configuration management."""

from pathlib import Path

from nicegui import app, run, ui

from ideaspark.gui.design_system import DesignSystem


class SettingsPage:
    """Settings page component for managing system configurations."""
    
    def __init__(self):
        self.settings = None
        self._load_settings()
        self._build_ui()
    
    def _load_settings(self):
        """Load current settings."""
        try:
            from ideaspark.config.settings import get_settings
            self.settings = get_settings()
        except Exception:
            self.settings = None
    
    def _build_ui(self):
        """Build the settings page UI with responsive design."""
        with ui.column().classes("w-full gap-4"):
            # Header section
            self._build_header_section()
            
            # Settings tabs
            self._build_settings_tabs()
    
    def _build_header_section(self):
        """Build the header section."""
        with ui.card().classes("w-full shadow-md border border-gray-200"):
            with ui.card_section().classes("w-full p-4"):
                with ui.row().classes("items-center justify-between w-full flex-wrap gap-4"):
                    # Left: Title
                    with ui.column().classes("gap-1 flex-1 min-w-0"):
                        ui.label("系统设置").classes("text-xl font-bold")
                        ui.label("配置API密钥、路径和系统参数").classes("text-sm text-gray-500")
                    
                    # Right: Action buttons
                    with ui.row().classes("gap-2"):
                        ui.button(
                            "返回首页",
                            icon="home",
                            on_click=lambda: ui.navigate.to("/")
                        ).props("outline").tooltip("返回首页")
    
    def _build_settings_tabs(self):
        """Build the settings tabs with different configuration sections."""
        with ui.tabs().classes("w-full") as tabs:
            ui.tab("API设置", icon="key")
            ui.tab("路径设置", icon="folder")
            ui.tab("系统设置", icon="settings")
            ui.tab("关于", icon="info")
        
        with ui.tab_panels(tabs, value="API设置").classes("w-full mt-2"):
            with ui.tab_panel("API设置"):
                self._build_api_settings()
            
            with ui.tab_panel("路径设置"):
                self._build_path_settings()
            
            with ui.tab_panel("系统设置"):
                self._build_system_settings()
            
            with ui.tab_panel("关于"):
                self._build_about_section()
    
    def _build_api_settings(self):
        """Build the API settings section."""
        with ui.card().classes("w-full shadow-md border border-gray-200"):
            with ui.card_section().classes("w-full p-4"):
                ui.label("API设置").classes("text-lg font-bold mb-4")
                
                # API keys form
                with ui.column().classes("gap-4 w-full"):
                    # DeepSeek API key
                    deepseek_key = ui.input(
                        label="DeepSeek API Key",
                        placeholder="输入DeepSeek API密钥",
                        password=True,
                        password_toggle_button=True
                    ).classes("w-full").props("outlined")
                    
                    # DeepSeek Base URL
                    deepseek_url = ui.input(
                        label="DeepSeek Base URL",
                        placeholder="输入DeepSeek API基础URL"
                    ).classes("w-full").props("outlined")
                    
                    # Semantic Scholar API key
                    semantic_scholar_key = ui.input(
                        label="Semantic Scholar API Key",
                        placeholder="输入Semantic Scholar API密钥",
                        password=True,
                        password_toggle_button=True
                    ).classes("w-full").props("outlined")
                    
                    # Tavily API key
                    tavily_key = ui.input(
                        label="Tavily API Key",
                        placeholder="输入Tavily API密钥",
                        password=True,
                        password_toggle_button=True
                    ).classes("w-full").props("outlined")
                    
                    # Load current values if available
                    if self.settings:
                        deepseek_key.value = self.settings.deepseek_api_key or ""
                        deepseek_url.value = self.settings.deepseek_base_url or ""
                        semantic_scholar_key.value = self.settings.semantic_scholar_api_key or ""
                        tavily_key.value = self.settings.tavily_api_key or ""
                    
                    # Save button
                    async def save_api_settings():
                        try:
                            from ideaspark.config.settings import Settings
                            Settings.save_to_env({
                                "DEEPSEEK_API_KEY": deepseek_key.value or "",
                                "DEEPSEEK_BASE_URL": deepseek_url.value or "",
                                "SEMANTIC_SCHOLAR_API_KEY": semantic_scholar_key.value or "",
                                "TAVILY_API_KEY": tavily_key.value or ""
                            })
                            # Reload settings
                            self._load_settings()
                            ui.notify("API设置已保存", type="positive")
                        except Exception as e:
                            ui.notify(f"保存失败: {e}", type="negative")
                    
                    ui.button(
                        "保存API设置", 
                        icon="save", 
                        on_click=save_api_settings
                    ).props("color=primary unelevated").classes("mt-2")
                    
                    # 测试连接按钮
                    async def test_api_connection():
                        """测试 DeepSeek API Key 是否有效"""
                        key = deepseek_key.value
                        url = deepseek_url.value
                        if not key:
                            ui.notify("请先输入 API Key", type="warning")
                            return
                        try:
                            from ideaspark.llm.deepseek import DeepSeekClient
                            from ideaspark.llm.base import Message
                            client = DeepSeekClient(
                                api_key=key,
                                base_url=url or None,
                            )
                            await run.io_bound(
                                client.chat,
                                [Message(role="user", content="Hi")],
                                max_tokens=5,
                            )
                            ui.notify("API 连接成功！", type="positive")
                        except Exception as e:
                            ui.notify(f"连接失败: {e}", type="negative")
                    
                    ui.button(
                        "测试连接",
                        icon="wifi_tethering",
                        on_click=test_api_connection
                    ).props("outline dense").classes("ml-2 mt-1")
    
    def _build_path_settings(self):
        """Build the path settings section."""
        with ui.card().classes("w-full shadow-md border border-gray-200"):
            with ui.card_section().classes("w-full p-4"):
                ui.label("路径设置").classes("text-lg font-bold mb-4")
                
                # Paths form
                with ui.column().classes("gap-4 w-full"):
                    # Data directory
                    data_dir = ui.input(
                        label="数据目录",
                        placeholder="输入数据存储目录路径"
                    ).classes("w-full").props("outlined")
                    
                    # Experiments directory
                    experiments_dir = ui.input(
                        label="实验输出目录",
                        placeholder="输入实验输出目录路径"
                    ).classes("w-full").props("outlined")
                    
                    # Log directory
                    log_dir = ui.input(
                        label="日志目录",
                        placeholder="输入日志目录路径"
                    ).classes("w-full").props("outlined")
                    
                    # Load current values if available
                    if self.settings:
                        if self.settings.data_dir:
                            data_dir.value = str(self.settings.data_dir)
                        if self.settings.experiments_dir:
                            experiments_dir.value = str(self.settings.experiments_dir)
                        if self.settings.log_dir:
                            log_dir.value = str(self.settings.log_dir)
                    
                    # Save button
                    async def save_path_settings():
                        try:
                            from ideaspark.config.settings import Settings
                            Settings.save_to_env({
                                "DATA_DIR": data_dir.value or "",
                                "EXPERIMENTS_DIR": experiments_dir.value or "",
                                "LOG_DIR": log_dir.value or ""
                            })
                            # Reload settings
                            self._load_settings()
                            ui.notify("路径设置已保存", type="positive")
                        except Exception as e:
                            ui.notify(f"保存失败: {e}", type="negative")
                    
                    ui.button(
                        "保存路径设置", 
                        icon="save", 
                        on_click=save_path_settings
                    ).props("color=primary unelevated").classes("mt-2")
    
    def _build_system_settings(self):
        """Build the system settings section."""
        with ui.card().classes("w-full shadow-md border border-gray-200"):
            with ui.card_section().classes("w-full p-4"):
                ui.label("系统设置").classes("text-lg font-bold mb-4")
                
                # System settings form
                with ui.column().classes("gap-4 w-full"):
                    # LLM model selection
                    # 仅这两个是当前 DeepSeek API 提供的有效模型：
                    # deepseek-v4-pro（推理最强，启用 thinking 模式）、deepseek-v4-flash（更快更便宜）
                    llm_model = ui.select(
                        label="LLM模型",
                        options={
                            "deepseek-v4-pro": "deepseek-v4-pro（推理最强，默认）",
                            "deepseek-v4-flash": "deepseek-v4-flash（更快更便宜）",
                        },
                        value="deepseek-v4-pro"
                    ).classes("w-full").props("outlined")

                    # Multi-LLM Configuration Section
                    with ui.expansion("任务模型分配", icon="route").classes("w-full"):
                        ui.label("为不同类型的任务指定最适合的模型。留空则使用上方的默认模型。").classes("text-sm text-gray-500 mb-2")

                        reasoning_model = ui.input(
                            label="推理任务模型 (评审/决策/评估)",
                            placeholder="例如: deepseek-v4-pro"
                        ).classes("w-full").props("outlined")

                        creative_model = ui.input(
                            label="创意任务模型 (构思/写作)",
                            placeholder="例如: deepseek-v4-pro"
                        ).classes("w-full").props("outlined")

                        coding_model = ui.input(
                            label="编码任务模型 (代码检查/脚手架)",
                            placeholder="例如: deepseek-v4-pro"
                        ).classes("w-full").props("outlined")

                        general_model = ui.input(
                            label="通用任务模型 (翻译/格式化)",
                            placeholder="例如: deepseek-v4-flash"
                        ).classes("w-full").props("outlined")

                        fast_model = ui.input(
                            label="快速任务模型 (claim提取/快速验证)",
                            placeholder="例如: deepseek-v4-flash"
                        ).classes("w-full").props("outlined")

                        # Warning when fast_model is not configured
                        fast_model_warning = ui.label("").classes("text-sm")
                        def _check_fast_model():
                            if not fast_model.value:
                                fast_model_warning.text = "⚠️ 未配置快速模型，claim提取和快速验证仍在使用主模型，会显著增加耗时"
                                fast_model_warning.classes(replace="text-sm text-orange-500 font-medium")
                            else:
                                fast_model_warning.text = "✓ 快速模型已配置"
                                fast_model_warning.classes(replace="text-sm text-green-600")
                        fast_model.on("update:model-value", _check_fast_model)

                    # Max iterations
                    max_iterations = ui.number(
                        label="最大迭代次数",
                        value=10,
                        min=1,
                        max=100,
                        step=1
                    ).classes("w-full").props("outlined")
                    
                    # Score threshold
                    score_threshold = ui.number(
                        label="评分阈值",
                        value=4.0,
                        min=1.0,
                        max=5.0,
                        step=0.1
                    ).classes("w-full").props("outlined")

                    # Verification runtime thresholds (power-user knobs, env-backed)
                    with ui.expansion("验证系统阈值", icon="verified").classes("w-full"):
                        ui.label(
                            "控制基于证据的多轮验证流程。数值越严格，想法越难通过验证。"
                        ).classes("text-sm text-gray-500 mb-2")

                        verification_max_rounds = ui.number(
                            label="最大验证轮次",
                            value=2, min=1, max=10, step=1,
                        ).classes("w-full").props("outlined").tooltip(
                            "每个想法的最大验证-优化循环次数（越大越慢）"
                        )
                        verification_novelty_threshold = ui.number(
                            label="新颖性置信度阈值",
                            value=0.75, min=0.0, max=1.0, step=0.05,
                        ).classes("w-full").props("outlined").tooltip(
                            "novelty_confidence 通过阈值（0-1）"
                        )
                        verification_feasibility_threshold = ui.number(
                            label="可行性置信度阈值",
                            value=0.8, min=0.0, max=1.0, step=0.05,
                        ).classes("w-full").props("outlined").tooltip(
                            "feasibility_confidence 通过阈值（0-1）"
                        )
                        verification_contradiction_max = ui.number(
                            label="矛盾比例上限",
                            value=0.3, min=0.0, max=1.0, step=0.05,
                        ).classes("w-full").props("outlined").tooltip(
                            "contradiction_ratio 最大容忍值（越低越严格）"
                        )
                        verification_search_budget = ui.number(
                            label="验证搜索预算",
                            value=30, min=1, max=200, step=1,
                        ).classes("w-full").props("outlined").tooltip(
                            "验证阶段允许的检索 API 调用次数上限"
                        )
                    
                    # Load current values if available
                    if self.settings:
                        llm_model.value = self.settings.deepseek_model or "deepseek-v4-pro"
                        reasoning_model.value = self.settings.reasoning_model or ""
                        creative_model.value = self.settings.creative_model or ""
                        coding_model.value = self.settings.coding_model or ""
                        general_model.value = self.settings.general_model or ""
                        fast_model.value = self.settings.fast_model or ""
                        max_iterations.value = self.settings.max_iterations or 10
                        score_threshold.value = self.settings.score_threshold or 4.0
                        verification_max_rounds.value = self.settings.verification_max_rounds
                        verification_novelty_threshold.value = self.settings.verification_novelty_threshold
                        verification_feasibility_threshold.value = self.settings.verification_feasibility_threshold
                        verification_contradiction_max.value = self.settings.verification_contradiction_max
                        verification_search_budget.value = self.settings.verification_search_budget
                        # Trigger fast_model warning check
                        _check_fast_model()
                    # Save button
                    async def save_system_settings():
                        try:
                            from ideaspark.config.settings import Settings
                            Settings.save_to_env({
                                "DEEPSEEK_MODEL": llm_model.value or "deepseek-v4-pro",
                                "REASONING_MODEL": reasoning_model.value or "",
                                "CREATIVE_MODEL": creative_model.value or "",
                                "CODING_MODEL": coding_model.value or "",
                                "GENERAL_MODEL": general_model.value or "",
                                "FAST_MODEL": fast_model.value or "",
                                "MAX_ITERATIONS": str(int(max_iterations.value)),
                                "SCORE_THRESHOLD": str(float(score_threshold.value)),
                                "VERIFICATION_MAX_ROUNDS": str(int(verification_max_rounds.value)),
                                "VERIFICATION_NOVELTY_THRESHOLD": str(float(verification_novelty_threshold.value)),
                                "VERIFICATION_FEASIBILITY_THRESHOLD": str(float(verification_feasibility_threshold.value)),
                                "VERIFICATION_CONTRADICTION_MAX": str(float(verification_contradiction_max.value)),
                                "VERIFICATION_SEARCH_BUDGET": str(int(verification_search_budget.value)),

                            })
                            # Reload settings
                            self._load_settings()
                            ui.notify("系统设置已保存", type="positive")
                        except Exception as e:
                            ui.notify(f"保存失败: {e}", type="negative")
                    
                    ui.button(
                        "保存系统设置", 
                        icon="save", 
                        on_click=save_system_settings
                    ).props("color=primary unelevated").classes("mt-2")

    def _build_about_section(self):
        """Build the about section."""
        with ui.card().classes("w-full shadow-md border border-gray-200"):
            with ui.card_section().classes("w-full p-4"):
                ui.label("关于IdeaSpark").classes("text-lg font-bold mb-4")
                
                with ui.column().classes("gap-4 w-full"):
                    # Logo and title
                    with ui.row().classes("items-center gap-3 mb-4"):
                        ui.icon("science", size="lg").classes("text-primary")
                        ui.label("IdeaSpark - 遥感深度学习研究助手").classes("text-xl font-bold")
                    
                    # Version info
                    ui.label("版本: 1.2.0").classes("text-gray-600")
                    
                    # Description
                    ui.label(
                        """IdeaSpark是一个遥感深度学习研究助手，
通过AI驱动的多Agent协作工作流，为遥感领域研究人员提供创新研究想法生成
和可执行实验方案设计等功能。"""
                    ).classes("text-gray-600 whitespace-pre-line")
                    
                    # Features
                    ui.label("核心功能:").classes("font-medium mt-2")
                    with ui.column().classes("pl-4 gap-1"):
                        ui.label("• 智能创意生成与评估").classes("text-gray-600")
                        ui.label("• 实验方案自动设计").classes("text-gray-600")
                        ui.label("• 双重知识源策略支持").classes("text-gray-600")
                        ui.label("• 多轮迭代优化").classes("text-gray-600")
                    
                    # Links
                    with ui.row().classes("gap-4 mt-4"):
                        ui.button(
                            "查看文档",
                            icon="description",
                            on_click=lambda: ui.run_javascript(
                                'window.open("https://github.com/Wickaninnish/IdeaSpark#readme", "_blank")'
                            ),
                        ).props("outline").tooltip("在浏览器中打开项目 README 文档")
                        ui.button(
                            "报告问题",
                            icon="bug_report",
                            on_click=lambda: ui.run_javascript(
                                'window.open("https://github.com/Wickaninnish/IdeaSpark/issues/new", "_blank")'
                            ),
                        ).props("outline").tooltip("在 GitHub 上提交问题反馈")
