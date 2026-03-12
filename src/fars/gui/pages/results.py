"""Results page component for IRIS GUI - Display research outputs.

Dashboard-style UI with modern card layouts and data visualization.
"""

import json
from typing import Optional, List, Dict, Any

from nicegui import app, ui

from fars.pipeline.checkpoint_manager import CheckpointManager


# ============================================================================
# Design Tokens - 设计系统常量
# ============================================================================

class DesignTokens:
    """Design system tokens for consistent UI styling."""
    
    # 主色系 - 科技蓝
    PRIMARY = "#3b82f6"
    PRIMARY_DARK = "#1d4ed8"
    PRIMARY_LIGHT = "#dbeafe"
    PRIMARY_BG = "#eff6ff"
    
    # 语义色
    SUCCESS = "#10b981"
    SUCCESS_BG = "#d1fae5"
    WARNING = "#f59e0b"
    WARNING_BG = "#fef3c7"
    DANGER = "#ef4444"
    DANGER_BG = "#fee2e2"
    INFO = "#06b6d4"
    INFO_BG = "#cffafe"
    
    # 中性色
    GRAY_50 = "#f9fafb"
    GRAY_100 = "#f3f4f6"
    GRAY_200 = "#e5e7eb"
    GRAY_400 = "#9ca3af"
    GRAY_500 = "#6b7280"
    GRAY_600 = "#4b5563"
    GRAY_700 = "#374151"
    GRAY_900 = "#111827"
    
    # 复杂度颜色映射
    COMPLEXITY_COLORS = {
        "Low": ("#10b981", "#d1fae5"),      # green
        "Medium": ("#f59e0b", "#fef3c7"),   # yellow
        "High": ("#ef4444", "#fee2e2"),     # red
    }


class ResultsPage:
    """Results page component for viewing research outputs.
    
    Features:
    - Dashboard-style layout with metric cards
    - Code feasibility analysis tab
    - Modern card-based UI design
    - Data visualization components
    """
    
    def __init__(self):
        self.checkpoint_mgr = CheckpointManager()
        self.selected_checkpoint_id: Optional[str] = None
        self.selected_state: Optional[dict] = None
        self.detail_container: Optional[ui.column] = None
        self.checkpoint_list_container: Optional[ui.column] = None
        self.tokens = DesignTokens()
        
        # 注入自定义CSS样式
        self._inject_custom_styles()
        self._build_ui()
        
        # Check if a checkpoint was pre-selected
        preselected = app.storage.user.get("selected_checkpoint")
        if preselected:
            app.storage.user.pop("selected_checkpoint", None)
            ui.timer(0.1, lambda: self._load_checkpoint(preselected), once=True)
    
    def _inject_custom_styles(self):
        """Inject custom CSS for dashboard styling."""
        ui.add_head_html('''
        <style>
            /* 仪表盘卡片样式 */
            .dashboard-card {
                background: white;
                border-radius: 12px;
                box-shadow: 0 1px 3px rgba(0,0,0,0.1);
                transition: all 0.2s ease;
            }
            .dashboard-card:hover {
                box-shadow: 0 4px 12px rgba(0,0,0,0.15);
                transform: translateY(-2px);
            }
            
            /* 指标卡片样式 */
            .metric-card {
                background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
                border-radius: 12px;
                padding: 20px;
                text-align: center;
                border: 1px solid #e2e8f0;
            }
            .metric-value {
                font-size: 2rem;
                font-weight: 700;
                color: #1e293b;
            }
            .metric-label {
                font-size: 0.875rem;
                color: #64748b;
                margin-top: 4px;
            }
            
            /* 状态横幅 */
            .status-banner {
                border-radius: 12px;
                padding: 16px 24px;
                display: flex;
                align-items: center;
                gap: 16px;
            }
            .status-banner.success {
                background: linear-gradient(135deg, #d1fae5 0%, #a7f3d0 100%);
                border: 1px solid #6ee7b7;
            }
            .status-banner.danger {
                background: linear-gradient(135deg, #fee2e2 0%, #fecaca 100%);
                border: 1px solid #fca5a5;
            }
            
            /* 模块标签 */
            .module-tag {
                background: #eff6ff;
                color: #1d4ed8;
                padding: 6px 12px;
                border-radius: 6px;
                font-size: 0.75rem;
                font-family: monospace;
                border: 1px solid #bfdbfe;
            }
            
            /* 依赖项列表 */
            .dependency-item {
                display: flex;
                align-items: center;
                justify-content: space-between;
                padding: 12px 16px;
                background: #f8fafc;
                border-radius: 8px;
                margin-bottom: 8px;
                border-left: 3px solid #3b82f6;
            }
            
            /* 实现步骤 */
            .step-item {
                display: flex;
                gap: 12px;
                padding: 12px 0;
                border-bottom: 1px solid #f1f5f9;
            }
            .step-number {
                width: 28px;
                height: 28px;
                background: #3b82f6;
                color: white;
                border-radius: 50%;
                display: flex;
                align-items: center;
                justify-content: center;
                font-weight: 600;
                font-size: 0.875rem;
                flex-shrink: 0;
            }
            
            /* 评分仪表 */
            .score-gauge {
                position: relative;
                width: 80px;
                height: 80px;
            }
            
            /* 检查点列表项 */
            .checkpoint-item {
                transition: all 0.2s ease;
                border-left: 3px solid transparent;
            }
            .checkpoint-item:hover {
                background: #f8fafc;
                border-left-color: #3b82f6;
            }
            .checkpoint-item.selected {
                background: #eff6ff;
                border-left-color: #3b82f6;
            }
            
            /* Tab 样式增强 */
            .q-tab--active {
                background: rgba(59, 130, 246, 0.1) !important;
            }
        </style>
        ''')
    
    def _build_ui(self):
        """Build the results page UI with dashboard style."""
        with ui.column().classes("w-full max-w-7xl mx-auto p-6 gap-6"):
            # Header - 仪表盘风格页头
            with ui.card().classes("w-full dashboard-card"):
                with ui.card_section().classes("w-full"):
                    with ui.row().classes("items-center gap-4"):
                        with ui.element('div').classes('p-3 rounded-xl').style('background: linear-gradient(135deg, #3b82f6, #1d4ed8)'):
                            ui.icon("analytics", size="md").classes("text-white")
                        with ui.column().classes("gap-1"):
                            ui.label("研究结果仪表盘").classes("text-2xl font-bold text-gray-900")
                            ui.label("查看已保存的研究成果，包括创意、评审、代码可行性、实验计划和论文草稿").classes("text-gray-500")
            
            # Main content: two columns
            with ui.row().classes("w-full gap-6"):
                # Left: Checkpoint list - 优化样式
                with ui.card().classes("dashboard-card").style("width: 320px; min-width: 320px;"):
                    with ui.card_section().classes("w-full"):
                        with ui.row().classes("items-center justify-between w-full mb-4"):
                            with ui.row().classes("items-center gap-2"):
                                ui.icon("folder_open", size="sm").classes("text-blue-500")
                                ui.label("研究记录").classes("text-lg font-bold")
                            ui.button(icon="refresh", on_click=self._refresh_list).props("flat round size=sm color=primary")
                        
                        self.checkpoint_list_container = ui.column().classes("w-full gap-2")
                        self._refresh_list()
                
                # Right: Detail panel - 扩展宽度
                with ui.card().classes("flex-1 dashboard-card"):
                    with ui.card_section().classes("w-full"):
                        self.detail_container = ui.column().classes("w-full")
                        self._show_empty_detail()
    
    def _refresh_list(self):
        """Refresh the checkpoint list with enhanced styling."""
        if self.checkpoint_list_container is None:
            return
        
        self.checkpoint_list_container.clear()
        
        with self.checkpoint_list_container:
            checkpoints = self.checkpoint_mgr.list_checkpoints()
            
            if not checkpoints:
                with ui.column().classes("w-full items-center py-8"):
                    ui.icon("inbox", size="xl").classes("text-gray-300")
                    ui.label("暂无研究记录").classes("text-gray-400 mt-2")
                return
            
            # 显示记录数量
            ui.label(f"共 {len(checkpoints)} 条记录").classes("text-xs text-gray-400 mb-2")
            
            for idx, cp in enumerate(checkpoints):
                cp_id = cp.get("checkpoint_id", "unknown")
                timestamp = cp.get("timestamp", "")
                
                # Format timestamp for display
                display_time = timestamp[:19].replace("T", " ") if timestamp else ""
                
                # 判断是否选中
                is_selected = cp_id == self.selected_checkpoint_id
                item_classes = "w-full cursor-pointer checkpoint-item rounded-lg p-3"
                if is_selected:
                    item_classes += " selected"
                
                with ui.element('div').classes(item_classes).on("click", lambda c=cp_id: self._load_checkpoint(c)):
                    with ui.row().classes("items-center justify-between w-full"):
                        with ui.column().classes("gap-1"):
                            with ui.row().classes("items-center gap-2"):
                                ui.icon("description", size="xs").classes("text-blue-500")
                                # 使用更简洁的ID显示
                                short_id = cp_id.split('_')[-1][:8] if '_' in cp_id else cp_id[:8]
                                ui.label(f"#{idx + 1} {short_id}").classes("font-medium text-sm text-gray-800")
                            ui.label(display_time).classes("text-xs text-gray-400 ml-5")
                        ui.icon("chevron_right", size="xs").classes("text-gray-300")
    
    def _show_empty_detail(self):
        """Show empty state in detail panel with enhanced styling."""
        if self.detail_container is None:
            return
        
        self.detail_container.clear()
        with self.detail_container:
            with ui.column().classes("w-full items-center justify-center py-16"):
                # 装饰性图标
                with ui.element('div').classes('p-6 rounded-full').style('background: linear-gradient(135deg, #f1f5f9, #e2e8f0)'):
                    ui.icon("dashboard", size="xl").classes("text-gray-300")
                ui.label("选择一个研究记录查看详情").classes("text-gray-400 mt-4 text-lg")
                ui.label("点击左侧列表中的项目开始浏览").classes("text-gray-300 text-sm mt-1")
    
    def _load_checkpoint(self, checkpoint_id: str):
        """Load and display a checkpoint."""
        try:
            self.selected_checkpoint_id = checkpoint_id
            self.selected_state = self.checkpoint_mgr.load(checkpoint_id)
            self._render_detail()
        except Exception as e:
            ui.notify(f"加载失败: {e}", type="negative")
    
    def _render_detail(self):
        """Render the detail panel with selected checkpoint data."""
        if self.detail_container is None or self.selected_state is None:
            return
        
        self.detail_container.clear()
        state = self.selected_state
        
        with self.detail_container:
            # Header with actions - 仪表盘风格头部
            with ui.row().classes("items-center justify-between w-full mb-6"):
                with ui.row().classes("items-center gap-3"):
                    with ui.element('div').classes('p-2 rounded-lg').style('background: #eff6ff'):
                        ui.icon("insights", size="sm").classes("text-blue-600")
                    with ui.column().classes("gap-0"):
                        ui.label("研究详情").classes("text-lg font-bold text-gray-900")
                        ui.label(f"ID: {self.selected_checkpoint_id[:20]}...").classes("text-xs text-gray-400")
                with ui.row().classes("gap-2"):
                    ui.button("导出 JSON", icon="download", on_click=self._export_json).props("flat size=sm color=primary")
                    ui.button("删除", icon="delete", on_click=self._delete_checkpoint).props("flat size=sm color=negative")
            
            # Tabs for different sections - 增加代码可行性 Tab
            with ui.tabs().classes("w-full") as tabs:
                idea_tab = ui.tab("创意", icon="lightbulb")
                review_tab = ui.tab("评审", icon="rate_review")
                feasibility_tab = ui.tab("代码可行性", icon="code")  # 新增 Tab
                plan_tab = ui.tab("实验计划", icon="science")
                paper_tab = ui.tab("论文", icon="article")
            
            with ui.tab_panels(tabs, value=idea_tab).classes("w-full"):
                # Idea panel
                with ui.tab_panel(idea_tab):
                    self._render_idea_section(state)
                
                # Review panel
                with ui.tab_panel(review_tab):
                    self._render_review_section(state)
                
                # Code Feasibility panel - 新增
                with ui.tab_panel(feasibility_tab):
                    self._render_feasibility_section(state)
                
                # Plan panel
                with ui.tab_panel(plan_tab):
                    self._render_plan_section(state)
                
                # Paper panel
                with ui.tab_panel(paper_tab):
                    self._render_paper_section(state)
    
    def _render_idea_section(self, state: dict):
        """Render the idea proposal section with dashboard style."""
        idea = state.get("current_idea") or state.get("idea")
        
        if not idea:
            with ui.column().classes("w-full items-center py-12"):
                with ui.element('div').classes('p-4 rounded-full').style('background: #fef3c7'):
                    ui.icon("lightbulb", size="lg").classes("text-amber-300")
                ui.label("暂无创意数据").classes("text-gray-400 mt-4")
            return
        
        # Handle both dict and object
        if hasattr(idea, "to_dict"):
            idea = idea.to_dict()
        
        with ui.column().classes("w-full gap-6"):
            # Title Banner - 创意标题横幅
            title = idea.get("title", "未命名创意")
            with ui.element('div').classes('w-full p-6 rounded-xl').style('background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%); border: 1px solid #fcd34d'):
                with ui.row().classes("items-center gap-4"):
                    with ui.element('div').classes('p-3 rounded-xl').style('background: rgba(255,255,255,0.8)'):
                        ui.icon("lightbulb", size="lg").classes("text-amber-500")
                    with ui.column().classes("gap-1 flex-1"):
                        ui.label("研究创意").classes("text-sm text-amber-700")
                        ui.label(title).classes("text-xl font-bold text-gray-900")
            
            # Key info metric cards - 关键信息指标卡片
            with ui.row().classes("w-full gap-4"):
                info_cards = [
                    ("痛点", idea.get("painpoint", "N/A"), "report_problem", "#ef4444", "#fee2e2"),
                    ("迁移方法", idea.get("transferred_method", "N/A"), "swap_horiz", "#3b82f6", "#dbeafe"),
                    ("来源领域", idea.get("source_domain", "N/A"), "domain", "#8b5cf6", "#ede9fe"),
                ]
                
                for label, value, icon, color, bg in info_cards:
                    with ui.card().classes("flex-1 dashboard-card"):
                        with ui.card_section().classes("p-4"):
                            with ui.row().classes("items-center gap-3 mb-3"):
                                with ui.element('div').classes('p-2 rounded-lg').style(f'background: {bg}'):
                                    ui.icon(icon, size="sm").style(f"color: {color}")
                                ui.label(label).classes("text-sm font-medium text-gray-500")
                            ui.label(value[:80] + "..." if len(str(value)) > 80 else value).classes("text-gray-800 font-medium")
            
            # Hypothesis Card - 研究假设卡片
            with ui.card().classes("w-full dashboard-card"):
                with ui.card_section().classes("p-4"):
                    with ui.row().classes("items-center gap-2 mb-4"):
                        with ui.element('div').classes('p-2 rounded-lg').style('background: #dbeafe'):
                            ui.icon("psychology", size="sm").classes("text-blue-500")
                        ui.label("研究假设").classes("text-lg font-bold text-gray-800")
                    with ui.element('div').classes('p-4 rounded-lg').style('background: #f8fafc; border-left: 4px solid #3b82f6'):
                        ui.label(idea.get("hypothesis", "N/A")).classes("whitespace-pre-wrap text-gray-700")
            
            # Expected Gain Card - 预期收益卡片
            with ui.card().classes("w-full dashboard-card"):
                with ui.card_section().classes("p-4"):
                    with ui.row().classes("items-center gap-2 mb-4"):
                        with ui.element('div').classes('p-2 rounded-lg').style('background: #d1fae5'):
                            ui.icon("trending_up", size="sm").classes("text-green-500")
                        ui.label("预期收益").classes("text-lg font-bold text-gray-800")
                    with ui.element('div').classes('p-4 rounded-lg').style('background: #f8fafc; border-left: 4px solid #10b981'):
                        ui.label(idea.get("expected_gain", "N/A")).classes("whitespace-pre-wrap text-gray-700")
            
            # Key Components Card - 关键组件卡片
            components = idea.get("key_components", [])
            if components:
                with ui.card().classes("w-full dashboard-card"):
                    with ui.card_section().classes("p-4"):
                        with ui.row().classes("items-center justify-between mb-4"):
                            with ui.row().classes("items-center gap-2"):
                                with ui.element('div').classes('p-2 rounded-lg').style('background: #e0e7ff'):
                                    ui.icon("widgets", size="sm").classes("text-indigo-500")
                                ui.label("关键组件").classes("text-lg font-bold text-gray-800")
                            ui.badge(str(len(components))).props("color=indigo")
                        
                        with ui.element('div').classes('grid grid-cols-2 gap-3'):
                            for comp in components:
                                with ui.element('div').classes('flex items-center gap-2 p-3 rounded-lg').style('background: #f8fafc'):
                                    ui.icon("check_circle", size="xs").classes("text-green-500")
                                    ui.label(comp).classes("text-sm text-gray-700")
    
    def _render_review_section(self, state: dict):
        """Render the review result section with dashboard style."""
        review = state.get("review_result") or state.get("review")
        
        if not review:
            with ui.column().classes("w-full items-center py-12"):
                with ui.element('div').classes('p-4 rounded-full').style('background: #dbeafe'):
                    ui.icon("rate_review", size="lg").classes("text-blue-300")
                ui.label("暂无评审数据").classes("text-gray-400 mt-4")
            return
        
        if hasattr(review, "to_dict"):
            review = review.to_dict()
        
        with ui.column().classes("w-full gap-6"):
            # 综合评分横幅 - Overall Score Banner
            overall = review.get("overall_score", 0)
            decision = review.get("decision", "Unknown")
            
            decision_config = {
                "Accept": ("#10b981", "#d1fae5", "check_circle", "接受"),
                "Revise": ("#f59e0b", "#fef3c7", "edit", "需修改"),
                "Reject": ("#ef4444", "#fee2e2", "cancel", "拒绝"),
            }
            dec_color, dec_bg, dec_icon, dec_text = decision_config.get(
                decision, ("#6b7280", "#f3f4f6", "help", decision)
            )
            
            with ui.element('div').classes('w-full p-6 rounded-xl').style(f'background: linear-gradient(135deg, {dec_bg} 0%, {dec_bg}cc 100%); border: 1px solid {dec_color}40'):
                with ui.row().classes("items-center justify-between"):
                    with ui.row().classes("items-center gap-4"):
                        with ui.element('div').classes('p-3 rounded-xl').style('background: rgba(255,255,255,0.8)'):
                            ui.icon(dec_icon, size="lg").style(f"color: {dec_color}")
                        with ui.column().classes("gap-1"):
                            ui.label("评审结果").classes("text-sm text-gray-600")
                            ui.label(dec_text).classes("text-2xl font-bold").style(f"color: {dec_color}")
                    
                    # 综合评分圆环
                    with ui.column().classes("items-center"):
                        with ui.element('div').classes('relative flex items-center justify-center').style('width: 80px; height: 80px'):
                            # 圆形进度背景
                            progress_pct = (overall / 5) * 100
                            ui.element('div').classes('absolute inset-0 rounded-full').style(
                                f'background: conic-gradient({dec_color} {progress_pct}%, #e5e7eb {progress_pct}%);'
                            )
                            ui.element('div').classes('absolute inset-1 rounded-full bg-white flex items-center justify-center')
                            with ui.element('div').classes('absolute inset-2 rounded-full bg-white flex items-center justify-center'):
                                ui.label(f"{overall:.1f}").classes("text-2xl font-bold text-gray-800")
                        ui.label("/5 分").classes("text-xs text-gray-500 mt-1")
            
            # 分项评分卡片 - Score Cards
            with ui.row().classes("w-full gap-4"):
                scores = [
                    ("新颖性", review.get("novelty_score", 0), "lightbulb", "#f59e0b", "#fef3c7"),
                    ("可行性", review.get("feasibility_score", 0), "build", "#3b82f6", "#dbeafe"),
                    ("影响力", review.get("impact_score", 0), "trending_up", "#10b981", "#d1fae5"),
                    ("实验性", review.get("experiment_score", 0), "science", "#8b5cf6", "#ede9fe"),
                ]
                
                for name, score, icon, color, bg in scores:
                    with ui.element('div').classes('flex-1 metric-card'):
                        with ui.column().classes("items-center gap-2"):
                            with ui.element('div').classes('p-2 rounded-lg').style(f'background: {bg}'):
                                ui.icon(icon, size="md").style(f"color: {color}")
                            ui.label(name).classes("text-sm text-gray-500")
                            # 进度条式评分
                            with ui.row().classes("items-center gap-2"):
                                with ui.element('div').classes('w-16 h-2 rounded-full').style('background: #e5e7eb'):
                                    ui.element('div').classes('h-full rounded-full').style(f'width: {score * 20}%; background: {color}')
                                ui.label(f"{score}").classes("text-lg font-bold text-gray-800")
            
            # 优缺点双栏布局
            with ui.row().classes("w-full gap-4"):
                # 优点
                strengths = review.get("strengths", [])
                with ui.card().classes("flex-1 dashboard-card"):
                    with ui.card_section().classes("p-4"):
                        with ui.row().classes("items-center justify-between mb-4"):
                            with ui.row().classes("items-center gap-2"):
                                with ui.element('div').classes('p-2 rounded-lg').style('background: #d1fae5'):
                                    ui.icon("thumb_up", size="sm").classes("text-green-500")
                                ui.label("优点").classes("text-lg font-bold text-gray-800")
                            if strengths:
                                ui.badge(str(len(strengths))).props("color=green")
                        
                        if strengths:
                            with ui.column().classes("gap-2"):
                                for s in strengths:
                                    with ui.element('div').classes('flex items-start gap-2 p-3 rounded-lg').style('background: #f0fdf4'):
                                        ui.icon("add_circle", size="xs").classes("text-green-500 mt-0.5")
                                        ui.label(s).classes("text-sm text-gray-700")
                        else:
                            ui.label("暂无优点记录").classes("text-gray-400")
                
                # 缺点
                weaknesses = review.get("weaknesses", [])
                with ui.card().classes("flex-1 dashboard-card"):
                    with ui.card_section().classes("p-4"):
                        with ui.row().classes("items-center justify-between mb-4"):
                            with ui.row().classes("items-center gap-2"):
                                with ui.element('div').classes('p-2 rounded-lg').style('background: #fee2e2'):
                                    ui.icon("thumb_down", size="sm").classes("text-red-500")
                                ui.label("缺点").classes("text-lg font-bold text-gray-800")
                            if weaknesses:
                                ui.badge(str(len(weaknesses))).props("color=red")
                        
                        if weaknesses:
                            with ui.column().classes("gap-2"):
                                for w in weaknesses:
                                    with ui.element('div').classes('flex items-start gap-2 p-3 rounded-lg').style('background: #fef2f2'):
                                        ui.icon("remove_circle", size="xs").classes("text-red-500 mt-0.5")
                                        ui.label(w).classes("text-sm text-gray-700")
                        else:
                            ui.label("暂无缺点记录").classes("text-gray-400")
            
            # 建议卡片
            suggestions = review.get("suggestions", [])
            if suggestions:
                with ui.card().classes("w-full dashboard-card"):
                    with ui.card_section().classes("p-4"):
                        with ui.row().classes("items-center justify-between mb-4"):
                            with ui.row().classes("items-center gap-2"):
                                with ui.element('div').classes('p-2 rounded-lg').style('background: #dbeafe'):
                                    ui.icon("tips_and_updates", size="sm").classes("text-blue-500")
                                ui.label("改进建议").classes("text-lg font-bold text-gray-800")
                            ui.badge(str(len(suggestions))).props("color=primary")
                        
                        with ui.column().classes("gap-2"):
                            for idx, sug in enumerate(suggestions, 1):
                                with ui.element('div').classes('flex items-start gap-3 p-3 rounded-lg').style('background: #f0f9ff'):
                                    ui.element('div').classes('step-number').style('background: #3b82f6').text(str(idx))
                                    ui.label(sug).classes("text-sm text-gray-700")
    
    def _render_feasibility_section(self, state: dict):
        """Render the code feasibility analysis section - 代码可行性分析.
        
        Displays:
        - is_feasible: 可行性判定
        - idea_id: 创意ID
        - available_modules: 可用模块列表
        - implementation_sketch: 实现概要
        - dependencies: 依赖项列表
        - estimated_complexity: 预估复杂度
        - notes: 备注
        """
        feasibility = state.get("code_feasibility") or state.get("feasibility")
        
        if not feasibility:
            # 空状态展示
            with ui.column().classes("w-full items-center py-12"):
                with ui.element('div').classes('p-4 rounded-full').style('background: #f1f5f9'):
                    ui.icon("code_off", size="lg").classes("text-gray-300")
                ui.label("暂无代码可行性分析数据").classes("text-gray-400 mt-4")
                ui.label("运行完整的研究流程后将自动生成").classes("text-gray-300 text-sm mt-1")
            return
        
        if hasattr(feasibility, "to_dict"):
            feasibility = feasibility.to_dict()
        
        # 获取数据
        is_feasible = feasibility.get("is_feasible", False)
        idea_id = feasibility.get("idea_id", "N/A")
        available_modules = feasibility.get("available_modules", [])
        implementation_sketch = feasibility.get("implementation_sketch", "")
        dependencies = feasibility.get("dependencies", [])
        complexity = feasibility.get("estimated_complexity", "Medium")
        notes = feasibility.get("notes", "")
        
        with ui.column().classes("w-full gap-6"):
            
            # ============================================================
            # 顶部状态横幅 - Status Banner
            # ============================================================
            status_class = "status-banner success" if is_feasible else "status-banner danger"
            status_icon = "check_circle" if is_feasible else "cancel"
            status_text = "可以实现" if is_feasible else "实现困难"
            status_color = "#10b981" if is_feasible else "#ef4444"
            
            with ui.element('div').classes(status_class):
                with ui.row().classes("items-center justify-between w-full"):
                    with ui.row().classes("items-center gap-4"):
                        ui.icon(status_icon, size="lg").style(f"color: {status_color}")
                        with ui.column().classes("gap-0"):
                            ui.label("可行性判定").classes("text-sm text-gray-600")
                            ui.label(status_text).classes("text-xl font-bold").style(f"color: {status_color}")
                    
                    with ui.row().classes("items-center gap-6"):
                        # 复杂度指示器
                        complexity_colors = {
                            "Low": ("#10b981", "#d1fae5"),
                            "Medium": ("#f59e0b", "#fef3c7"),
                            "High": ("#ef4444", "#fee2e2"),
                        }
                        comp_color, comp_bg = complexity_colors.get(complexity, ("#6b7280", "#f3f4f6"))
                        
                        with ui.column().classes("items-center"):
                            ui.label("复杂度").classes("text-xs text-gray-500")
                            with ui.element('div').classes('px-3 py-1 rounded-full').style(f"background: {comp_bg}"):
                                ui.label(complexity).classes("font-bold text-sm").style(f"color: {comp_color}")
                        
                        # Idea ID
                        with ui.column().classes("items-center"):
                            ui.label("Idea ID").classes("text-xs text-gray-500")
                            ui.label(idea_id).classes("font-mono text-sm text-gray-700")
            
            # ============================================================
            # 指标卡片行 - Metric Cards
            # ============================================================
            with ui.row().classes("w-full gap-4"):
                # 模块数量
                with ui.element('div').classes('flex-1 metric-card'):
                    with ui.column().classes("items-center gap-2"):
                        ui.icon("inventory_2", size="md").classes("text-blue-500")
                        ui.label(str(len(available_modules))).classes("metric-value text-blue-600")
                        ui.label("可用模块").classes("metric-label")
                
                # 依赖数量
                with ui.element('div').classes('flex-1 metric-card'):
                    with ui.column().classes("items-center gap-2"):
                        ui.icon("account_tree", size="md").classes("text-purple-500")
                        ui.label(str(len(dependencies))).classes("metric-value text-purple-600")
                        ui.label("依赖项").classes("metric-label")
                
                # 复杂度
                with ui.element('div').classes('flex-1 metric-card'):
                    with ui.column().classes("items-center gap-2"):
                        ui.icon("speed", size="md").style(f"color: {comp_color}")
                        ui.label(complexity).classes("metric-value").style(f"color: {comp_color}")
                        ui.label("预估复杂度").classes("metric-label")
            
            # ============================================================
            # 实现概要 - Implementation Sketch
            # ============================================================
            if implementation_sketch:
                with ui.card().classes("w-full dashboard-card"):
                    with ui.card_section().classes("p-4"):
                        with ui.row().classes("items-center gap-2 mb-4"):
                            ui.icon("description", size="sm").classes("text-blue-500")
                            ui.label("实现概要").classes("text-lg font-bold text-gray-800")
                        
                        # 解析并显示步骤
                        steps = self._parse_implementation_steps(implementation_sketch)
                        with ui.column().classes("w-full gap-0"):
                            for idx, step in enumerate(steps, 1):
                                with ui.element('div').classes('step-item'):
                                    ui.element('div').classes('step-number').text(str(idx))
                                    ui.label(step).classes("text-gray-700 flex-1")
            
            # ============================================================
            # 双栏布局: 可用模块 & 依赖项
            # ============================================================
            with ui.row().classes("w-full gap-4"):
                # 左侧: 可用模块
                with ui.card().classes("flex-1 dashboard-card"):
                    with ui.card_section().classes("p-4"):
                        with ui.row().classes("items-center justify-between mb-4"):
                            with ui.row().classes("items-center gap-2"):
                                ui.icon("inventory_2", size="sm").classes("text-blue-500")
                                ui.label("可用模块").classes("text-lg font-bold text-gray-800")
                            ui.badge(str(len(available_modules))).props("color=primary")
                        
                        if available_modules:
                            # 按包名分组显示
                            module_groups = self._group_modules(available_modules)
                            
                            with ui.column().classes("w-full gap-3 max-h-64 overflow-y-auto"):
                                for pkg_name, modules in module_groups.items():
                                    with ui.expansion(pkg_name, icon="folder").classes("w-full").props("dense"):
                                        with ui.element('div').classes('flex flex-wrap gap-2 p-2'):
                                            for mod in modules:
                                                with ui.element('span').classes('module-tag'):
                                                    ui.label(mod)
                        else:
                            ui.label("暂无可用模块").classes("text-gray-400")
                
                # 右侧: 依赖项
                with ui.card().classes("flex-1 dashboard-card"):
                    with ui.card_section().classes("p-4"):
                        with ui.row().classes("items-center justify-between mb-4"):
                            with ui.row().classes("items-center gap-2"):
                                ui.icon("account_tree", size="sm").classes("text-purple-500")
                                ui.label("依赖项").classes("text-lg font-bold text-gray-800")
                            ui.badge(str(len(dependencies))).props("color=purple")
                        
                        if dependencies:
                            with ui.column().classes("w-full gap-2 max-h-64 overflow-y-auto"):
                                for dep in dependencies:
                                    dep_info = self._parse_dependency(dep)
                                    with ui.element('div').classes('dependency-item'):
                                        with ui.row().classes("items-center gap-3"):
                                            ui.icon("extension", size="xs").classes("text-purple-400")
                                            with ui.column().classes("gap-0"):
                                                ui.label(dep_info['name']).classes("font-mono text-sm font-medium text-gray-800")
                                                if dep_info['version']:
                                                    ui.label(dep_info['version']).classes("text-xs text-gray-400")
                                        # 状态指示器 (示例: 绿色✓)
                                        ui.icon("check_circle", size="xs").classes("text-green-500")
                        else:
                            ui.label("暂无依赖项").classes("text-gray-400")
            
            # ============================================================
            # 备注 - Notes
            # ============================================================
            if notes:
                with ui.card().classes("w-full dashboard-card"):
                    with ui.card_section().classes("p-4"):
                        with ui.row().classes("items-center gap-2 mb-3"):
                            ui.icon("info", size="sm").classes("text-amber-500")
                            ui.label("备注").classes("text-lg font-bold text-gray-800")
                        
                        with ui.element('div').classes('p-4 rounded-lg').style('background: #fffbeb; border-left: 4px solid #f59e0b'):
                            ui.label(notes).classes("text-gray-700 whitespace-pre-wrap")
    
    def _parse_implementation_steps(self, sketch: str) -> List[str]:
        """Parse implementation sketch into steps."""
        # 尝试按数字编号分割
        import re
        steps = re.split(r'\d+\.\s*', sketch)
        steps = [s.strip() for s in steps if s.strip()]
        if not steps:
            steps = [sketch]
        return steps
    
    def _group_modules(self, modules: List[str]) -> Dict[str, List[str]]:
        """Group modules by package name."""
        groups: Dict[str, List[str]] = {}
        for mod in modules:
            if "::" in mod:
                pkg, path = mod.split("::", 1)
            else:
                parts = mod.split(".")
                pkg = parts[0] if parts else "other"
                path = mod
            
            if pkg not in groups:
                groups[pkg] = []
            groups[pkg].append(path)
        return groups
    
    def _parse_dependency(self, dep: str) -> Dict[str, str]:
        """Parse dependency string to extract name and version."""
        import re
        match = re.match(r'([a-zA-Z0-9_-]+)(.*)$', dep)
        if match:
            return {"name": match.group(1), "version": match.group(2) or ""}
        return {"name": dep, "version": ""}
    
    def _render_plan_section(self, state: dict):
        """Render the experiment plan section with dashboard style."""
        plan = state.get("experiment_plan") or state.get("plan")
        
        if not plan:
            with ui.column().classes("w-full items-center py-12"):
                with ui.element('div').classes('p-4 rounded-full').style('background: #e0e7ff'):
                    ui.icon("science", size="lg").classes("text-indigo-300")
                ui.label("暂无实验计划数据").classes("text-gray-400 mt-4")
            return
        
        if hasattr(plan, "to_dict"):
            plan = plan.to_dict()
        
        with ui.column().classes("w-full gap-6"):
            # 实验目标横幅 - Objective Banner
            objective = plan.get("objective", "N/A")
            with ui.element('div').classes('w-full p-6 rounded-xl').style('background: linear-gradient(135deg, #e0e7ff 0%, #c7d2fe 100%); border: 1px solid #a5b4fc'):
                with ui.row().classes("items-center gap-4"):
                    with ui.element('div').classes('p-3 rounded-xl').style('background: rgba(255,255,255,0.8)'):
                        ui.icon("science", size="lg").classes("text-indigo-500")
                    with ui.column().classes("gap-1 flex-1"):
                        ui.label("实验目标").classes("text-sm text-indigo-700")
                        ui.label(objective[:200] + "..." if len(str(objective)) > 200 else objective).classes("text-gray-800 font-medium")
            
            # 指标卡片: 数据集数量、配置项数量、步骤数量
            datasets = plan.get("datasets", [])
            training_config = plan.get("training_config", {})
            steps = plan.get("implementation_steps", [])
            
            with ui.row().classes("w-full gap-4"):
                with ui.element('div').classes('flex-1 metric-card'):
                    with ui.column().classes("items-center gap-2"):
                        ui.icon("storage", size="md").classes("text-cyan-500")
                        ui.label(str(len(datasets))).classes("metric-value text-cyan-600")
                        ui.label("数据集").classes("metric-label")
                
                with ui.element('div').classes('flex-1 metric-card'):
                    with ui.column().classes("items-center gap-2"):
                        ui.icon("tune", size="md").classes("text-indigo-500")
                        ui.label(str(len(training_config))).classes("metric-value text-indigo-600")
                        ui.label("配置项").classes("metric-label")
                
                with ui.element('div').classes('flex-1 metric-card'):
                    with ui.column().classes("items-center gap-2"):
                        ui.icon("format_list_numbered", size="md").classes("text-purple-500")
                        ui.label(str(len(steps))).classes("metric-value text-purple-600")
                        ui.label("实现步骤").classes("metric-label")
            
            # 双栏布局: 数据集 & 训练配置
            with ui.row().classes("w-full gap-4"):
                # 数据集卡片
                with ui.card().classes("flex-1 dashboard-card"):
                    with ui.card_section().classes("p-4"):
                        with ui.row().classes("items-center justify-between mb-4"):
                            with ui.row().classes("items-center gap-2"):
                                with ui.element('div').classes('p-2 rounded-lg').style('background: #cffafe'):
                                    ui.icon("storage", size="sm").classes("text-cyan-500")
                                ui.label("数据集").classes("text-lg font-bold text-gray-800")
                            if datasets:
                                ui.badge(str(len(datasets))).props("color=cyan")
                        
                        if datasets:
                            with ui.column().classes("gap-2"):
                                for ds in datasets:
                                    ds_name = ds.get('name', ds) if isinstance(ds, dict) else ds
                                    with ui.element('div').classes('flex items-center gap-2 p-3 rounded-lg').style('background: #f0fdfa'):
                                        ui.icon("folder", size="xs").classes("text-cyan-500")
                                        ui.label(ds_name).classes("text-sm text-gray-700 font-medium")
                        else:
                            ui.label("暂无数据集配置").classes("text-gray-400")
                
                # 训练配置卡片
                with ui.card().classes("flex-1 dashboard-card"):
                    with ui.card_section().classes("p-4"):
                        with ui.row().classes("items-center justify-between mb-4"):
                            with ui.row().classes("items-center gap-2"):
                                with ui.element('div').classes('p-2 rounded-lg').style('background: #e0e7ff'):
                                    ui.icon("tune", size="sm").classes("text-indigo-500")
                                ui.label("训练配置").classes("text-lg font-bold text-gray-800")
                        
                        if training_config:
                            with ui.element('div').classes('grid grid-cols-2 gap-3'):
                                for key, value in training_config.items():
                                    with ui.element('div').classes('p-3 rounded-lg').style('background: #f5f3ff'):
                                        ui.label(key).classes("text-xs text-indigo-400 font-medium")
                                        ui.label(str(value)).classes("text-sm text-gray-800 font-bold")
                        else:
                            ui.label("暂无训练配置").classes("text-gray-400")
            
            # 实现步骤卡片
            if steps:
                with ui.card().classes("w-full dashboard-card"):
                    with ui.card_section().classes("p-4"):
                        with ui.row().classes("items-center justify-between mb-4"):
                            with ui.row().classes("items-center gap-2"):
                                with ui.element('div').classes('p-2 rounded-lg').style('background: #ede9fe'):
                                    ui.icon("format_list_numbered", size="sm").classes("text-purple-500")
                                ui.label("实现步骤").classes("text-lg font-bold text-gray-800")
                            ui.badge(str(len(steps))).props("color=purple")
                        
                        with ui.column().classes("gap-0"):
                            for i, step in enumerate(steps, 1):
                                with ui.element('div').classes('step-item'):
                                    ui.element('div').classes('step-number').style('background: #8b5cf6').text(str(i))
                                    ui.label(step).classes("text-gray-700 flex-1")
            
            # Markdown 完整计划
            markdown_plan = plan.get("markdown_plan", "")
            if markdown_plan:
                with ui.card().classes("w-full dashboard-card"):
                    with ui.card_section().classes("p-4"):
                        with ui.expansion("完整计划 (Markdown)", icon="description").classes("w-full"):
                            ui.markdown(markdown_plan).classes("w-full")
    
    def _render_paper_section(self, state: dict):
        """Render the paper draft section with dashboard style."""
        paper = state.get("paper_draft") or state.get("paper")
        
        if not paper:
            with ui.column().classes("w-full items-center py-12"):
                with ui.element('div').classes('p-4 rounded-full').style('background: #fce7f3'):
                    ui.icon("article", size="lg").classes("text-pink-300")
                ui.label("暂无论文草稿数据").classes("text-gray-400 mt-4")
            return
        
        if hasattr(paper, "to_dict"):
            paper = paper.to_dict()
        
        # 获取数据
        title = paper.get("title", "未命名论文")
        abstract = paper.get("abstract", "")
        sections = paper.get("sections", {})
        full_latex = paper.get("full_latex", "")
        
        with ui.column().classes("w-full gap-6"):
            # 论文标题横幅 - Title Banner
            with ui.element('div').classes('w-full p-6 rounded-xl').style('background: linear-gradient(135deg, #fce7f3 0%, #fbcfe8 100%); border: 1px solid #f9a8d4'):
                with ui.row().classes("items-center gap-4"):
                    with ui.element('div').classes('p-3 rounded-xl').style('background: rgba(255,255,255,0.8)'):
                        ui.icon("article", size="lg").classes("text-pink-500")
                    with ui.column().classes("gap-1 flex-1"):
                        ui.label("论文草稿").classes("text-sm text-pink-700")
                        ui.label(title).classes("text-xl font-bold text-gray-900")
            
            # 指标卡片
            with ui.row().classes("w-full gap-4"):
                with ui.element('div').classes('flex-1 metric-card'):
                    with ui.column().classes("items-center gap-2"):
                        ui.icon("subject", size="md").classes("text-pink-500")
                        ui.label(str(len(abstract.split()))).classes("metric-value text-pink-600")
                        ui.label("摘要字数").classes("metric-label")
                
                with ui.element('div').classes('flex-1 metric-card'):
                    with ui.column().classes("items-center gap-2"):
                        ui.icon("segment", size="md").classes("text-rose-500")
                        ui.label(str(len(sections))).classes("metric-value text-rose-600")
                        ui.label("章节数").classes("metric-label")
                
                with ui.element('div').classes('flex-1 metric-card'):
                    with ui.column().classes("items-center gap-2"):
                        ui.icon("code", size="md").classes("text-fuchsia-500")
                        ui.label(str(len(full_latex))).classes("metric-value text-fuchsia-600")
                        ui.label("LaTeX 字符").classes("metric-label")
            
            # 摘要卡片
            if abstract:
                with ui.card().classes("w-full dashboard-card"):
                    with ui.card_section().classes("p-4"):
                        with ui.row().classes("items-center gap-2 mb-4"):
                            with ui.element('div').classes('p-2 rounded-lg').style('background: #fce7f3'):
                                ui.icon("subject", size="sm").classes("text-pink-500")
                            ui.label("摘要").classes("text-lg font-bold text-gray-800")
                        
                        with ui.element('div').classes('p-4 rounded-lg').style('background: #fdf2f8; border-left: 4px solid #ec4899'):
                            ui.label(abstract).classes("whitespace-pre-wrap text-gray-700 italic")
            
            # 章节列表
            if sections:
                with ui.card().classes("w-full dashboard-card"):
                    with ui.card_section().classes("p-4"):
                        with ui.row().classes("items-center justify-between mb-4"):
                            with ui.row().classes("items-center gap-2"):
                                with ui.element('div').classes('p-2 rounded-lg').style('background: #ffe4e6'):
                                    ui.icon("segment", size="sm").classes("text-rose-500")
                                ui.label("论文章节").classes("text-lg font-bold text-gray-800")
                            ui.badge(str(len(sections))).props("color=pink")
                        
                        with ui.column().classes("gap-3"):
                            for section_name, content in sections.items():
                                with ui.expansion(section_name, icon="article").classes("w-full").props("dense"):
                                    with ui.element('div').classes('p-2 rounded-lg').style('background: #f8fafc'):
                                        ui.code(content, language="latex").classes("w-full max-h-64 overflow-auto")
            
            # 完整 LaTeX
            if full_latex:
                with ui.card().classes("w-full dashboard-card"):
                    with ui.card_section().classes("p-4"):
                        with ui.row().classes("items-center justify-between mb-4"):
                            with ui.row().classes("items-center gap-2"):
                                with ui.element('div').classes('p-2 rounded-lg').style('background: #f3e8ff'):
                                    ui.icon("code", size="sm").classes("text-fuchsia-500")
                                ui.label("完整 LaTeX").classes("text-lg font-bold text-gray-800")
                            ui.button("复制全文", icon="content_copy", on_click=lambda: self._copy_to_clipboard(full_latex)).props("flat size=sm color=primary")
                        
                        with ui.expansion("查看 LaTeX 源码", icon="visibility").classes("w-full"):
                            ui.code(full_latex, language="latex").classes("w-full max-h-96 overflow-auto")
    
    def _copy_to_clipboard(self, text: str):
        """Copy text to clipboard."""
        ui.run_javascript(f'navigator.clipboard.writeText({json.dumps(text)})')
        ui.notify("已复制到剪贴板", type="positive")
    
    def _export_json(self):
        """Export current checkpoint as JSON."""
        if self.selected_state is None:
            ui.notify("没有选中的数据", type="warning")
            return
        
        # Create downloadable JSON
        json_str = json.dumps(self.selected_state, ensure_ascii=False, indent=2, default=str)
        filename = f"{self.selected_checkpoint_id or 'export'}.json"
        
        ui.download(json_str.encode("utf-8"), filename)
        ui.notify(f"已导出 {filename}", type="positive")
    
    def _delete_checkpoint(self):
        """Delete the selected checkpoint."""
        if not self.selected_checkpoint_id:
            return
        
        async def confirm_delete():
            dialog.close()
            try:
                self.checkpoint_mgr.delete(self.selected_checkpoint_id)
                ui.notify("已删除", type="positive")
                self.selected_checkpoint_id = None
                self.selected_state = None
                self._show_empty_detail()
                self._refresh_list()
            except Exception as e:
                ui.notify(f"删除失败: {e}", type="negative")
        
        with ui.dialog() as dialog, ui.card():
            ui.label("确认删除").classes("text-lg font-bold")
            ui.label(f"确定要删除 {self.selected_checkpoint_id} 吗？此操作不可撤销。")
            with ui.row().classes("justify-end gap-2 mt-4"):
                ui.button("取消", on_click=dialog.close).props("flat")
                ui.button("删除", on_click=confirm_delete).props("color=negative")
        
        dialog.open()
