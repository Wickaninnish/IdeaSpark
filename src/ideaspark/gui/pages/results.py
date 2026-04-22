"""Results page component for IdeaSpark GUI - Research output visualization."""

import json
from pathlib import Path
from typing import Optional

from nicegui import app, ui

from ideaspark.gui.design_system import DesignSystem


class ResultsPage:
    """Results page component for displaying research outputs."""
    
    def __init__(self):
        self.checkpoint_id = app.storage.user.get("selected_checkpoint")
        self.selected_experiment_dir = app.storage.user.get("selected_experiment_dir")
        self.state = None
        self.experiments_list = self._get_all_experiments()
        self._load_state()
        self._build_ui()
    
    def _get_all_experiments(self) -> list[dict]:
        """扫描 experiments 目录，返回所有实验的摘要列表。"""
        from ideaspark.config.settings import get_settings
        settings = get_settings()
        experiments_dir = settings.experiments_dir
        experiments = []
        if not experiments_dir.exists():
            return experiments
        for exp_dir in experiments_dir.iterdir():
            if exp_dir.is_dir():
                state_file = exp_dir / "final_state.json"
                if state_file.exists():
                    try:
                        with open(state_file, 'r', encoding='utf-8') as f:
                            state_data = json.load(f)
                        # 提取摘要信息
                        title = ""
                        current_idea = state_data.get("current_idea") or state_data.get("final_idea")
                        if isinstance(current_idea, dict):
                            title = current_idea.get("title", "")
                        painpoint = state_data.get("painpoint", "")
                        experiments.append({
                            "dir_name": exp_dir.name,
                            "dir_path": str(exp_dir),
                            "title": title or exp_dir.name,
                            "painpoint": painpoint,
                            "timestamp": exp_dir.name[:15] if len(exp_dir.name) >= 15 else exp_dir.name,  # 提取时间戳部分如 20260420_133224
                        })
                    except Exception:
                        pass
        return sorted(experiments, key=lambda x: x["dir_name"], reverse=True)

    def _select_experiment(self, exp_dir_path: str):
        """选择一个实验目录并重新加载页面。"""
        app.storage.user["selected_experiment_dir"] = exp_dir_path
        # 清除 checkpoint 选择，避免冲突
        app.storage.user.pop("selected_checkpoint", None)
        ui.navigate.to("/results")

    def _load_state(self):
        """Load state from checkpoint, final_state.json, or latest experiment directory."""
        self.state = None
        
        # Source 1: Load from checkpoint if checkpoint_id is set
        if self.checkpoint_id:
            try:
                from ideaspark.pipeline.checkpoint_manager import CheckpointManager
                checkpoint_mgr = CheckpointManager()
                self.state = checkpoint_mgr.load(self.checkpoint_id)
            except Exception as e:
                print(f"Failed to load checkpoint {self.checkpoint_id}: {e}")
        
        # Source 2: Load from selected experiment directory
        if self.state is None and self.selected_experiment_dir:
            try:
                exp_path = Path(self.selected_experiment_dir)
                state_file = exp_path / "final_state.json"
                if state_file.exists():
                    with open(state_file, 'r', encoding='utf-8') as f:
                        self.state = json.load(f)
            except Exception as e:
                print(f"Failed to load from experiment dir {self.selected_experiment_dir}: {e}")
        
        # Source 3: Try loading from workflow runner's accumulated state (live data)
        if self.state is None:
            try:
                from ideaspark.gui.state import get_workflow_runner
                runner = get_workflow_runner()
                if hasattr(runner, '_accumulated_state') and runner._accumulated_state:
                    self.state = runner._accumulated_state
            except Exception as e:
                print(f"Failed to load from workflow runner: {e}")
        
        # Source 4: Try to find and load from latest experiment output directory
        if self.state is None:
            try:
                from ideaspark.config.settings import get_settings
                settings = get_settings()
                experiments_dir = settings.experiments_dir
                if experiments_dir.exists():
                    # Find the latest experiment directory (sorted by name = timestamp)
                    exp_dirs = sorted(
                        [d for d in experiments_dir.iterdir() if d.is_dir()],
                        key=lambda d: d.name,
                        reverse=True
                    )
                    for exp_dir in exp_dirs:
                        state_file = exp_dir / "final_state.json"
                        if state_file.exists():
                            with open(state_file, 'r', encoding='utf-8') as f:
                                self.state = json.load(f)
                            break
            except Exception as e:
                print(f"Failed to load from experiment directory: {e}")
    
    def _refresh(self):
        """Refresh the page by reloading state."""
        self.checkpoint_id = app.storage.user.get("selected_checkpoint")
        self.selected_experiment_dir = app.storage.user.get("selected_experiment_dir")
        self._load_state()
        ui.notify("已刷新", type="positive")
        ui.navigate.to("/results")
    
    def _build_ui(self):
        """Build the results page UI with responsive design."""
        with ui.column().classes("w-full gap-4"):
            # Header section
            self._build_header_section()
            
            # Results tabs
            self._build_results_tabs()
    
    def _build_header_section(self):
        """Build the header section with checkpoint info."""
        with ui.card().classes("w-full shadow-md border border-gray-200"):
            with ui.card_section().classes("w-full p-4"):
                with ui.row().classes("items-center justify-between w-full flex-wrap gap-4"):
                    # Left: Title
                    with ui.column().classes("gap-1 flex-1 min-w-0"):
                        ui.label("研究结果").classes("text-xl font-bold")
                        if self.checkpoint_id:
                            ui.label(f"检查点: {self.checkpoint_id}").classes("text-sm text-gray-500 truncate")
                        elif self.selected_experiment_dir:
                            ui.label(f"实验目录: {Path(self.selected_experiment_dir).name}").classes("text-sm text-gray-500 truncate")
                        elif self.state:
                            ui.label("来源: final_state.json").classes("text-sm text-gray-500 truncate")
                        else:
                            ui.label("未选择检查点").classes("text-sm text-gray-500")
                    
                    # Right: Action buttons
                    with ui.row().classes("gap-2"):
                        ui.button(
                            "刷新",
                            icon="refresh",
                            on_click=self._refresh
                        ).props("outline").tooltip("刷新数据")
                        ui.button(
                            "返回首页",
                            icon="home",
                            on_click=lambda: ui.navigate.to("/")
                        ).props("outline").tooltip("返回首页")
                        ui.button(
                            "查看工作流",
                            icon="play_circle",
                            on_click=lambda: ui.navigate.to("/progress")
                        ).props("outline").tooltip("查看工作流执行状态")
                
                # 实验选择器
                if self.experiments_list:
                    with ui.row().classes("items-center gap-2 w-full mt-2"):
                        ui.icon("folder_open").classes("text-gray-400")
                        ui.label("选择实验:").classes("text-sm text-gray-500")
                        # 构建选项
                        options = {exp["dir_path"]: f'{exp["title"]} ({exp["timestamp"]})' for exp in self.experiments_list}
                        current_value = self.selected_experiment_dir or (self.experiments_list[0]["dir_path"] if self.experiments_list else None)
                        ui.select(
                            options=options,
                            value=current_value,
                            on_change=lambda e: self._select_experiment(e.value)
                        ).classes("flex-1 min-w-[200px]").props("outlined dense")
    
    def _build_results_tabs(self):
        """Build the results tabs with different output sections."""
        with ui.tabs().classes("w-full") as tabs:
            ui.tab("创意想法", icon="lightbulb")
            ui.tab("实验方案", icon="science")
            ui.tab("参考文献", icon="menu_book")
        
        with ui.tab_panels(tabs, value="创意想法").classes("w-full mt-2"):
            with ui.tab_panel("创意想法"):
                self._build_ideas_section()
            
            with ui.tab_panel("实验方案"):
                self._build_experiment_section()
            
            with ui.tab_panel("参考文献"):
                self._build_references_section()
    
    def _build_ideas_section(self):
        """Build the ideas section."""
        with ui.card().classes("w-full shadow-md border border-gray-200"):
            with ui.card_section().classes("w-full p-4"):
                ui.label("创意想法").classes("text-lg font-bold mb-4")
                
                # Check if checkpoint_id is None and no state loaded
                if self.checkpoint_id is None and self.state is None:
                    ui.label("请先运行研究工作流或选择一个检查点").classes("text-gray-500 py-4")
                    return
                
                try:
                    state = self.state
                    if not state:
                        ui.label("暂无创意想法").classes("text-gray-500 py-4")
                        return
                    
                    with ui.column().classes("gap-4 w-full"):
                        # Display final_idea if exists
                        final_idea = state.get("final_idea")
                        if final_idea:
                            # Handle both dict and object types
                            if hasattr(final_idea, 'to_dict'):
                                final_idea = final_idea.to_dict()
                            elif not isinstance(final_idea, dict):
                                final_idea = dict(final_idea) if hasattr(final_idea, '__dict__') else {}
                            
                            if final_idea:
                                with ui.card().classes("w-full border border-green-200 bg-green-50 rounded-lg overflow-hidden"):
                                    with ui.card_section().classes("p-4"):
                                        ui.label("最终选定想法").classes("font-bold text-green-700 mb-3")
                                        
                                        # Title
                                        title = final_idea.get("title", "未命名想法")
                                        ui.label(title).classes("text-lg font-medium mb-2")
                                        
                                        # Pain point
                                        painpoint = final_idea.get("painpoint", "")
                                        if painpoint:
                                            ui.label(f"痛点: {painpoint}").classes("text-sm text-gray-600 mb-2")
                                        
                                        # Hypothesis
                                        hypothesis = final_idea.get("hypothesis", "")
                                        if hypothesis:
                                            with ui.expansion("假设", icon="psychology").classes("w-full"):
                                                ui.label(hypothesis).classes("whitespace-pre-line text-gray-600")
                                        
                                        # Transferred method
                                        transferred_method = final_idea.get("transferred_method", "")
                                        if transferred_method:
                                            ui.label(f"迁移方法: {transferred_method}").classes("text-sm text-gray-600 mb-2")
                                        
                                        # Source domain
                                        source_domain = final_idea.get("source_domain", "")
                                        if source_domain:
                                            ui.label(f"来源领域: {source_domain}").classes("text-sm text-gray-600 mb-2")
                                        
                                        # Expected gain
                                        expected_gain = final_idea.get("expected_gain", "")
                                        if expected_gain:
                                            ui.label(f"预期收益: {expected_gain}").classes("text-sm text-gray-600 mb-2")
                                        
                                        # Key components
                                        key_components = final_idea.get("key_components", [])
                                        if key_components:
                                            with ui.expansion("关键组件", icon="build").classes("w-full"):
                                                for comp in key_components:
                                                    ui.label(f"• {comp}").classes("text-sm text-gray-600")
                        
                        # Display final_review if exists
                        final_review = state.get("final_review")
                        if final_review:
                            # Handle both dict and object types
                            if hasattr(final_review, 'to_dict'):
                                final_review = final_review.to_dict()
                            elif not isinstance(final_review, dict):
                                final_review = dict(final_review) if hasattr(final_review, '__dict__') else {}
                            
                            if final_review:
                                with ui.card().classes("w-full border border-blue-200 bg-blue-50 rounded-lg overflow-hidden"):
                                    with ui.card_section().classes("p-4"):
                                        ui.label("评审结果").classes("font-bold text-blue-700 mb-3")
                                        
                                        # Scores row
                                        with ui.row().classes("items-center gap-4 mb-3"):
                                            overall_score = final_review.get("overall_score", 0)
                                            ui.badge(f"总分: {overall_score:.1f}").props("color=primary")
                                            
                                            decision = final_review.get("decision", "pending")
                                            if decision == "accept":
                                                ui.badge("接受").props("color=green")
                                            elif decision == "reject":
                                                ui.badge("拒绝").props("color=red")
                                            else:
                                                ui.badge("修改").props("color=orange")
                                        
                                        # Individual scores
                                        with ui.row().classes("gap-4 mb-3"):
                                            novelty = final_review.get("novelty_score", 0)
                                            feasibility = final_review.get("feasibility_score", 0)
                                            impact = final_review.get("impact_score", 0)
                                            experiment = final_review.get("experiment_score", 0)
                                            
                                            ui.label(f"创新性: {novelty:.1f}").classes("text-sm")
                                            ui.label(f"可行性: {feasibility:.1f}").classes("text-sm")
                                            ui.label(f"影响力: {impact:.1f}").classes("text-sm")
                                            ui.label(f"实验性: {experiment:.1f}").classes("text-sm")
                                        
                                        # Comments
                                        comments = final_review.get("comments", "")
                                        if comments:
                                            with ui.expansion("评审意见", icon="comment").classes("w-full"):
                                                ui.label(comments).classes("whitespace-pre-line text-gray-600")
                                        
                                        # Strengths
                                        strengths = final_review.get("strengths", [])
                                        if strengths:
                                            with ui.expansion("优点", icon="thumb_up").classes("w-full"):
                                                for s in strengths:
                                                    ui.label(f"• {s}").classes("text-sm text-gray-600")
                                        
                                        # Weaknesses
                                        weaknesses = final_review.get("weaknesses", [])
                                        if weaknesses:
                                            with ui.expansion("缺点", icon="thumb_down").classes("w-full"):
                                                for w in weaknesses:
                                                    ui.label(f"• {w}").classes("text-sm text-gray-600")
                                        
                                        # Suggestions
                                        suggestions = final_review.get("suggestions", [])
                                        if suggestions:
                                            with ui.expansion("建议", icon="lightbulb").classes("w-full"):
                                                for s in suggestions:
                                                    ui.label(f"• {s}").classes("text-sm text-gray-600")
                        
                        # Display proposal_markdown (研究提案)
                        proposal_markdown = state.get("proposal_markdown", "")
                        if proposal_markdown:
                            with ui.card().classes("w-full border border-indigo-200 bg-indigo-50 rounded-lg overflow-hidden"):
                                with ui.card_section().classes("p-4"):
                                    ui.label("研究提案").classes("font-bold text-indigo-700 mb-3")
                                    ui.markdown(proposal_markdown).classes("prose max-w-none")
                        
                        # Display idea_proposals if exists
                        idea_proposals = state.get("idea_proposals", [])
                        if idea_proposals:
                            with ui.expansion(f"所有想法提案 ({len(idea_proposals)}个)", icon="list").classes("w-full"):
                                for i, proposal in enumerate(idea_proposals):
                                    # Handle both dict and object types
                                    if hasattr(proposal, 'to_dict'):
                                        proposal = proposal.to_dict()
                                    elif not isinstance(proposal, dict):
                                        proposal = dict(proposal) if hasattr(proposal, '__dict__') else {}
                                    
                                    with ui.card().classes("w-full border border-gray-200 rounded-lg overflow-hidden mb-2"):
                                        with ui.card_section().classes("p-3"):
                                            proposal_title = proposal.get("title", f"想法 #{i+1}")
                                            ui.label(proposal_title).classes("font-medium")
                                            
                                            proposal_desc = proposal.get("hypothesis", "")
                                            if proposal_desc:
                                                ui.label(proposal_desc[:200] + "..." if len(proposal_desc) > 200 else proposal_desc).classes("text-sm text-gray-600")
                        
                        # Display iteration summary
                        evaluation_metrics = state.get("evaluation_metrics", {})
                        decision_reason = state.get("decision_reason", [])
                        if evaluation_metrics or decision_reason:
                            with ui.card().classes("w-full border border-gray-200 rounded-lg overflow-hidden"):
                                with ui.card_section().classes("p-4"):
                                    ui.label("决策摘要").classes("font-bold text-gray-700 mb-3")
                                    
                                    if evaluation_metrics:
                                        with ui.row().classes("gap-4 flex-wrap mb-3"):
                                            for key, value in evaluation_metrics.items():
                                                display_key = key.replace("_", " ").title()
                                                if isinstance(value, float):
                                                    ui.badge(f"{display_key}: {value:.2f}").props("color=grey outline")
                                                else:
                                                    ui.badge(f"{display_key}: {value}").props("color=grey outline")
                                    
                                    if decision_reason:
                                        ui.label("决策原因").classes("font-medium text-gray-600 mt-2 mb-1")
                                        for reason in decision_reason:
                                            reason_text = reason if isinstance(reason, str) else str(reason)
                                            ui.label(f"• {reason_text}").classes("text-sm text-gray-500")
                except Exception as e:
                    ui.label(f"加载失败: {e}").classes("text-red-500 py-4")
    
    def _build_experiment_section(self):
        """Build the experiment section."""
        with ui.card().classes("w-full shadow-md border border-gray-200"):
            with ui.card_section().classes("w-full p-4"):
                ui.label("实验方案").classes("text-lg font-bold mb-4")
                
                # Check if checkpoint_id is None and no state loaded
                if self.checkpoint_id is None and self.state is None:
                    ui.label("请先运行研究工作流或选择一个检查点").classes("text-gray-500 py-4")
                    return
                
                try:
                    state = self.state
                    if not state:
                        ui.label("暂无实验方案").classes("text-gray-500 py-4")
                        return
                    
                    experiment_plan = state.get("experiment_plan")
                    if not experiment_plan:
                        ui.label("暂无实验方案").classes("text-gray-500 py-4")
                        return
                    
                    # Handle dict type (serialized ExperimentPlan)
                    if isinstance(experiment_plan, dict):
                        with ui.column().classes("gap-4 w-full"):
                            # Objective
                            objective = experiment_plan.get("objective", "")
                            if objective:
                                ui.label("实验目标").classes("font-medium mb-1")
                                ui.label(objective).classes("text-gray-600 mb-3")
                            
                            # Datasets
                            datasets = experiment_plan.get("datasets", [])
                            if datasets:
                                with ui.expansion(f"数据集 ({len(datasets)}个)", icon="storage").classes("w-full"):
                                    for ds in datasets:
                                        ds_name = ds.get("name", "未命名")
                                        ds_resolution = ds.get("resolution", "")
                                        ds_url = ds.get("download_url", "")
                                        
                                        with ui.card().classes("w-full border border-gray-200 rounded p-2 mb-2"):
                                            ui.label(ds_name).classes("font-medium")
                                            if ds_resolution:
                                                ui.label(f"分辨率: {ds_resolution}").classes("text-sm text-gray-600")
                                            if ds_url:
                                                ui.link("下载链接", ds_url).classes("text-sm text-blue-600")
                            
                            # Proposed method
                            proposed_method = experiment_plan.get("proposed_method", "")
                            if proposed_method:
                                with ui.expansion("提出的方法", icon="science").classes("w-full"):
                                    ui.label(proposed_method).classes("whitespace-pre-line text-gray-600")
                            
                            # Baselines
                            baselines = experiment_plan.get("baselines", [])
                            if baselines:
                                with ui.expansion(f"基线方法 ({len(baselines)}个)", icon="compare").classes("w-full"):
                                    for bl in baselines:
                                        ui.label(f"• {bl}").classes("text-sm text-gray-600")
                            
                            # Metrics
                            metrics = experiment_plan.get("metrics", [])
                            if metrics:
                                with ui.expansion(f"评估指标 ({len(metrics)}个)", icon="bar_chart").classes("w-full"):
                                    for m in metrics:
                                        m_name = m.get("name", "未命名")
                                        m_formula = m.get("formula", "")
                                        m_primary = m.get("is_primary", False)
                                        
                                        with ui.row().classes("items-center gap-2 mb-1"):
                                            ui.label(f"• {m_name}").classes("text-sm")
                                            if m_primary:
                                                ui.badge("主要指标").props("color=primary").classes("text-xs")
                                        if m_formula:
                                            ui.label(f"  公式: {m_formula}").classes("text-xs text-gray-500")
                            
                            # Implementation steps
                            implementation_steps = experiment_plan.get("implementation_steps", [])
                            if implementation_steps:
                                with ui.expansion(f"实现步骤 ({len(implementation_steps)}步)", icon="checklist").classes("w-full"):
                                    for i, step in enumerate(implementation_steps):
                                        ui.label(f"{i+1}. {step}").classes("text-sm text-gray-600 mb-1")
                            
                            # Expected results
                            expected_results = experiment_plan.get("expected_results", "")
                            if expected_results:
                                with ui.expansion("预期结果", icon="trending_up").classes("w-full"):
                                    ui.label(expected_results).classes("whitespace-pre-line text-gray-600")
                    
                    # Display experiment_plan_markdown if exists
                    experiment_plan_markdown = state.get("experiment_plan_markdown", "")
                    if experiment_plan_markdown:
                        with ui.expansion("实验方案 (Markdown)", icon="description").classes("w-full mt-4"):
                            ui.markdown(experiment_plan_markdown).classes("prose max-w-none")
                    
                    # Display code_scaffold if exists
                    code_scaffold = state.get("code_scaffold", "")
                    if code_scaffold:
                        with ui.expansion("代码脚手架", icon="code").classes("w-full mt-4"):
                            ui.code(code_scaffold, language="python").classes("w-full text-sm")
                    
                    # Display experiment config
                    experiment_config = state.get("experiment_config", {})
                    if experiment_config:
                        with ui.expansion("实验配置", icon="settings").classes("w-full mt-4"):
                            config_json = json.dumps(experiment_config, ensure_ascii=False, indent=2)
                            ui.code(config_json, language="json").classes("w-full text-sm max-h-64 overflow-auto")
                    
                except Exception as e:
                    ui.label(f"加载失败: {e}").classes("text-red-500 py-4")
    
    def _build_references_section(self):
        """Build the references section showing papers retrieved during ideation."""
        with ui.card().classes("w-full shadow-md border border-gray-200"):
            with ui.card_section().classes("w-full p-4"):
                ui.label("参考文献").classes("text-lg font-bold mb-4")
                
                try:
                    # 检查 state 是否存在
                    if not self.state:
                        ui.label("暂无参考文献。请先运行研究工作流。").classes("text-gray-500 py-4")
                        return
                    
                    retrieved_papers = self.state.get("retrieved_papers", [])
                    if not retrieved_papers:
                        ui.label("暂无参考文献。请先运行研究工作流。").classes("text-gray-500 py-4")
                        return
                    
                    # 论文总数统计
                    with ui.row().classes("gap-4 mb-4 flex-wrap items-center"):
                        ui.badge(f"共检索到 {len(retrieved_papers)} 篇论文").props("color=primary")
                    
                    # 按列表顺序展示每篇论文
                    with ui.column().classes("gap-3 w-full"):
                        for i, paper in enumerate(retrieved_papers, 1):
                            if not isinstance(paper, dict):
                                continue
                            
                            with ui.card().classes("w-full border border-gray-200 rounded-lg overflow-hidden"):
                                with ui.card_section().classes("p-4"):
                                    with ui.row().classes("items-start gap-3 w-full"):
                                        # 序号
                                        ui.label(f"[{i}]").classes(
                                            "text-sm font-mono text-gray-400 min-w-[30px] mt-0.5"
                                        )
                                        with ui.column().classes("flex-1 gap-1"):
                                            # 标题（加粗）
                                            paper_title = paper.get("title", "未知标题")
                                            ui.label(paper_title).classes("text-sm font-bold text-gray-800")
                                            
                                            # 作者列表
                                            authors = paper.get("authors", [])
                                            if authors:
                                                if isinstance(authors, str):
                                                    authors_text = authors
                                                else:
                                                    authors_text = ", ".join(authors[:3])
                                                    if len(authors) > 3:
                                                        authors_text += " et al."
                                                ui.label(authors_text).classes("text-xs text-gray-500")
                                            
                                            # 发表年份和会议/期刊
                                            venue = paper.get("venue", "")
                                            year = paper.get("year", "")
                                            meta_parts = []
                                            if year:
                                                meta_parts.append(str(year))
                                            if venue:
                                                meta_parts.append(str(venue))
                                            if meta_parts:
                                                with ui.row().classes("gap-2 items-center mt-1"):
                                                    for part in meta_parts:
                                                        ui.badge(part).props("color=grey outline").classes("text-xs")
                                            
                                            # URL 链接
                                            url = paper.get("url", "")
                                            if url:
                                                ui.link("查看原文", url, new_tab=True).classes(
                                                    "text-xs text-blue-500 mt-1"
                                                )
                                            
                                            # 摘要（折叠显示）
                                            abstract = paper.get("abstract", "")
                                            if abstract:
                                                with ui.expansion("摘要", icon="subject").classes("w-full mt-2"):
                                                    ui.label(abstract).classes(
                                                        "text-sm text-gray-600 whitespace-pre-line"
                                                    )
                
                except Exception as e:
                    ui.label(f"加载参考文献失败: {e}").classes("text-red-500 py-4")
