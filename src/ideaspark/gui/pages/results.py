"""Results page component for IdeaSpark GUI - Research output visualization."""

import io
import json
import logging
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Optional

from nicegui import app, ui

from ideaspark.gui.design_system import DesignSystem

logger = logging.getLogger(__name__)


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
        # The experiment directory the loaded state actually came from. Used so a
        # follow-up generation can write back into the same folder even when the
        # user never explicitly picked it (e.g. arriving straight from a run).
        self.resolved_experiment_dir: Optional[str] = self.selected_experiment_dir or None

        # Source 1: Load from checkpoint if checkpoint_id is set
        if self.checkpoint_id:
            try:
                from ideaspark.application.history_store import HistoryStore
                checkpoint_mgr = HistoryStore()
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
                    self.resolved_experiment_dir = str(exp_path)
            except Exception as e:
                print(f"Failed to load from experiment dir {self.selected_experiment_dir}: {e}")

        # Source 3: Try loading from workflow runner's accumulated state (live data)
        if self.state is None:
            try:
                from ideaspark.gui.state import get_workflow_runner
                runner = get_workflow_runner()
                if hasattr(runner, '_accumulated_state') and runner._accumulated_state:
                    self.state = runner._accumulated_state
                    # The runner records where it just saved the outputs — reuse it.
                    out_dir = getattr(runner.progress, "output_dir", None)
                    if out_dir:
                        self.resolved_experiment_dir = str(out_dir)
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
                            self.resolved_experiment_dir = str(exp_dir)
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
                            "导出全部",
                            icon="download",
                            on_click=lambda: self._export_all()
                        ).props("unelevated color=primary").tooltip("导出完整研究报告（Markdown + JSON）")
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
                if self.state:
                    with ui.row().classes("w-full justify-end mb-2"):
                        ui.button(
                            "导出创意想法",
                            icon="download",
                            on_click=lambda: self._export_ideas_md()
                        ).props("flat dense").classes("text-primary")
                self._build_ideas_section()
            
            with ui.tab_panel("实验方案"):
                if self.state:
                    with ui.row().classes("w-full justify-end mb-2"):
                        ui.button(
                            "导出实验方案",
                            icon="download",
                            on_click=lambda: self._export_experiment_md()
                        ).props("flat dense").classes("text-primary")
                self._build_experiment_section()
            
            with ui.tab_panel("参考文献"):
                if self.state:
                    with ui.row().classes("w-full justify-end mb-2"):
                        ui.button(
                            "导出参考文献",
                            icon="download",
                            on_click=lambda: self._export_references_md()
                        ).props("flat dense").classes("text-primary")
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

                                # Feedback panel — lets the user rate this idea.
                                # Positive ratings feed the idea into research memory;
                                # negative ratings record a failure case.
                                self._build_feedback_panel(final_idea)

                                # Follow-up content generation — re-enters the graph at
                                # finalize_idea to produce proposal + experiment plan +
                                # code scaffold from this validated idea (no re-ideation).
                                self._build_followup_panel(final_idea)
                        
                        # Display verification result
                        verification = state.get("verification_result")
                        if verification:
                            if isinstance(verification, dict):
                                ver = verification
                            elif hasattr(verification, "to_dict"):
                                ver = verification.to_dict()
                            else:
                                ver = {}
                            
                            if ver:
                                with ui.card().classes("w-full border border-blue-200 bg-blue-50 rounded-lg overflow-hidden"):
                                    with ui.card_section().classes("p-4"):
                                        ui.label("验证结果").classes("font-bold text-blue-700 mb-3")
                                        
                                        # Confidence row
                                        with ui.row().classes("items-center gap-4 mb-3"):
                                            confidence = ver.get("overall_confidence", 0)
                                            ui.badge(f"置信度: {confidence:.2f}").props("color=primary")

                                            # M7: real key is `recommended_action`
                                            # (values: accept / conditional_accept /
                                            # targeted_refinement / reject / continue_search).
                                            # Fall back to legacy `final_decision`.
                                            decision = ver.get("recommended_action") or ver.get("final_decision", "N/A")
                                            if decision == "accept":
                                                ui.badge("接受").props("color=green")
                                            elif decision == "conditional_accept":
                                                ui.badge("有条件接受").props("color=teal")
                                            elif decision == "reject":
                                                ui.badge("拒绝").props("color=red")
                                            else:
                                                ui.badge(str(decision)).props("color=orange")

                                        # M7: real key is `verification_rounds` (was `total_rounds`)
                                        rounds = (
                                            ver.get("verification_rounds")
                                            if ver.get("verification_rounds") is not None
                                            else ver.get("total_rounds", state.get("verification_round", 0))
                                        )
                                        ui.label(f"验证轮次: {rounds}").classes("text-sm text-gray-600 mb-2")

                                        # Claim verdicts summary
                                        # M7: real key is `verdicts` (was `claim_verdicts`);
                                        # ClaimVerdict has `claim_id`+`status`+`confidence`,
                                        # NO `claim_text`/`confidence_score`.
                                        verdicts = ver.get("verdicts") or ver.get("claim_verdicts", [])
                                        if verdicts:
                                            with ui.expansion("断言验证详情", icon="fact_check").classes("w-full"):
                                                # Map claim_id -> statement for readable labels
                                                claim_map = {
                                                    c.get("id"): c.get("statement", "")
                                                    for c in ver.get("claims", [])
                                                    if isinstance(c, dict)
                                                }
                                                for v in verdicts[:10]:  # Show top 10
                                                    status = v.get("status", "unknown")
                                                    score = v.get("confidence", v.get("confidence_score", 0)) or 0
                                                    # Prefer legacy claim_text, else resolve via claim_id
                                                    claim_text = (
                                                        v.get("claim_text")
                                                        or claim_map.get(v.get("claim_id"), "")
                                                        or v.get("claim_id", "")
                                                    )[:80]
                                                    ui.label(
                                                        f"[{status}] {claim_text}... (置信度: {score:.2f})"
                                                    ).classes("text-sm text-gray-600")
                        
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
                        iteration_history = state.get("iteration_history", [])
                        if iteration_history:
                            with ui.card().classes("w-full border border-gray-200 rounded-lg overflow-hidden"):
                                with ui.card_section().classes("p-4"):
                                    ui.label("迭代历史").classes("font-bold text-gray-700 mb-3")
                                    for entry in iteration_history[-5:]:  # Show last 5
                                        title = entry.get("idea_title", "N/A")
                                        score = entry.get("score", 0)
                                        reason = entry.get("reason", "")
                                        ui.label(f"• [{score:.1f}] {title} - {reason}").classes("text-sm text-gray-600")
                except Exception as e:
                    ui.label(f"加载失败: {e}").classes("text-red-500 py-4")
    
    def _build_feedback_panel(self, final_idea: dict):
        """Build the user feedback panel for the final idea.

        Captures accept/reject + an optional 1-5 star rating and note, then
        persists via FeedbackStore (which couples positive feedback into
        research memory and negative feedback into failure cases).
        """
        try:
            from ideaspark.application.feedback_store import FeedbackStore
        except Exception as e:
            logger.debug(f"FeedbackStore unavailable: {e}")
            return

        idea_id = final_idea.get("id", "")
        idea_title = final_idea.get("title", "")
        experiment_dir = self.selected_experiment_dir or ""
        domain = (self.state or {}).get("research_domain", "")
        painpoint = final_idea.get("painpoint", "")

        store = FeedbackStore()
        existing = store.get_for(experiment_dir=experiment_dir, idea_id=idea_id)
        agg = store.stats()

        # Mutable holders for the widgets' values
        state_holder = {"stars": (existing or {}).get("stars") or 0}

        with ui.card().classes("w-full border border-amber-200 bg-amber-50 rounded-lg overflow-hidden mt-2"):
            with ui.card_section().classes("p-4"):
                with ui.row().classes("items-center gap-2 mb-2"):
                    ui.icon("rate_review").classes("text-amber-700")
                    ui.label("这个想法怎么样？").classes("font-bold text-amber-800")
                ui.label(
                    "您的反馈用于改进系统：满意的想法会进入研究记忆库，不满意的会被记录为应避免的方向。"
                ).classes("text-sm text-gray-600 mb-3")

                if existing:
                    prev = "已采纳" if existing.get("accepted") else "已拒绝"
                    prev_stars = existing.get("stars")
                    star_txt = f"，评分 {prev_stars}★" if prev_stars else ""
                    ui.label(f"您之前的反馈：{prev}{star_txt}").classes("text-xs text-gray-500 mb-2")

                # Star rating
                star_rating = ui.rating(
                    value=state_holder["stars"],
                    max=5,
                    icon="star",
                ).props("color=amber size=md")

                note_input = ui.input(
                    label="备注（可选）",
                    value=(existing or {}).get("note", ""),
                    placeholder="例如：想法新颖但实验成本过高 / 与某论文重叠",
                ).classes("w-full mt-2").props("outlined dense")

                def _submit(accepted: bool):
                    stars_val = int(star_rating.value or 0) or None
                    record = {
                        "idea_id": idea_id,
                        "idea_title": idea_title,
                        "experiment_dir": experiment_dir,
                        "accepted": accepted,
                        "stars": stars_val,
                        "note": note_input.value or "",
                        "domain": domain,
                        "painpoint": painpoint,
                        "idea": final_idea,
                    }
                    try:
                        store.save(record)
                        if accepted:
                            ui.notify("已记录：想法已采纳并加入研究记忆库", type="positive")
                        else:
                            ui.notify("已记录：该方向将被标记为应避免", type="info")
                    except Exception as ex:
                        ui.notify(f"保存反馈失败: {ex}", type="negative")

                with ui.row().classes("gap-3 mt-3"):
                    ui.button(
                        "采纳想法",
                        icon="thumb_up",
                        on_click=lambda: _submit(True),
                    ).props("unelevated color=green")
                    ui.button(
                        "不满意",
                        icon="thumb_down",
                        on_click=lambda: _submit(False),
                    ).props("outline color=red")

                # Aggregate stats line
                if agg.get("total", 0) > 0:
                    avg = agg.get("avg_stars")
                    avg_txt = f"，平均评分 {avg}★" if avg else ""
                    ui.label(
                        f"累计反馈：{agg['total']} 条（采纳 {agg['accepted']} / 拒绝 {agg['rejected']}）{avg_txt}"
                    ).classes("text-xs text-gray-400 mt-3")

    def _build_followup_panel(self, final_idea: dict):
        """Build the follow-up content generation panel.

        Lets the user generate the downstream artifacts (research proposal,
        experiment plan, code scaffold) for an already-validated idea. Clicking
        the button seeds an output-only run and redirects to the progress page.
        """
        state = self.state or {}

        # Whether downstream content already exists for this run.
        has_followup = bool(
            state.get("proposal_markdown")
            or state.get("experiment_plan")
            or state.get("code_scaffold")
        )

        with ui.card().classes("w-full border border-indigo-200 bg-indigo-50 rounded-lg overflow-hidden mt-2"):
            with ui.card_section().classes("p-4"):
                with ui.row().classes("items-center gap-2 mb-2"):
                    ui.icon("auto_awesome").classes("text-indigo-700")
                    ui.label("生成后续内容").classes("font-bold text-indigo-800")
                ui.label(
                    "基于这个已验证的想法，自动生成研究提案、实验方案和代码脚手架，"
                    "无需重新构思或验证。点击后将跳转到运行进度页查看生成过程。"
                ).classes("text-sm text-gray-600 mb-3")

                if has_followup:
                    ui.label(
                        "提示：当前结果已包含后续内容，重新生成会创建一份新的实验输出。"
                    ).classes("text-xs text-gray-500 mb-2")

                btn_label = "重新生成完整方案" if has_followup else "生成完整方案"
                ui.button(
                    f"{btn_label}（提案 + 实验方案 + 代码脚手架）",
                    icon="rocket_launch",
                    on_click=lambda: self._start_followup_generation(final_idea),
                ).props("unelevated color=indigo-7").classes("text-white")

    def _start_followup_generation(self, final_idea: dict):
        """Seed an output-only run from the current state and go to the progress page."""
        from ideaspark.gui.state import get_workflow_runner

        runner = get_workflow_runner()
        if runner.is_running():
            ui.notify("已有任务在运行中，请稍后再试", type="warning")
            return

        state = self.state or {}
        idea = final_idea or state.get("final_idea") or state.get("current_idea")
        if not idea:
            ui.notify("未找到可用于生成后续内容的想法", type="warning")
            return

        # Carry over everything the output nodes read from state.
        seed = {
            "final_idea": idea,
            "current_idea": idea,
            "research_domain": state.get("research_domain", ""),
            "verification_result": state.get("verification_result"),
            "claim_verdicts": state.get("claim_verdicts", []),
            "retrieved_papers": state.get("retrieved_papers", []),
            "code_feasibility": state.get("code_feasibility"),
            "domain_constraints": state.get("domain_constraints", {}),
            # Pass the original experiment directory so the follow-up saves
            # artifacts back into the same folder rather than creating a new one.
            # Fall back to the directory the state was actually loaded from when
            # the user never explicitly selected one (e.g. arriving from a run).
            "_source_experiment_dir": (
                self.selected_experiment_dir
                or getattr(self, "resolved_experiment_dir", None)
                or ""
            ),
        }
        app.storage.user["followup_seed"] = seed
        app.storage.user["pending_action"] = "generate_followup"
        ui.notify("准备生成后续内容...", type="positive")
        ui.navigate.to("/progress")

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
    
    def _normalize_paper(self, paper: dict) -> dict:
        """Normalize paper dict to ensure top-level fields for display.
        
        Handles both formats:
        - API papers: {"title": ..., "authors": ..., ...} (top-level)
        - Vector store papers: {"metadata": {"title": ..., ...}, "document": ...} (nested)
        """
        if not isinstance(paper, dict):
            return {}
        metadata = paper.get("metadata", {})
        return {
            "title": paper.get("title") or metadata.get("title", "未知标题"),
            "authors": paper.get("authors") or metadata.get("authors", []),
            "venue": paper.get("venue") or metadata.get("venue", ""),
            "year": paper.get("year") or metadata.get("year", ""),
            "url": paper.get("url") or metadata.get("url", ""),
            "abstract": paper.get("abstract") or metadata.get("abstract", ""),
            "citation_count": paper.get("citation_count") or metadata.get("citation_count", 0),
        }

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
                            
                            # Normalize paper format (handles both vector store and API formats)
                            paper = self._normalize_paper(paper)
                            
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

    # ─── 导出功能 ────────────────────────────────────────────────

    def _export_timestamp(self) -> str:
        """Return a compact timestamp for file names."""
        return datetime.now().strftime("%Y%m%d_%H%M%S")

    async def _save_bytes(
        self,
        data: bytes,
        default_filename: str,
        file_types: list[tuple[str, str]],
    ) -> bool:
        """
        弹出“另存为”对话框让用户选择保存位置。
        使用 tkinter.filedialog 避免 pywebview 多进程 pickle 问题。
        若 tkinter 不可用则回退到 ui.download()。
        
        Args:
            data: 要保存的字节内容
            default_filename: 默认文件名
            file_types: tkinter 格式的文件类型列表，如 [("Markdown", "*.md"), ("All files", "*.*")]
        """
        import asyncio

        def _ask_save_path() -> str:
            """Run tkinter save dialog in thread (avoids blocking event loop)."""
            try:
                import tkinter as tk
                from tkinter import filedialog
                root = tk.Tk()
                root.withdraw()
                # 确保对话框显示在最前面（不被 pywebview 窗口遮挡）
                root.attributes("-topmost", True)
                # 提取默认扩展名
                default_ext = ""
                if file_types and file_types[0][1] != "*.*":
                    default_ext = file_types[0][1].lstrip("*")
                path = filedialog.asksaveasfilename(
                    title="导出文件",
                    initialfile=default_filename,
                    defaultextension=default_ext,
                    filetypes=file_types,
                )
                root.destroy()
                return path or ""
            except Exception:
                return ""

        # 在线程中运行 tkinter 对话框，不阻塞异步循环
        path = await asyncio.to_thread(_ask_save_path)

        if not path:
            ui.notify("已取消导出", type="info")
            return False

        try:
            Path(path).write_bytes(data)
            ui.notify(f"已保存到: {path}", type="positive")
            return True
        except Exception as e:
            logger.error(f"Write file failed: {e}")
            # 写入失败时回退到浏览器下载
            ui.download(data, default_filename)
            ui.notify("文件写入失败，已触发浏览器下载", type="warning")
            return True

    # ---------- 单项导出 ----------

    async def _export_ideas_md(self):
        """Export ideas section as Markdown."""
        if not self.state:
            ui.notify("暂无数据可导出", type="warning")
            return
        try:
            md = self._build_ideas_markdown()
            await self._save_bytes(
                md.encode("utf-8"),
                f"ideas_{self._export_timestamp()}.md",
                [("Markdown", "*.md"), ("所有文件", "*.*")],
            )
        except Exception as e:
            ui.notify(f"导出失败: {e}", type="negative")

    async def _export_experiment_md(self):
        """Export experiment plan as Markdown."""
        if not self.state:
            ui.notify("暂无数据可导出", type="warning")
            return
        try:
            md = self._build_experiment_markdown()
            await self._save_bytes(
                md.encode("utf-8"),
                f"experiment_{self._export_timestamp()}.md",
                [("Markdown", "*.md"), ("所有文件", "*.*")],
            )
        except Exception as e:
            ui.notify(f"导出失败: {e}", type="negative")

    async def _export_references_md(self):
        """Export references as Markdown."""
        if not self.state:
            ui.notify("暂无数据可导出", type="warning")
            return
        try:
            md = self._build_references_markdown()
            await self._save_bytes(
                md.encode("utf-8"),
                f"references_{self._export_timestamp()}.md",
                [("Markdown", "*.md"), ("所有文件", "*.*")],
            )
        except Exception as e:
            ui.notify(f"导出失败: {e}", type="negative")

    # ---------- 一键导出全部 ----------

    async def _export_all(self):
        """Export complete research report as a ZIP (Markdown + JSON)."""
        if not self.state:
            ui.notify("暂无数据可导出", type="warning")
            return
        try:
            ts = self._export_timestamp()
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                # 1) 完整 Markdown 报告
                full_md = self._build_full_report_markdown()
                zf.writestr(f"research_report_{ts}.md", full_md.encode("utf-8"))

                # 2) 分项 Markdown
                zf.writestr("ideas.md", self._build_ideas_markdown().encode("utf-8"))
                zf.writestr("experiment.md", self._build_experiment_markdown().encode("utf-8"))
                zf.writestr("references.md", self._build_references_markdown().encode("utf-8"))

                # 3) 原始 JSON 状态
                state_json = json.dumps(self.state, ensure_ascii=False, indent=2, default=str)
                zf.writestr("raw_state.json", state_json.encode("utf-8"))

                # 4) 代码脚手架（如有）
                code_scaffold = self.state.get("code_scaffold", "")
                if code_scaffold:
                    zf.writestr("code_scaffold.py", code_scaffold.encode("utf-8"))

            buf.seek(0)
            await self._save_bytes(
                buf.getvalue(),
                f"IdeaSpark_report_{ts}.zip",
                [("Zip 压缩包", "*.zip"), ("所有文件", "*.*")],
            )
        except Exception as e:
            ui.notify(f"导出失败: {e}", type="negative")

    # ─── Markdown 构建工具 ─────────────────────────────────────

    def _build_ideas_markdown(self) -> str:
        """Build Markdown content for the ideas section."""
        lines: list[str] = ["# 创意想法\n"]
        state = self.state or {}

        # 最终想法
        final_idea = state.get("final_idea")
        if final_idea:
            if hasattr(final_idea, "to_dict"):
                final_idea = final_idea.to_dict()
            elif not isinstance(final_idea, dict):
                final_idea = dict(final_idea) if hasattr(final_idea, "__dict__") else {}
            lines.append("## 最终选定想法\n")
            lines.append(f"**标题:** {final_idea.get('title', 'N/A')}\n")
            if final_idea.get("painpoint"):
                lines.append(f"**痛点:** {final_idea['painpoint']}\n")
            if final_idea.get("hypothesis"):
                lines.append(f"### 假设\n{final_idea['hypothesis']}\n")
            if final_idea.get("transferred_method"):
                lines.append(f"**迁移方法:** {final_idea['transferred_method']}\n")
            if final_idea.get("source_domain"):
                lines.append(f"**来源领域:** {final_idea['source_domain']}\n")
            if final_idea.get("expected_gain"):
                lines.append(f"**预期收益:** {final_idea['expected_gain']}\n")
            comps = final_idea.get("key_components", [])
            if comps:
                lines.append("### 关键组件\n")
                for c in comps:
                    lines.append(f"- {c}")
                lines.append("")

        # 验证结果
        verification = state.get("verification_result")
        if verification:
            if isinstance(verification, dict):
                ver = verification
            elif hasattr(verification, "to_dict"):
                ver = verification.to_dict()
            else:
                ver = {}
            lines.append("## 验证结果\n")
            lines.append(f"- **置信度:** {ver.get('overall_confidence', 0):.2f}")
            # M7: real keys are `recommended_action` / `verification_rounds`
            decision = ver.get("recommended_action") or ver.get("final_decision", "N/A")
            lines.append(f"- **决策:** {decision}")
            rounds = (
                ver.get("verification_rounds")
                if ver.get("verification_rounds") is not None
                else ver.get("total_rounds", state.get("verification_round", 0))
            )
            lines.append(f"- **验证轮次:** {rounds}\n")
            # M7: real key is `verdicts`; ClaimVerdict uses claim_id/status/confidence
            verdicts = ver.get("verdicts") or ver.get("claim_verdicts", [])
            if verdicts:
                claim_map = {
                    c.get("id"): c.get("statement", "")
                    for c in ver.get("claims", [])
                    if isinstance(c, dict)
                }
                lines.append("### 断言验证详情\n")
                for v in verdicts[:10]:
                    status = v.get("status", "unknown")
                    score = v.get("confidence", v.get("confidence_score", 0)) or 0
                    claim = (
                        v.get("claim_text")
                        or claim_map.get(v.get("claim_id"), "")
                        or v.get("claim_id", "")
                    )[:80]
                    lines.append(f"- [{status}] {claim}... (置信度: {score:.2f})")
                lines.append("")

        # 研究提案
        proposal_md = state.get("proposal_markdown", "")
        if proposal_md:
            lines.append("## 研究提案\n")
            lines.append(proposal_md)
            lines.append("")

        # 迭代历史
        iteration_history = state.get("iteration_history", [])
        if iteration_history:
            lines.append("## 迭代历史\n")
            for entry in iteration_history[-5:]:
                title = entry.get("idea_title", "N/A")
                score = entry.get("score", 0)
                reason = entry.get("reason", "")
                lines.append(f"- [{score:.1f}] {title} - {reason}")
            lines.append("")

        return "\n".join(lines)

    def _build_experiment_markdown(self) -> str:
        """Build Markdown content for the experiment plan."""
        lines: list[str] = ["# 实验方案\n"]
        state = self.state or {}
        plan = state.get("experiment_plan")

        if plan and isinstance(plan, dict):
            if plan.get("objective"):
                lines.append(f"## 实验目标\n{plan['objective']}\n")

            datasets = plan.get("datasets", [])
            if datasets:
                lines.append("## 数据集\n")
                for ds in datasets:
                    name = ds.get("name", "N/A")
                    resolution = ds.get("resolution", "")
                    url = ds.get("download_url", "")
                    lines.append(f"- **{name}**")
                    if resolution:
                        lines.append(f"  - 分辨率: {resolution}")
                    if url:
                        lines.append(f"  - 下载: {url}")
                lines.append("")

            if plan.get("proposed_method"):
                lines.append(f"## 提出的方法\n{plan['proposed_method']}\n")

            baselines = plan.get("baselines", [])
            if baselines:
                lines.append("## 基线方法\n")
                for bl in baselines:
                    lines.append(f"- {bl}")
                lines.append("")

            metrics = plan.get("metrics", [])
            if metrics:
                lines.append("## 评估指标\n")
                lines.append("| 指标 | 公式 | 主要指标 |")
                lines.append("|------|------|----------|")
                for m in metrics:
                    primary = "✓" if m.get("is_primary") else ""
                    lines.append(f"| {m.get('name', '')} | {m.get('formula', '')} | {primary} |")
                lines.append("")

            steps = plan.get("implementation_steps", [])
            if steps:
                lines.append("## 实现步骤\n")
                for i, step in enumerate(steps, 1):
                    lines.append(f"{i}. {step}")
                lines.append("")

            if plan.get("expected_results"):
                lines.append(f"## 预期结果\n{plan['expected_results']}\n")

        # experiment_plan_markdown
        exp_md = state.get("experiment_plan_markdown", "")
        if exp_md:
            lines.append("---\n")
            lines.append("## 实验方案 (Markdown)\n")
            lines.append(exp_md)
            lines.append("")

        # 代码脚手架
        code_scaffold = state.get("code_scaffold", "")
        if code_scaffold:
            lines.append("## 代码脚手架\n")
            lines.append("```python")
            lines.append(code_scaffold)
            lines.append("```\n")

        if not plan and not exp_md and not code_scaffold:
            lines.append("暂无实验方案数据。\n")

        return "\n".join(lines)

    def _build_references_markdown(self) -> str:
        """Build Markdown content for the references."""
        lines: list[str] = ["# 参考文献\n"]
        state = self.state or {}
        papers = state.get("retrieved_papers", [])
        if not papers:
            lines.append("暂无参考文献。\n")
            return "\n".join(lines)

        lines.append(f"共检索到 {len(papers)} 篇论文。\n")
        for i, paper in enumerate(papers, 1):
            if not isinstance(paper, dict):
                continue
            paper = self._normalize_paper(paper)
            title = paper.get("title", "未知标题")
            lines.append(f"## [{i}] {title}\n")

            authors = paper.get("authors", [])
            if authors:
                if isinstance(authors, str):
                    lines.append(f"**作者:** {authors}\n")
                else:
                    lines.append(f"**作者:** {', '.join(authors)}\n")

            year = paper.get("year", "")
            venue = paper.get("venue", "")
            meta = []
            if year:
                meta.append(f"年份: {year}")
            if venue:
                meta.append(f"会议/期刊: {venue}")
            if meta:
                joined = " | ".join(meta)
                lines.append(f"**{joined}**\n")

            url = paper.get("url", "")
            if url:
                lines.append(f"链接: {url}\n")

            abstract = paper.get("abstract", "")
            if abstract:
                lines.append(f"### 摘要\n{abstract}\n")

        return "\n".join(lines)

    def _build_full_report_markdown(self) -> str:
        """Build a complete research report combining all sections."""
        parts = [
            f"# IdeaSpark 研究报告\n",
            f"> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
            "---\n",
            self._build_ideas_markdown(),
            "\n---\n",
            self._build_experiment_markdown(),
            "\n---\n",
            self._build_references_markdown(),
        ]
        return "\n".join(parts)
