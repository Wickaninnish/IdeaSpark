"""Planning Agent for generating experiment plans."""

import json
import logging
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from ideaspark.agents.base_agent import BaseAgent
from ideaspark.llm.base import BaseLLM, TaskType
from ideaspark.models import ExperimentPlan, IdeaProposal, ReviewResult, CodeFeasibility

logger = logging.getLogger(__name__)


class PlanningAgent(BaseAgent):
    """Agent for generating detailed experiment plans for research ideas."""
    
    def __init__(
        self,
        llm: Optional[BaseLLM] = None,
        temperature: float = 0.5,
    ):
        """
        Initialize Planning Agent.
        
        Args:
            llm: LLM client
            temperature: Lower temperature for more precise planning
        """
        super().__init__(
            name="PlanningAgent",
            llm=llm,
            prompt_file="planning.yaml",
            temperature=temperature,
            task_type=TaskType.REASONING,
        )
        self._datasets_catalog = self._load_catalog("datasets.json")
        self._baselines_catalog = self._load_catalog("baselines.json")
        
        # Load discipline config for dynamic field-specific terms
        from ideaspark.config.disciplines import get_discipline
        self._discipline = get_discipline("remote_sensing")
    
    def _load_catalog(self, filename: str) -> list[dict]:
        """Load a data catalog from JSON file.

        Supports multiple JSON structures:
        - Bare array: [...]
        - Dict with key matching filename root: {"datasets": [...]} or {"baselines": [...]}
        - Dict with "items" key: {"items": [...]}
        """
        from ideaspark.config.settings import get_settings
        catalog_path = get_settings().data_dir / "catalogs" / filename
        if not catalog_path.exists():
            logger.warning(f"Catalog not found: {catalog_path}")
            return []
        try:
            with open(catalog_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                return data
            if isinstance(data, dict):
                # Try filename-root key first (e.g. "datasets" for datasets.json)
                root_key = filename.replace(".json", "")
                if root_key in data and isinstance(data[root_key], list):
                    return data[root_key]
                # Fallback to "items" key
                if "items" in data and isinstance(data["items"], list):
                    return data["items"]
            logger.warning(f"Catalog {filename} has unexpected structure: {type(data)}")
            return []
        except Exception as e:
            logger.warning(f"Failed to load catalog {filename}: {e}")
            return []
    
    def run(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """
        Generate an experiment plan.
        
        Args:
            input_data: Dict containing:
                - idea: IdeaProposal or dict
                - review: Optional ReviewResult or dict
                - feasibility: Optional CodeFeasibility or dict
                - constraints: Optional remote sensing constraints
                
        Returns:
            Dict containing:
                - plan: ExperimentPlan object
                - experiment_type: "code_required" or "theoretical"
                - raw_response: Raw LLM response
        """
        idea = input_data.get("idea")
        review = input_data.get("review")
        feasibility = input_data.get("feasibility")
        constraints = input_data.get("constraints", {})
        
        # Format idea information
        idea_text = self._format_idea(idea)
        idea_id = idea.id if isinstance(idea, IdeaProposal) else "unknown"
        
        # Format review feedback
        review_feedback = self._format_review(review)
        
        # Format feasibility analysis
        feasibility_analysis = self._format_feasibility(feasibility)
        
        # Format available datasets
        datasets_text = self._format_datasets()
        
        # Format available baselines
        baselines_text = self._format_baselines()
        
        # Format constraints
        constraints_text = self._format_constraints(constraints)
        
        # Build user prompt
        user_prompt = self._format_user_prompt(
            idea=idea_text,
            review_feedback=review_feedback,
            feasibility_analysis=feasibility_analysis,
            datasets=datasets_text,
            baselines=baselines_text,
            constraints=constraints_text,
        )
        
        logger.info(f"[{self.name}] Generating experiment plan for: {idea_id}")
        response = self._call_llm_with_tools(user_prompt)
        
        # Parse response
        plan = self._parse_response(response, idea_id)
        
        # Determine experiment type
        experiment_type = "code_required"
        if plan.code_logic_steps:
            # Has code steps, definitely code required
            experiment_type = "code_required"
        elif plan.implementation_steps and any(
            "theoretical" in step.lower() or "analysis" in step.lower()
            for step in plan.implementation_steps
        ):
            experiment_type = "theoretical"
        
        return {
            "plan": plan,
            "experiment_type": experiment_type,
            "raw_response": response,
        }
    
    def _format_idea(self, idea: Any) -> str:
        """Format idea information for prompt."""
        if isinstance(idea, IdeaProposal):
            return (
                f"### 研究标题\n{idea.title}\n\n"
                f"### 解决的痛点\n{idea.painpoint}\n\n"
                f"### 技术方法\n{idea.transferred_method}（迁移自 {idea.source_domain} 领域）\n\n"
                f"### 研究假设\n{idea.hypothesis}\n\n"
                f"### 预期收益\n{idea.expected_gain}\n\n"
                f"### 关键组件\n" + "\n".join(f"- {comp}" for comp in idea.key_components)
            )
        elif isinstance(idea, dict):
            return (
                f"### 研究标题\n{idea.get('title', 'N/A')}\n\n"
                f"### 解决的痛点\n{idea.get('painpoint', 'N/A')}\n\n"
                f"### 技术方法\n{idea.get('transferred_method', 'N/A')}（迁移自 {idea.get('source_domain', 'N/A')} 领域）\n\n"
                f"### 研究假设\n{idea.get('hypothesis', 'N/A')}\n\n"
                f"### 预期收益\n{idea.get('expected_gain', 'N/A')}\n\n"
                f"### 关键组件\n" + "\n".join(f"- {comp}" for comp in idea.get('key_components', []))
            )
        return str(idea)
    
    def _format_review(self, review: Any) -> str:
        """Format review feedback for prompt."""
        if review is None:
            return "暂无评审反馈"
        
        if isinstance(review, ReviewResult):
            sections = [
                f"### 评审评分",
                f"- 新颖性：{review.novelty_score}/5",
                f"- 可行性：{review.feasibility_score}/5",
                f"- 影响力：{review.impact_score}/5",
                f"- 实验设计：{review.experiment_score}/5",
                f"- **综合评分：{review.overall_score:.2f}/5**",
                "",
                f"### 优点",
            ]
            sections.extend(f"- {s}" for s in review.strengths)
            sections.append("")
            sections.append("### 不足")
            sections.extend(f"- {w}" for w in review.weaknesses)
            sections.append("")
            sections.append("### 建议")
            sections.extend(f"- {s}" for s in review.suggestions)
            sections.append("")
            sections.append(f"### 评审意见")
            sections.append(review.comments)
            return "\n".join(sections)
        elif isinstance(review, dict):
            sections = [
                f"### 评审评分",
                f"- 新颖性：{review.get('novelty_score', 'N/A')}/5",
                f"- 可行性：{review.get('feasibility_score', 'N/A')}/5",
                f"- 影响力：{review.get('impact_score', 'N/A')}/5",
                f"- 实验设计：{review.get('experiment_score', 'N/A')}/5",
                f"- **综合评分：{review.get('overall_score', 'N/A')}/5**",
                "",
                f"### 优点",
            ]
            sections.extend(f"- {s}" for s in review.get('strengths', []))
            sections.append("")
            sections.append("### 不足")
            sections.extend(f"- {w}" for w in review.get('weaknesses', []))
            sections.append("")
            sections.append("### 建议")
            sections.extend(f"- {s}" for s in review.get('suggestions', []))
            sections.append("")
            sections.append(f"### 评审意见")
            sections.append(review.get('comments', 'N/A'))
            return "\n".join(sections)
        return str(review)
    
    def _format_feasibility(self, feasibility: Any) -> str:
        """Format feasibility analysis for prompt."""
        if feasibility is None:
            return "暂无可行性分析"
        
        if isinstance(feasibility, CodeFeasibility):
            sections = [
                f"### 可行性判断：{'可行' if feasibility.is_feasible else '不可行'}",
                "",
                f"### 预估复杂度：{feasibility.estimated_complexity}",
                "",
                f"### 可用模块",
            ]
            sections.extend(f"- {m}" for m in feasibility.available_modules)
            sections.append("")
            sections.append("### 依赖项")
            sections.extend(f"- {d}" for d in feasibility.dependencies)
            sections.append("")
            sections.append("### 实现思路")
            sections.append(feasibility.implementation_sketch)
            if feasibility.notes:
                sections.append("")
                sections.append("### 备注")
                sections.append(feasibility.notes)
            return "\n".join(sections)
        elif isinstance(feasibility, dict):
            sections = [
                f"### 可行性判断：{'可行' if feasibility.get('is_feasible') else '不可行'}",
                "",
                f"### 预估复杂度：{feasibility.get('estimated_complexity', 'N/A')}",
                "",
                f"### 可用模块",
            ]
            sections.extend(f"- {m}" for m in feasibility.get('available_modules', []))
            sections.append("")
            sections.append("### 依赖项")
            sections.extend(f"- {d}" for d in feasibility.get('dependencies', []))
            sections.append("")
            sections.append("### 实现思路")
            sections.append(feasibility.get('implementation_sketch', 'N/A'))
            notes = feasibility.get('notes', '')
            if notes:
                sections.append("")
                sections.append("### 备注")
                sections.append(notes)
            return "\n".join(sections)
        return str(feasibility)
    
    def _format_datasets(self) -> str:
        """Format datasets catalog for prompt."""
        if not self._datasets_catalog:
            return "暂无预设数据集，请 AI 根据研究方向推荐合适的数据集"
        
        lines = []
        for ds in self._datasets_catalog[:10]:
            name = ds.get("name", "Unknown")
            description = ds.get("description", "")
            url = ds.get("url", "")
            lines.append(f"- **{name}**")
            if description:
                lines.append(f"  - 描述: {description}")
            if url:
                lines.append(f"  - 链接: {url}")
        return "\n".join(lines)
    
    def _format_baselines(self) -> str:
        """Format baselines catalog for prompt."""
        if not self._baselines_catalog:
            return "暂无预设 Baseline，请 AI 根据研究方向推荐合适的对比方法"
        
        lines = []
        for bl in self._baselines_catalog[:10]:
            name = bl.get("name", "Unknown")
            venue = bl.get("venue", "")
            year = bl.get("year", "")
            metrics = bl.get("metrics", {})
            metric_str = ", ".join(f"{k}={v}" for k, v in metrics.items()) if metrics else ""
            venue_info = f"{venue} {year}" if venue else ""
            lines.append(f"- **{name}** ({venue_info}): {metric_str}")
        return "\n".join(lines)
    
    def _format_constraints(self, constraints: dict) -> str:
        """Format domain-specific constraints."""
        if not constraints:
            return "暂无特定领域约束"
        return "\n".join(f"- **{k}**: {v}" for k, v in constraints.items())
    
    def _parse_response(self, response: str, idea_id: str) -> ExperimentPlan:
        """Parse LLM response into ExperimentPlan."""
        # Extract Markdown part (everything before the last JSON block)
        markdown_plan = ""
        json_data = {}
        
        # Find JSON block - look for the last ```json ... ``` block
        json_pattern = r'```json\s*([\s\S]*?)\s*```'
        json_matches = list(re.finditer(json_pattern, response, re.IGNORECASE))
        
        if json_matches:
            # Get the last JSON block
            last_match = json_matches[-1]
            try:
                json_data = json.loads(last_match.group(1))
            except json.JSONDecodeError as e:
                logger.warning(f"Failed to parse JSON block: {e}")
        
        # If no JSON in code block, try to find raw JSON
        if not json_data:
            try:
                json_match = re.search(r'\{[\s\S]*\}', response)
                if json_match:
                    json_data = json.loads(json_match.group())
            except (json.JSONDecodeError, ValueError) as e:
                logger.warning(f"Failed to parse raw JSON: {e}")
        
        # Extract Markdown (everything before the JSON block, or the whole response if no JSON)
        if json_matches:
            markdown_plan = response[:json_matches[-1].start()].strip()
        else:
            # Try to separate markdown from JSON
            json_start = response.find('{')
            if json_start > 0:
                markdown_plan = response[:json_start].strip()
            else:
                markdown_plan = response
        
        # Clean up markdown - remove trailing code fence markers
        markdown_plan = re.sub(r'```\s*$', '', markdown_plan).strip()
        
        try:
            return ExperimentPlan(
                plan_id=f"plan_{uuid.uuid4().hex[:8]}",
                idea_id=idea_id,
                objective=json_data.get("objective", ""),
                datasets=json_data.get("datasets", []),
                proposed_method=json_data.get("proposed_method", ""),
                baselines=json_data.get("baselines", []),
                metrics=json_data.get("metrics", []),
                implementation_steps=json_data.get("implementation_steps", []),
                expected_results=json_data.get("expected_results", ""),
                timestamp=datetime.now(),
                training_config=json_data.get("training_config", {}),
                augmentation_strategy=json_data.get("augmentation_strategy", []),
                code_logic_steps=json_data.get("code_logic_steps", []),
                ablation_studies=json_data.get("ablation_studies", []),
                markdown_plan=markdown_plan,
                # Task 6: New academic completeness fields
                statistical_tests=json_data.get("statistical_tests", ["paired t-test"]),
                resource_estimate=json_data.get("resource_estimate", {}),
                timeline=json_data.get("timeline", []),
                failure_contingency=json_data.get("failure_contingency", ""),
            )
        except Exception as e:
            logger.warning(f"Failed to create ExperimentPlan: {e}")
            return ExperimentPlan(
                plan_id=f"plan_{uuid.uuid4().hex[:8]}",
                idea_id=idea_id,
                objective="Unable to parse - see raw response",
                markdown_plan=markdown_plan or response,
                timestamp=datetime.now(),
            )
    
    def generate_result_template(self, plan: ExperimentPlan, idea=None, is_supplementary: bool = False) -> dict:
        """
        Generate a dynamic result template based on the experiment plan.
        
        Args:
            plan: The ExperimentPlan to base the template on
            idea: Optional IdeaProposal for richer context (method name, key components, painpoint)
            is_supplementary: If True, generate template for additional experiments only
            
        Returns:
            Dict template for experiment results
        """
        # Handle supplementary experiment plans (dict format from plan_additional_experiments)
        if is_supplementary and isinstance(plan, dict):
            return self._generate_supplementary_template(plan, idea)
        
        # Build metric names from plan.metrics
        if plan.metrics:
            metric_names = [m.get("name", m) if isinstance(m, dict) else str(m) for m in plan.metrics]
        else:
            metric_names = ["Accuracy", "Precision", "Recall"]
        
        zero_metrics = {metric: 0.0 for metric in metric_names}
        
        # --- Comparison experiments: proposed_method + baselines ---
        methods = ["proposed_method"] + (plan.baselines or ["Baseline_1", "Baseline_2"])
        
        metrics_template = {}
        for method in methods:
            metrics_template[method] = dict(zero_metrics)
        
        # --- Ablation experiments from plan.ablation_studies ---
        ablation_template = {}
        if plan.ablation_studies:
            for idx, study in enumerate(plan.ablation_studies, start=1):
                if isinstance(study, dict):
                    name = study.get("name", f"Ablation_{idx}")
                else:
                    name = str(study)
                ablation_template[f"A{idx}: {name}"] = dict(zero_metrics)
            # Add the full model as the last ablation entry
            full_idx = len(plan.ablation_studies) + 1
            ablation_template[f"A{full_idx}: Ours Full"] = dict(zero_metrics)
        
        # Build visualizations (backward compat) and structured figures
        figures, visualizations = self._build_figures_config(plan, idea)
        
        # Include dataset info in notes
        dataset_info = ""
        if plan.datasets:
            ds_names = []
            for ds in (plan.datasets if isinstance(plan.datasets, list) else [plan.datasets]):
                ds_name = ds.get("name", "Unknown") if isinstance(ds, dict) else str(ds)
                ds_names.append(ds_name)
            dataset_info = f"Dataset: {' + '.join(ds_names)}. "
        
        template = {
            "plan_id": plan.plan_id,
            "metrics": metrics_template,
        }
        if ablation_template:
            template["ablation_results"] = ablation_template
        template["best_epoch"] = (
            plan.training_config.get("epochs", 100)
            if isinstance(plan.training_config, dict) and plan.training_config
            else 100
        )
        template["figures"] = figures
        template["visualizations"] = visualizations
        template["notes"] = (
            f"{dataset_info}Fill in your actual experiment results. "
            f"For figures, fill in 'filename' with your image file path (e.g., 'figures/architecture.pdf'). "
            f"Figure captions are pre-predicted and can be adjusted after generating actual images."
        )
        
        return template
    
    def _generate_supplementary_template(self, plan: dict, idea=None) -> dict:
        """
        Generate result template for supplementary experiments.
        
        Args:
            plan: Additional experiment plan dict
            idea: Optional IdeaProposal for context
            
        Returns:
            Dict template for supplementary experiment results
        """
        # Use standard metrics
        metric_names = ["Accuracy", "Precision", "Recall"]
        zero_metrics = {metric: 0.0 for metric in metric_names}
        
        # Additional baselines
        additional_baselines = plan.get("additional_baselines", [])
        metrics_template = {}
        for method in additional_baselines:
            metrics_template[method] = dict(zero_metrics)
        
        # Additional ablations
        ablation_template = {}
        additional_ablations = plan.get("additional_ablations", [])
        for idx, study in enumerate(additional_ablations, start=1):
            if isinstance(study, dict):
                name = study.get("name", f"Additional_Ablation_{idx}")
            else:
                name = str(study)
            ablation_template[f"Supp_A{idx}: {name}"] = dict(zero_metrics)
        
        template = {
            "plan_id": plan.get("plan_id", "supplementary"),
            "is_supplementary": True,
            "metrics": metrics_template if metrics_template else None,
            "ablation_results": ablation_template if ablation_template else None,
            "notes": (
                f"Supplementary experiments to address: {plan.get('objective', 'evaluation feedback')}. "
                f"Implementation notes: {plan.get('implementation_notes', 'N/A')}"
            ),
        }
        
        # Remove None values
        template = {k: v for k, v in template.items() if v is not None}
        
        return template
    
    # ------------------------------------------------------------------
    # Plan completeness validation (Task 6)
    # ------------------------------------------------------------------

    def validate_plan_completeness(self, plan: ExperimentPlan) -> dict:
        """
        Validate experiment plan completeness for academic standards.
        
        Returns:
            Dict with 'is_complete' (bool) and 'missing' (list of str)
        """
        missing = []
        
        if not plan.datasets:
            missing.append("datasets")
        if not plan.baselines:
            missing.append("baselines")
        if not plan.metrics:
            missing.append("metrics")
        if not plan.ablation_studies:
            missing.append("ablation_studies")
        if not plan.training_config:
            missing.append("training_config")
        if not plan.code_logic_steps:
            missing.append("code_logic_steps")
        if not plan.statistical_tests:
            missing.append("statistical_tests")
        if not plan.objective:
            missing.append("objective")
        
        return {
            "is_complete": len(missing) == 0,
            "missing": missing,
        }

    # Fields worth a targeted repair call (skippable ones like timeline excluded).
    _REPAIR_FIELDS = {
        "datasets", "baselines", "metrics", "ablation_studies",
        "training_config", "code_logic_steps", "statistical_tests", "objective",
    }

    def repair_plan(self, plan: ExperimentPlan, missing: list[str]) -> ExperimentPlan:
        """Fill missing critical plan fields with a single targeted LLM call.

        Rather than letting an incomplete plan ship (the previous behaviour only
        logged a warning), this asks the model to produce *only* the missing
        fields as a JSON object, then merges them back into the plan. On any
        failure the original plan is returned unchanged.
        """
        targets = [m for m in missing if m in self._REPAIR_FIELDS]
        if not targets:
            return plan

        schema = self._build_repair_schema(targets)
        user_prompt = (
            f"## 任务\n"
            f"以下实验方案缺少关键字段，请补全。仅输出一个 JSON 对象，"
            f"只包含下列缺失字段，不要重复已有内容，不要输出解释文字。\n\n"
            f"## 已有方案摘要\n"
            f"- 目标: {plan.objective or '（缺失）'}\n"
            f"- 方法: {plan.proposed_method or '（缺失）'}\n"
            f"- 已有数据集: {[d.get('name') if isinstance(d, dict) else d for d in plan.datasets]}\n"
            f"- 已有 Baseline: {plan.baselines}\n\n"
            f"## 需要补全的字段\n{', '.join(targets)}\n\n"
            f"## 输出格式\n```json\n{schema}\n```"
        )

        logger.info(f"[{self.name}] Repairing plan, missing fields: {targets}")
        try:
            data = self._call_llm_json(user_prompt, schema_hint=schema)
        except Exception as e:
            logger.warning(f"[{self.name}] Plan repair failed, keeping original: {e}")
            return plan

        if not isinstance(data, dict):
            return plan

        # Merge only the fields that were actually missing and returned non-empty.
        for fld in targets:
            val = data.get(fld)
            if val:
                setattr(plan, fld, val)
        return plan

    @staticmethod
    def _build_repair_schema(targets: list[str]) -> str:
        """Build a minimal JSON schema snippet for just the missing fields."""
        templates = {
            "objective": '"objective": "实验核心目标（一句话）"',
            "datasets": '"datasets": [{"name": "数据集名称", "reason": "选择理由"}]',
            "baselines": '"baselines": ["baseline1", "baseline2", "baseline3"]',
            "metrics": '"metrics": [{"name": "指标名", "formula": "公式", "is_primary": true}]',
            "training_config": '"training_config": {"optimizer": "AdamW", "learning_rate": 1e-4, "batch_size": 16, "epochs": 100, "backbone": "模型名"}',
            "ablation_studies": '"ablation_studies": [{"name": "消融名", "description": "移除/替换内容", "expected_impact": "预期影响"}]',
            "code_logic_steps": '"code_logic_steps": [{"step": 1, "title": "步骤标题", "description": "详细描述", "key_points": ["要点1"]}]',
            "statistical_tests": '"statistical_tests": ["paired t-test"]',
        }
        lines = [templates[t] for t in targets if t in templates]
        return "{\n  " + ",\n  ".join(lines) + "\n}"

    # ------------------------------------------------------------------
    # Helpers for context-aware figure generation
    # ------------------------------------------------------------------

    def _build_figures_config(
        self, plan: ExperimentPlan, idea=None,
    ) -> tuple[dict, dict]:
        """
        Build context-aware figures configuration (4 figures).

        Returns:
            (figures_dict, visualizations_dict_for_backward_compat)
        """
        method_name = self._extract_method_name(plan, idea)
        module_name, module_desc = self._extract_key_module(plan, idea)
        dataset_name = self._extract_primary_dataset(plan)
        baselines_str = "、".join(plan.baselines) if plan.baselines else "baseline methods"
        backbone = ""
        if plan.training_config and isinstance(plan.training_config, dict):
            backbone = plan.training_config.get("backbone", "")

        # ---- Figure 1: Architecture overview ----
        arch_overview = self._build_architecture_overview(plan, idea, backbone)
        arch_caption = f"{method_name} 总体架构示意图。{arch_overview}"

        # ---- Figure 2: Key module detail ----
        if module_desc:
            module_caption = f"{module_name}模块结构细节。{module_desc}"
        else:
            module_caption = (
                f"{module_name}模块结构细节。"
                f"该模块是 {method_name} 的核心创新组件，"
                f"详细展示其内部数据流与关键操作。"
            )

        # ---- Figure 3: Qualitative comparison ----
        advantage_desc = self._predict_advantage_areas(idea)
        qual_caption = (
            f"{dataset_name}测试集上的可视化结果对比。"
            f"第一行为输入数据，第二行为真值（Ground Truth），"
            f"后续各行分别为{baselines_str}、{method_name} (Ours) 的预测结果。"
            f"标记区域展示了{method_name} 在{advantage_desc}的优势。"
        )

        # ---- Figure 4: Ablation / analysis ----
        ablation_names = []
        if plan.ablation_studies:
            for study in plan.ablation_studies:
                name = study.get("name", "ablation") if isinstance(study, dict) else str(study)
                ablation_names.append(name)

        if ablation_names:
            ablation_caption = (
                f"消融实验与关键组件有效性分析。"
                f"(a) 完整模型（Ours Full）与各消融变体"
                f"（{', '.join(ablation_names)}）的可视化结果对比，"
                f"展示各组件对预测精度和结果质量的贡献；"
                f"(b) {module_name}模块的中间特征可视化，"
                f"显示高响应区域集中在目标关键区域。"
            )
        else:
            ablation_caption = (
                f"关键组件有效性分析。"
                f"(a) {module_name}模块的中间特征可视化，"
                f"显示高响应区域集中在目标区域；"
                f"(b) 不同配置下的预测结果对比。"
            )

        figures = {
            "fig_architecture": {
                "filename": "",
                "caption": arch_caption,
            },
            "fig_module_detail": {
                "filename": "",
                "caption": module_caption,
            },
            "fig_qualitative": {
                "filename": "",
                "caption": qual_caption,
            },
            "fig_ablation_analysis": {
                "filename": "",
                "caption": ablation_caption,
            },
        }

        visualizations = {
            "fig_qualitative": qual_caption,
            "fig_ablation_analysis": ablation_caption,
        }

        return figures, visualizations

    def _extract_method_name(self, plan: ExperimentPlan, idea=None) -> str:
        """Extract a concise method name from idea title or plan."""
        title = ""
        if idea:
            if isinstance(idea, IdeaProposal):
                title = idea.title
            elif isinstance(idea, dict):
                title = idea.get("title", "")

        if title:
            # Prefer abbreviated name in parentheses: "(AG-MetaNet)", "(HGFM-Net)"
            abbr = re.search(
                r'\(([A-Z][A-Za-z0-9\-]*(?:Net|Former|Seg|UNet|GAN|ViT|SAM)?)\)',
                title,
            )
            if abbr:
                return abbr.group(1)
            # Split on "for" / "For" / "用于" / ": " and take the method part
            for sep in [" for ", " For ", "用于", ": "]:
                if sep in title:
                    candidate = title.split(sep)[0].strip()
                    if len(candidate) <= 60:
                        return candidate
            return title[:60] if len(title) > 60 else title

        if plan.proposed_method:
            return plan.proposed_method[:60]
        return "所提方法"

    def _extract_key_module(
        self, plan: ExperimentPlan, idea=None,
    ) -> tuple[str, str]:
        """
        Extract the most distinctive / novel module name and description.

        Skips generic steps (data loading, training loop, evaluation).
        """
        generic_kw = {
            "数据", "data", "train", "训练", "评估", "eval", "test",
            "预处理", "加载", "loader", "sampler", "采样", "元训练循环",
        }

        # 1. From code_logic_steps
        if plan.code_logic_steps:
            for step in plan.code_logic_steps:
                if not isinstance(step, dict):
                    continue
                title = step.get("title", "")
                if not title:
                    continue
                if any(kw in title.lower() for kw in generic_kw):
                    continue
                # Found a model-specific step
                desc_parts = []
                if step.get("description"):
                    desc_parts.append(step["description"])
                key_points = step.get("key_points", [])
                if isinstance(key_points, list) and key_points:
                    desc_parts.append("；".join(str(p) for p in key_points[:3]))
                return title, " ".join(desc_parts).strip()

        # 2. From idea.key_components
        if idea:
            components = (
                idea.key_components if isinstance(idea, IdeaProposal)
                else idea.get("key_components", []) if isinstance(idea, dict)
                else []
            )
            for comp in (components or []):
                comp_str = str(comp) if not isinstance(comp, str) else comp
                if any(kw in comp_str.lower() for kw in generic_kw):
                    continue
                return comp_str, ""

        return "核心模块", ""

    def _extract_primary_dataset(self, plan: ExperimentPlan) -> str:
        """Extract the primary dataset name from the plan."""
        if plan.datasets:
            ds = (
                plan.datasets[0]
                if isinstance(plan.datasets, list) and plan.datasets
                else plan.datasets
            )
            if isinstance(ds, dict):
                return ds.get("name", "测试数据集")
            return str(ds)
        return "测试数据集"

    def _build_architecture_overview(
        self, plan: ExperimentPlan, idea, backbone: str,
    ) -> str:
        """Build a one-paragraph architecture overview from plan + idea context."""
        parts: list[str] = []

        if backbone:
            term = "骨干网络"  # 默认
            if hasattr(self, '_discipline') and self._discipline:
                term = self._discipline.backbone_term or term
            parts.append(f"以{backbone} 为{term}")

        # Key components from idea
        if idea:
            components = (
                idea.key_components if isinstance(idea, IdeaProposal)
                else idea.get("key_components", []) if isinstance(idea, dict)
                else []
            )
            if components:
                parts.append(f"核心创新组件包括{'、'.join(components[:3])}")

        # Objective
        if plan.objective:
            obj = plan.objective
            if len(obj) > 120:
                obj = obj[:120] + "..."
            parts.append(f"旨在{obj}")

        if parts:
            return "模型" + "，".join(parts) + "。"
        return ""

    def _predict_advantage_areas(self, idea) -> str:
        """Predict advantage areas from the idea's painpoint for qualitative caption."""
        # 从 discipline config 获取动态配置
        default_adv = "核心场景下的关键挑战"
        kw_map = []
        if hasattr(self, '_discipline') and self._discipline:
            default_adv = self._discipline.default_advantage or default_adv
            kw_map = self._discipline.advantage_keyword_map or []

        if not idea:
            return default_adv

        painpoint = ""
        if isinstance(idea, IdeaProposal):
            painpoint = idea.painpoint
        elif isinstance(idea, dict):
            painpoint = idea.get("painpoint", "")

        if not painpoint:
            return default_adv

        painpoint_lower = painpoint.lower()
        advantages = [
            desc for keywords, desc in kw_map
            if any(kw in painpoint_lower for kw in keywords)
        ]

        if not advantages:
            advantages.append(default_adv)

        return "、".join(advantages[:3])

    def plan_additional_experiments(
        self,
        idea: Any,
        feedback: str,
        existing_plan: dict,
        existing_results: dict,
    ) -> Optional[dict]:
        """
        Plan additional experiments based on paper evaluation feedback.
        
        Args:
            idea: Research idea
            feedback: Feedback from paper evaluation indicating what's missing
            existing_plan: The original experiment plan
            existing_results: Results already obtained
            
        Returns:
            Dict with additional experiment plan or None if not needed
        """
        if not feedback:
            return None
        
        idea_text = self._format_idea(idea) if idea else "N/A"
        
        existing_baselines = existing_plan.get("baselines", []) if existing_plan else []
        existing_ablations = existing_plan.get("ablation_studies", []) if existing_plan else []
        completed_methods = list(existing_results.get("metrics", {}).keys()) if existing_results else []
        
        user_prompt = (
            f"## Task\n"
            f"Based on the experiment evaluation feedback, design additional experiments to strengthen the research.\n\n"
            f"## Research Idea\n{idea_text}\n\n"
            f"## Evaluation Feedback\n{feedback}\n\n"
            f"## Already Completed\n"
            f"- Baselines: {existing_baselines}\n"
            f"- Ablations: {existing_ablations}\n"
            f"- Methods with results: {completed_methods}\n\n"
            f"## Requirements\n"
            f"- Only propose experiments that address the feedback\n"
            f"- Do not duplicate existing experiments\n"
            f"- Be specific about what needs to be done\n\n"
            f"## Output Format (JSON)\n"
            f"```json\n"
            f'{{\n'
            f'  "plan_id": "additional_plan_xxx",\n'
            f'  "objective": "Address specific gaps in experiments",\n'
            f'  "additional_baselines": ["method1", "method2"],\n'
            f'  "additional_ablations": [{{"name": "ablation1", "description": "..."}}, ...],\n'
            f'  "additional_datasets": [],\n'
            f'  "implementation_notes": "Brief notes on implementation"\n'
            f'}}\n'
            f"```"
        )
        
        logger.info(f"[{self.name}] Planning additional experiments based on feedback")
        response = self._call_llm_with_tools(user_prompt)
        
        # Parse JSON response
        try:
            json_match = re.search(r'```json\s*([\s\S]*?)\s*```', response, re.IGNORECASE)
            if json_match:
                result = json.loads(json_match.group(1))
            else:
                json_match = re.search(r'\{[\s\S]*\}', response)
                if json_match:
                    result = json.loads(json_match.group())
                else:
                    return None
        except json.JSONDecodeError:
            logger.warning("Failed to parse additional experiment plan")
            return None
        
        # Validate that there's actually something to do
        has_work = (
            result.get("additional_baselines") or
            result.get("additional_ablations") or
            result.get("additional_datasets")
        )
        
        if not has_work:
            return None
        
        result["plan_id"] = f"additional_plan_{uuid.uuid4().hex[:8]}"
        return result
