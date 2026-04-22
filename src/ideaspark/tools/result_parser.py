"""Result parser for experiment results uploaded by users."""

import json
import logging
import uuid
from pathlib import Path
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from ideaspark.models import ExperimentPlan

from ideaspark.models import ExperimentResult

logger = logging.getLogger(__name__)

# Expected JSON format for experiment results
EXPECTED_FORMAT = {
    "plan_id": "string - ID of the experiment plan",
    "metrics": {
        "proposed_method": {"metric_1": 0.0, "metric_2": 0.0, "metric_3": 0.0},
        "baseline_1": {"metric_1": 0.0, "metric_2": 0.0, "metric_3": 0.0},
    },
    "ablation_results": {
        "A1: Base Model": {"metric_1": 0.0, "metric_2": 0.0, "metric_3": 0.0},
        "A2: + Component": {"metric_1": 0.0, "metric_2": 0.0, "metric_3": 0.0},
    },
    "best_epoch": "int - best training epoch",
    "visualizations": {
        "fig1": "Description of figure 1",
    },
    "notes": "Optional free-form notes",
}


class ResultParser:
    """Parse and validate user-uploaded experiment results."""
    
    def parse_json(self, json_path: Path) -> ExperimentResult:
        """
        Parse experiment results from a JSON file.
        
        Args:
            json_path: Path to the results JSON file
            
        Returns:
            ExperimentResult object
            
        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If JSON format is invalid
        """
        json_path = Path(json_path)
        if not json_path.exists():
            raise FileNotFoundError(f"Results file not found: {json_path}")
        
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        # Validate format
        errors = self.validate_format(data)
        if errors:
            logger.warning(f"Validation warnings: {errors}")
        
        # Extract metrics
        metrics = data.get("metrics", {})
        
        # Determine if experiment was successful
        is_successful = self._check_success(metrics)
        
        # Build failure analysis if not successful
        failure_analysis = None
        if not is_successful:
            failure_analysis = data.get("failure_analysis", data.get("notes", ""))
        
        # Extract and normalize figures
        visualizations = data.get("visualizations", {})
        figures = data.get("figures", {})
        # Backward compat: convert old visualizations format to figures
        if not figures and visualizations:
            figures = {
                k: {
                    "filename": "",
                    "caption": v,
                }
                for k, v in visualizations.items()
            }
        
        return ExperimentResult(
            result_id=f"result_{uuid.uuid4().hex[:8]}",
            plan_id=data.get("plan_id", "unknown"),
            metrics=metrics,
            ablation_results=data.get("ablation_results", {}),
            best_epoch=data.get("best_epoch", 0),
            is_successful=is_successful,
            visualization_descriptions=visualizations,
            figures=figures,
            failure_analysis=failure_analysis,
        )
    
    def validate_format(self, data: dict) -> list[str]:
        """
        Validate the JSON data format.
        
        Args:
            data: Parsed JSON data
            
        Returns:
            List of validation error/warning messages (empty if valid)
        """
        errors = []
        
        if not isinstance(data, dict):
            errors.append("Root element must be a JSON object")
            return errors
        
        # Check required fields
        if "metrics" not in data:
            errors.append("Missing required field: 'metrics'")
        elif not isinstance(data["metrics"], dict):
            errors.append("'metrics' must be an object mapping method names to metric dicts")
        else:
            for method_name, method_metrics in data["metrics"].items():
                if not isinstance(method_metrics, dict):
                    errors.append(f"metrics.{method_name} must be an object")
        
        if "best_epoch" in data and not isinstance(data["best_epoch"], int):
            errors.append("'best_epoch' must be an integer")
        
        if "visualizations" in data and not isinstance(data["visualizations"], dict):
            errors.append("'visualizations' must be an object mapping figure names to descriptions")
        
        # Validate figures field
        if "figures" in data:
            if not isinstance(data["figures"], dict):
                errors.append("'figures' must be an object mapping figure keys to figure config dicts")
            else:
                for fig_key, fig_data in data["figures"].items():
                    if not isinstance(fig_data, dict):
                        errors.append(f"figures.{fig_key} must be an object with caption, filename, etc.")
                    elif "caption" not in fig_data:
                        errors.append(f"figures.{fig_key} is missing 'caption' field")
        
        if "ablation_results" in data:
            if not isinstance(data["ablation_results"], dict):
                errors.append("'ablation_results' must be an object mapping ablation names to metric dicts")
            else:
                for ablation_name, ablation_metrics in data["ablation_results"].items():
                    if not isinstance(ablation_metrics, dict):
                        errors.append(f"ablation_results.{ablation_name} must be an object")
        
        return errors
    
    def generate_template(
        self,
        output_path: Path,
        plan: Optional["ExperimentPlan"] = None,
    ) -> Path:
        """
        Generate a template JSON file for users to fill in.
        
        Args:
            output_path: Path to write the template
            plan: Optional ExperimentPlan to generate dynamic template from
            
        Returns:
            Path to the generated template
        """
        if plan is not None:
            template = self._generate_dynamic_template(plan)
        else:
            template = self._generate_static_template()
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(template, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Generated results template: {output_path}")
        return output_path
    
    def _generate_dynamic_template(self, plan: "ExperimentPlan") -> dict:
        """
        Generate a dynamic template based on the experiment plan.
        
        Args:
            plan: ExperimentPlan to base template on
            
        Returns:
            Template dict
        """
        # Build metrics from plan.metrics
        if plan.metrics:
            metric_names = []
            for m in plan.metrics:
                if isinstance(m, dict):
                    metric_names.append(m.get("name", str(m)))
                else:
                    metric_names.append(str(m))
        else:
            metric_names = ["Accuracy", "Precision", "Recall"]
        
        zero_metrics = {metric: 0.0 for metric in metric_names}
        
        # --- Comparison experiments: proposed_method + baselines ---
        methods = ["proposed_method"]
        if plan.baselines:
            methods.extend(plan.baselines)
        else:
            methods.extend(["Baseline_1", "Baseline_2"])
        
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
        
        # --- Build context-aware figures (4 figures) ---
        method_name = plan.proposed_method[:60] if plan.proposed_method else "所提方法"
        dataset_name = "测试数据集"
        if plan.datasets:
            ds = plan.datasets[0] if isinstance(plan.datasets, list) and plan.datasets else plan.datasets
            if isinstance(ds, dict):
                dataset_name = ds.get("name", "测试数据集")
            else:
                dataset_name = str(ds)
        baselines_str = "、".join(plan.baselines) if plan.baselines else "baseline methods"

        # Extract key module from code_logic_steps
        generic_kw = {"数据", "data", "train", "训练", "评估", "eval", "test", "预处理", "加载"}
        module_name = "核心模块"
        module_desc = ""
        if plan.code_logic_steps:
            for step in plan.code_logic_steps:
                if not isinstance(step, dict):
                    continue
                title = step.get("title", "")
                if not title or any(kw in title.lower() for kw in generic_kw):
                    continue
                module_name = title
                desc_parts = []
                if step.get("description"):
                    desc_parts.append(step["description"])
                key_points = step.get("key_points", [])
                if isinstance(key_points, list) and key_points:
                    desc_parts.append("；".join(str(p) for p in key_points[:3]))
                module_desc = " ".join(desc_parts).strip()
                break

        # Architecture caption
        arch_caption = f"{method_name} 总体架构示意图。"
        backbone = ""
        if plan.training_config and isinstance(plan.training_config, dict):
            backbone = plan.training_config.get("backbone", "")
        if backbone:
            # 获取学科骨干术语
            try:
                from ideaspark.config.settings import get_settings
                from ideaspark.config.disciplines import get_discipline
                _settings = get_settings()
                _disc = get_discipline(_settings.discipline) if _settings.discipline else None
                _backbone_term = _disc.backbone_term if _disc else "骨干网络"
            except Exception:
                _backbone_term = "骨干网络"
            arch_caption += f"模型以 {backbone} 为{_backbone_term}"
            if plan.objective:
                obj = plan.objective[:120]
                arch_caption += f"，旨在{obj}。"
            else:
                arch_caption += "。"
        elif plan.objective:
            obj = plan.objective[:120]
            arch_caption += f"旨在{obj}。"

        # Module detail caption
        if module_desc:
            module_caption = f"{module_name}模块结构细节。{module_desc}"
        else:
            module_caption = (
                f"{module_name}模块结构细节。"
                f"该模块是 {method_name} 的核心创新组件，"
                f"详细展示其内部数据流与关键操作。"
            )

        # Qualitative comparison caption
        qual_caption = (
            f"{dataset_name}测试集上的可视化结果对比。"
            f"第一行为输入数据，第二行为真值（Ground Truth），"
            f"后续各行分别为{baselines_str}和{method_name} (Ours) 的预测结果。"
            f"彩色方框标记了{method_name} 相比其他方法的优势区域。"
        )

        # Ablation analysis caption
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
                f"显示高响应区域集中在目标关键区域；"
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
        
        # Dataset info for notes
        notes_parts = []
        if plan.datasets:
            ds_names = []
            for ds in (plan.datasets if isinstance(plan.datasets, list) else [plan.datasets]):
                ds_name = ds.get("name", "Unknown") if isinstance(ds, dict) else str(ds)
                ds_names.append(ds_name)
            notes_parts.append(f"Dataset: {' + '.join(ds_names)}")
        
        if plan.training_config and isinstance(plan.training_config, dict):
            epochs = plan.training_config.get("epochs", 100)
            notes_parts.append(f"Trained for {epochs} epochs")
        
        notes_parts.append("Fill in your actual experiment results above")
        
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
            ". ".join(notes_parts) + ". "
            "For figures, fill in 'filename' with your image file path. "
            "Figure captions are pre-predicted and can be adjusted after generating actual images."
        )
        
        return template
    
    def _generate_static_template(self) -> dict:
        """
        Generate the default static template (backward compatibility).
        
        Returns:
            Static template dict
        """
        return {
            "plan_id": "plan_xxxxxxxx",
            "metrics": {
                "proposed_method": {
                    "Accuracy": 0.0,
                    "Precision": 0.0,
                    "Recall": 0.0,
                    "F1": 0.0,
                },
                "Baseline_1": {
                    "Accuracy": 0.0,
                    "Precision": 0.0,
                    "Recall": 0.0,
                    "F1": 0.0,
                },
                "Baseline_2": {
                    "Accuracy": 0.0,
                    "Precision": 0.0,
                    "Recall": 0.0,
                    "F1": 0.0,
                },
            },
            "ablation_results": {
                "A1: Base Model": {
                    "Accuracy": 0.0,
                    "Precision": 0.0,
                    "Recall": 0.0,
                    "F1": 0.0,
                },
                "A2: + Component A": {
                    "Accuracy": 0.0,
                    "Precision": 0.0,
                    "Recall": 0.0,
                    "F1": 0.0,
                },
                "A3: Ours Full": {
                    "Accuracy": 0.0,
                    "Precision": 0.0,
                    "Recall": 0.0,
                    "F1": 0.0,
                },
            },
            "best_epoch": 100,
            "visualizations": {
                "fig_qualitative": "Qualitative comparison of prediction results",
                "fig_ablation": "Ablation study results",
            },
            "notes": "Additional observations about the experiment",
        }
    
    def _check_success(self, metrics: dict) -> bool:
        """
        Determine if the experiment was successful.
        
        Success criteria: proposed method outperforms at least one baseline
        on the primary metric (first metric in the dict).
        """
        proposed_metrics = metrics.get("proposed_method", {})
        if not proposed_metrics:
            return True  # Can't determine, assume success
        
        # Use the first metric as the primary comparison metric
        primary_metric = next(iter(proposed_metrics), None)
        if not primary_metric:
            return True
        
        proposed_value = proposed_metrics.get(primary_metric, 0.0)
        if not proposed_value:
            return True  # Can't determine, assume success
        
        for method_name, method_metrics in metrics.items():
            if method_name == "proposed_method":
                continue
            baseline_value = method_metrics.get(primary_metric, 0.0)
            if baseline_value and proposed_value > baseline_value:
                return True
        
        # If there are no baselines, can't compare
        baseline_count = sum(1 for k in metrics if k != "proposed_method")
        if baseline_count == 0:
            return True
        
        return False
