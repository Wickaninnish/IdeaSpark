"""Knowledge updater - Incremental update manager for survey-driven knowledge base maintenance."""

import json
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from ideaspark.config.settings import get_settings
from ideaspark.models import (
    PainPoint,
    PainPointCategory,
    SurveyInsights,
    UpdateReport,
    UpdateStats,
)

logger = logging.getLogger(__name__)


class KnowledgeUpdater:
    """Manage incremental updates from survey insights to hardcoded knowledge bases.
    
    Processes validated SurveyInsights and applies them to:
    - Pain point dictionary (data/painpoint_dict.json)
    - Baseline catalog (data/catalogs/baselines.json)
    - Dataset catalog (data/catalogs/datasets.json)
    - Tech transfer patterns (data/catalogs/dynamic_patterns.json)
    
    Supports:
    - Adding new entries (with confidence threshold)
    - Updating existing entries (e.g., adjusting frequency, updating metrics)
    - Flagging entries for human review
    - Tracking processed surveys to avoid duplicate work
    """

    def __init__(self, discipline_id: str = "remote_sensing"):
        """
        Initialize the knowledge updater.
        
        Args:
            discipline_id: Discipline identifier
        """
        self.discipline_id = discipline_id
        self.settings = get_settings()
        self.insights_dir = self.settings.survey_insights_dir
        self.insights_dir.mkdir(parents=True, exist_ok=True)

    def update_from_insights(self, insights: SurveyInsights) -> UpdateReport:
        """
        Main entry point: apply extracted insights to knowledge bases.
        
        Args:
            insights: Validated SurveyInsights object
            
        Returns:
            UpdateReport with statistics of what was changed
        """
        report = UpdateReport(
            timestamp=datetime.now().isoformat(),
            source_papers=insights.source_papers,
        )

        # Update each knowledge base
        report.pain_points = self._update_pain_points(insights.pain_points)
        report.baselines = self._update_baselines(insights.baselines)
        report.datasets = self._update_datasets(insights.datasets)
        report.tech_patterns = self._update_tech_patterns(insights.tech_trends)

        # Compute overall confidence
        conf = insights.confidence_scores
        scores = [v for v in conf.values() if isinstance(v, (int, float))]
        report.overall_confidence = round(sum(scores) / len(scores), 3) if scores else 0.0

        # Collect warnings
        if report.pain_points.flagged > 0:
            report.warnings.append(
                f"{report.pain_points.flagged} pain points flagged for review"
            )
        if report.baselines.flagged > 0:
            report.warnings.append(
                f"{report.baselines.flagged} baselines flagged for review"
            )

        # Save update report
        self._save_update_report(report)

        # Save processed survey IDs
        self._mark_surveys_processed(insights.source_papers)

        # Save aggregated insights
        insights.save(self.insights_dir / f"{self.discipline_id}_insights.json")

        logger.info(
            f"Knowledge update complete: "
            f"PP(+{report.pain_points.added}/~{report.pain_points.updated}), "
            f"BL(+{report.baselines.added}/~{report.baselines.updated}), "
            f"DS(+{report.datasets.added}), "
            f"TP(+{report.tech_patterns.added})"
        )

        return report

    # ------------------------------------------------------------------
    # Sub-updaters
    # ------------------------------------------------------------------

    def _update_pain_points(self, extracted_pain_points: list[dict]) -> UpdateStats:
        """Update pain point dictionary from extracted insights."""
        stats = UpdateStats()

        if not extracted_pain_points:
            return stats

        # Load current pain point dictionary
        from ideaspark.knowledge.painpoint_dict import PainPointDict
        pp_dict = PainPointDict(discipline_id=self.discipline_id)

        existing_descriptions = {
            pp.description.lower(): pp.id
            for pp in pp_dict.get_all()
        }

        for pp_data in extracted_pain_points:
            confidence = pp_data.get("confidence", 0)
            status = pp_data.get("status", "auto_merge")
            description = pp_data.get("description", "")

            if not description:
                stats.skipped += 1
                continue

            # Check for duplicates (simple keyword overlap)
            desc_lower = description.lower()
            matched_id = self._find_similar_painpoint(desc_lower, existing_descriptions)

            if matched_id:
                # Update frequency of existing pain point
                pp = pp_dict.pain_points.get(matched_id)
                if pp:
                    pp.frequency = min(pp.frequency + 5, 100)
                    if pp_data.get("keywords"):
                        # Merge keywords
                        new_kws = [k for k in pp_data["keywords"] if k not in pp.keywords]
                        pp.keywords.extend(new_kws[:3])
                    stats.updated += 1
            elif confidence >= self.settings.survey_confidence_threshold_painpoint:
                if status == "auto_merge":
                    # Add as new pain point
                    try:
                        category = PainPointCategory(pp_data.get("category", "model"))
                    except ValueError:
                        category = PainPointCategory.MODEL
                    new_pp = pp_dict.add_pain_point(
                        description=description,
                        category=category,
                        severity=pp_data.get("severity", 3),
                        keywords=pp_data.get("keywords", []),
                    )
                    # Override ID to use survey prefix
                    new_pp.id = f"pp_survey_{uuid.uuid4().hex[:8]}"
                    new_pp.source_papers = ["survey_extracted"]
                    stats.added += 1
                else:
                    stats.flagged += 1
            else:
                stats.skipped += 1

        # Save updated dictionary
        pp_dict._save()
        return stats

    def _update_baselines(self, extracted_baselines: list[dict]) -> UpdateStats:
        """Update baseline catalog from extracted insights."""
        stats = UpdateStats()

        if not extracted_baselines:
            return stats

        baselines_path = self.settings.data_dir / "catalogs" / "baselines.json"
        baselines_data = self._load_json(baselines_path, {"baselines": []})
        existing_names = {
            b.get("name", "").lower(): i
            for i, b in enumerate(baselines_data.get("baselines", []))
        }

        new_baselines = []
        for bl_data in extracted_baselines:
            confidence = bl_data.get("confidence", 0)
            status = bl_data.get("status", "auto_merge")
            name = bl_data.get("name", "")

            if not name:
                stats.skipped += 1
                continue

            name_lower = name.lower()
            if name_lower in existing_names:
                # Update existing baseline with newer data if available
                idx = existing_names[name_lower]
                existing = baselines_data["baselines"][idx]
                if bl_data.get("metrics") and not existing.get("metrics"):
                    existing["metrics"] = bl_data["metrics"]
                stats.updated += 1
            elif confidence >= self.settings.survey_confidence_threshold_baseline:
                if status == "auto_merge":
                    new_entry = {
                        "name": name,
                        "venue": bl_data.get("venue", "Unknown"),
                        "type": bl_data.get("task", "unknown"),
                        "description": bl_data.get("description", ""),
                        "applicable_tasks": [bl_data.get("task", "unknown")],
                        "source": "survey_extracted",
                    }
                    new_baselines.append(new_entry)
                    stats.added += 1
                else:
                    stats.flagged += 1
            else:
                stats.skipped += 1

        if new_baselines:
            baselines_data.setdefault("baselines", []).extend(new_baselines)
            self._save_json(baselines_path, baselines_data)

        return stats

    def _update_datasets(self, extracted_datasets: list[dict]) -> UpdateStats:
        """Update dataset catalog from extracted insights."""
        stats = UpdateStats()

        if not extracted_datasets:
            return stats

        datasets_path = self.settings.data_dir / "catalogs" / "datasets.json"
        datasets_data = self._load_json(datasets_path, {"datasets": []})
        existing_names = {
            d.get("name", "").lower(): i
            for i, d in enumerate(datasets_data.get("datasets", []))
        }

        new_datasets = []
        for ds_data in extracted_datasets:
            confidence = ds_data.get("confidence", 0)
            status = ds_data.get("status", "auto_merge")
            name = ds_data.get("name", "")

            if not name:
                stats.skipped += 1
                continue

            name_lower = name.lower()
            if name_lower in existing_names:
                stats.updated += 1
            elif confidence >= self.settings.survey_confidence_threshold_dataset:
                if status == "auto_merge":
                    new_entry = {
                        "name": name,
                        "type": ds_data.get("type", "unknown"),
                        "description": ds_data.get("description", ""),
                        "resolution": ds_data.get("resolution", "unknown"),
                        "year": ds_data.get("year", 2024),
                        "source": "survey_extracted",
                    }
                    new_datasets.append(new_entry)
                    stats.added += 1
                else:
                    stats.flagged += 1
            else:
                stats.skipped += 1

        if new_datasets:
            datasets_data.setdefault("datasets", []).extend(new_datasets)
            self._save_json(datasets_path, datasets_data)

        return stats

    def _update_tech_patterns(self, extracted_trends: list[dict]) -> UpdateStats:
        """Update dynamic tech transfer patterns from extracted insights.
        
        Writes to data/catalogs/dynamic_patterns.json instead of modifying
        tech_transfer.py source code. TechTransferLibrary loads these at init.
        """
        stats = UpdateStats()

        if not extracted_trends:
            return stats

        dynamic_path = self.settings.dynamic_patterns_path
        dynamic_data = self._load_json(dynamic_path, {"patterns": []})
        existing_names = {
            p.get("method_name", "").lower(): i
            for i, p in enumerate(dynamic_data.get("patterns", []))
        }

        # Also check against hardcoded patterns
        from ideaspark.tools.tech_transfer import TRANSFER_PATTERNS
        hardcoded_names = {p.method_name.lower() for p in TRANSFER_PATTERNS}

        new_patterns = []
        for trend_data in extracted_trends:
            confidence = trend_data.get("confidence", 0)
            status = trend_data.get("status", "auto_merge")
            method_name = trend_data.get("method_name", "")

            if not method_name:
                stats.skipped += 1
                continue

            name_lower = method_name.lower()
            if name_lower in hardcoded_names or name_lower in existing_names:
                stats.skipped += 1
                continue

            if confidence >= 0.7:
                if status == "auto_merge":
                    new_entry = {
                        "source_domain": trend_data.get("source_domain", "Unknown"),
                        "method_name": method_name,
                        "description": trend_data.get("description", ""),
                        "applicable_painpoints": trend_data.get("applicable_painpoints", []),
                        "example_application": trend_data.get("example_application", ""),
                        "key_insight": trend_data.get("key_insight", ""),
                        "target_disciplines": [self.discipline_id],
                        "confidence": confidence,
                        "source": "survey_extracted",
                    }
                    new_patterns.append(new_entry)
                    stats.added += 1
                else:
                    stats.flagged += 1
            else:
                stats.skipped += 1

        if new_patterns:
            dynamic_data.setdefault("patterns", []).extend(new_patterns)
            self._save_json(dynamic_path, dynamic_data)

        return stats

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _find_similar_painpoint(
        description: str, existing: dict[str, str], threshold: float = 0.6
    ) -> Optional[str]:
        """
        Find a similar existing pain point by keyword overlap.
        
        Args:
            description: New pain point description (lowercase)
            existing: Map of {description_lower: pain_point_id}
            threshold: Minimum overlap ratio to consider a match
            
        Returns:
            Matched pain point ID or None
        """
        new_words = set(description.split())
        if not new_words:
            return None

        best_match_id = None
        best_overlap = 0.0

        for existing_desc, pp_id in existing.items():
            existing_words = set(existing_desc.split())
            if not existing_words:
                continue
            overlap = len(new_words & existing_words) / max(
                len(new_words | existing_words), 1
            )
            if overlap > best_overlap:
                best_overlap = overlap
                best_match_id = pp_id

        return best_match_id if best_overlap >= threshold else None

    def _save_update_report(self, report: UpdateReport) -> None:
        """Save update report to disk."""
        updates_dir = self.insights_dir / "updates"
        updates_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = updates_dir / f"update_{timestamp}.json"
        report.save(report_path)

        # Also save as Markdown for human readability
        md_path = updates_dir / f"update_{timestamp}.md"
        md_path.write_text(report.to_markdown(), encoding="utf-8")

    def _mark_surveys_processed(self, paper_ids: list[str]) -> None:
        """Record survey paper IDs that have been processed."""
        processed_path = self.insights_dir / "processed_surveys.json"
        processed = self._load_json(processed_path, {"processed_ids": []})
        
        existing_ids = set(processed.get("processed_ids", []))
        existing_ids.update(paper_ids)
        processed["processed_ids"] = list(existing_ids)
        
        self._save_json(processed_path, processed)

    def get_processed_survey_ids(self) -> set[str]:
        """Get the set of already-processed survey paper IDs."""
        processed_path = self.insights_dir / "processed_surveys.json"
        processed = self._load_json(processed_path, {"processed_ids": []})
        return set(processed.get("processed_ids", []))

    @staticmethod
    def _load_json(path: Path, default: dict) -> dict:
        """Load JSON file with fallback to default."""
        if not path.exists():
            return default
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Error loading {path}: {e}")
            return default

    @staticmethod
    def _save_json(path: Path, data: dict) -> None:
        """Save data to JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
