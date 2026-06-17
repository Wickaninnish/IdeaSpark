"""Insight validator - Quality assessment and cross-validation for extracted survey insights."""

import json
import logging
import re
from typing import Optional

from ideaspark.config.settings import get_settings
from ideaspark.llm.base import BaseLLM, Message
from ideaspark.models import SurveyInsights

logger = logging.getLogger(__name__)


class InsightValidator:
    """Validate and quality-assure extracted survey insights before merging.
    
    Implements three validation strategies:
    1. Confidence filtering - Low-confidence items are flagged, not auto-merged
    2. Cross-validation - Items mentioned by multiple surveys get confidence boost
    3. LLM secondary review - Final consistency check on merged results
    """

    def __init__(self, llm: Optional[BaseLLM] = None):
        """
        Initialize the validator.
        
        Args:
            llm: LLM client for secondary review (optional)
        """
        self.llm = llm
        self.settings = get_settings()

    def validate_insights(self, insights: SurveyInsights) -> SurveyInsights:
        """
        Apply confidence filtering and cross-validation to insights.
        
        Args:
            insights: Raw extracted insights
            
        Returns:
            Validated insights with updated confidence scores and flags
        """
        # Apply confidence thresholds
        insights.pain_points = self._filter_by_confidence(
            insights.pain_points,
            self.settings.survey_confidence_threshold_painpoint,
        )
        insights.baselines = self._filter_by_confidence(
            insights.baselines,
            self.settings.survey_confidence_threshold_baseline,
        )
        insights.datasets = self._filter_by_confidence(
            insights.datasets,
            self.settings.survey_confidence_threshold_dataset,
        )
        insights.tech_trends = self._filter_by_confidence(
            insights.tech_trends,
            0.7,  # Default threshold for tech trends
        )

        # Cross-validate: boost confidence for items mentioned across sources
        if len(insights.source_papers) > 1:
            insights = self._cross_validate(insights)

        # LLM secondary review (optional)
        if self.llm:
            try:
                insights = self._llm_secondary_review(insights)
            except Exception as e:
                logger.warning(f"LLM secondary review failed: {e}")

        return insights

    def _filter_by_confidence(
        self, items: list[dict], threshold: float
    ) -> list[dict]:
        """
        Filter items by confidence threshold.
        
        Items below threshold are marked as 'pending_review' instead of removed.
        """
        filtered = []
        for item in items:
            confidence = item.get("confidence", 0)
            if confidence >= threshold:
                item["status"] = "auto_merge"
            else:
                item["status"] = "pending_review"
            filtered.append(item)
        return filtered

    def _cross_validate(self, insights: SurveyInsights) -> SurveyInsights:
        """
        Annotate items with a grounding status across multiple survey sources.

        M3 FIX: the previous implementation boosted confidence by
        ``0.1 * num_sources`` for any item whose confidence was already >= 0.6.
        That REWARDED the LLM's own self-reported confidence and amplified
        confident hallucinations — high self-confidence is exactly what a
        hallucinated item looks like.

        True grounding would verify each item's key text (dataset/baseline name,
        core noun phrase) against the source abstract it was extracted from.
        The current data structures do not carry that linkage: SurveyInsights
        only exposes ``source_papers`` (IDs, not text), and the extractor merges
        all abstracts before extraction, so per-item provenance is lost.

        Given that, we follow the conservative fallback: NEVER inflate confidence
        from self-confidence. We only RETAIN existing confidence and annotate each
        item with a ``grounded`` flag and a ``validation_note`` so downstream
        consumers and reviewers know the item could not be source-grounded.
        """
        num_sources = len(insights.source_papers)
        if num_sources <= 1:
            return insights

        note = (
            f"cross-source grounding unavailable: extracted from {num_sources} "
            f"merged survey abstracts without per-item source linkage; "
            f"confidence left unchanged (not boosted)."
        )

        for items in [
            insights.pain_points,
            insights.baselines,
            insights.datasets,
            insights.tech_trends,
        ]:
            for item in items:
                # Mark as not source-grounded; do NOT touch confidence.
                item["grounded"] = False
                item["validation_note"] = note

        return insights

    def _llm_secondary_review(self, insights: SurveyInsights) -> SurveyInsights:
        """
        Use LLM to perform a secondary review of the extracted insights.
        
        Checks for:
        - Logical consistency
        - Duplicate entries
        - Obvious errors or contradictions
        """
        # Build a summary of insights for LLM review
        summary_parts = []
        if insights.pain_points:
            pp_names = [pp.get("description", "")[:50] for pp in insights.pain_points[:10]]
            summary_parts.append(f"痛点({len(insights.pain_points)}): " + "; ".join(pp_names))
        if insights.baselines:
            bl_names = [bl.get("name", "") for bl in insights.baselines[:10]]
            summary_parts.append(f"基线方法({len(insights.baselines)}): " + "; ".join(bl_names))
        if insights.datasets:
            ds_names = [ds.get("name", "") for ds in insights.datasets[:10]]
            summary_parts.append(f"数据集({len(insights.datasets)}): " + "; ".join(ds_names))
        if insights.tech_trends:
            tt_names = [tt.get("method_name", "") for tt in insights.tech_trends[:10]]
            summary_parts.append(f"技术趋势({len(insights.tech_trends)}): " + "; ".join(tt_names))

        if not summary_parts:
            return insights

        summary_text = "\n".join(summary_parts)

        prompt = f"""请对以下从综述论文中提取的领域知识进行质量审查，检查：
1. 是否有明显的重复项（名称不同但实质相同）
2. 是否有逻辑矛盾
3. 是否有明显的事实错误
4. 各类别的置信度是否合理

提取结果摘要：
{summary_text}

请以JSON格式输出审查结果：
{{
  "issues": [
    {{
      "type": "duplicate|contradiction|factual_error|confidence_issue",
      "description": "问题描述",
      "affected_items": ["相关项目名称或描述"]
    }}
  ],
  "overall_quality": "high|medium|low",
  "recommendation": "accept|review|reject"
}}"""

        messages = [
            Message(
                role="system",
                content="你是遥感与深度学习领域的资深审稿人，擅长审查知识提取结果的准确性。"
            ),
            Message(role="user", content=prompt),
        ]

        response = self.llm.chat(messages, temperature=0.2)
        json_match = re.search(r"\{[\s\S]*\}", response.content)
        if not json_match:
            logger.warning("No JSON found in LLM secondary review response")
            return insights

        try:
            data = json.loads(json_match.group())
            issues = data.get("issues", [])

            # Flag items mentioned in issues
            for issue in issues:
                affected = issue.get("affected_items", [])
                issue_type = issue.get("type", "")
                for items in [
                    insights.pain_points,
                    insights.baselines,
                    insights.datasets,
                    insights.tech_trends,
                ]:
                    for item in items:
                        item_name = (
                            item.get("name", "")
                            or item.get("description", "")[:50]
                            or item.get("method_name", "")
                        )
                        if any(a.lower() in item_name.lower() for a in affected):
                            item["review_flag"] = issue_type

            # Store review metadata
            insights.confidence_scores["llm_review"] = {
                "overall_quality": data.get("overall_quality", "unknown"),
                "recommendation": data.get("recommendation", "review"),
                "issue_count": len(issues),
            }

        except json.JSONDecodeError as e:
            logger.error(f"Error parsing LLM review response: {e}")

        return insights

    def check_conflict_with_existing(
        self,
        new_items: list[dict],
        existing_items: list[dict],
        key_field: str = "name",
    ) -> list[dict]:
        """
        Check for conflicts between new items and existing knowledge base entries.
        
        Args:
            new_items: Newly extracted items
            existing_items: Current knowledge base entries
            key_field: Field to use for matching
            
        Returns:
            New items with 'conflict' flag added where applicable
        """
        existing_map = {}
        for item in existing_items:
            key = item.get(key_field, "").strip().lower()
            if key:
                existing_map[key] = item

        for new_item in new_items:
            key = new_item.get(key_field, "").strip().lower()
            if key in existing_map:
                new_item["conflict"] = "needs_review"
                new_item["conflicting_with"] = key

        return new_items
