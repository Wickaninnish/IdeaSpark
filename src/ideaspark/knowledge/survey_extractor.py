"""Survey insight extractor - Extract structured knowledge from survey papers via LLM."""

import json
import logging
import re
from datetime import datetime
from typing import Optional

from ideaspark.llm.base import BaseLLM, Message
from ideaspark.models import Paper, SurveyInsights

logger = logging.getLogger(__name__)


class SurveyInsightExtractor:
    """Extract structured domain insights from survey paper abstracts via LLM.
    
    Processes survey papers in batches, extracting:
    - Pain points (research challenges)
    - Baseline methods
    - Datasets
    - Technology trends / transfer patterns
    - Research directions
    Each extracted item includes a confidence score for quality filtering.
    """

    def __init__(self, llm: BaseLLM):
        """
        Initialize the extractor.
        
        Args:
            llm: LLM client instance for text generation
        """
        self.llm = llm

    def extract_insights(
        self,
        papers: list[Paper],
        batch_size: int = 5,
    ) -> SurveyInsights:
        """
        Extract structured insights from a list of survey papers.
        
        Processes papers in batches to avoid token limits, then
        aggregates the results into a single SurveyInsights object.
        
        Args:
            papers: List of survey Paper objects
            batch_size: Number of papers per LLM call (default 5)
            
        Returns:
            Aggregated SurveyInsights object
        """
        if not papers:
            return SurveyInsights(
                extracted_at=datetime.now().isoformat(),
            )

        all_pain_points = []
        all_baselines = []
        all_datasets = []
        all_tech_trends = []
        all_research_directions = []
        all_confidence = {}
        source_ids = []

        # Process in batches
        for i in range(0, len(papers), batch_size):
            batch = papers[i : i + batch_size]
            batch_ids = [p.paper_id for p in batch]
            source_ids.extend(batch_ids)

            # Build combined abstracts text for this batch
            abstracts_text = self._format_abstracts(batch)

            logger.info(
                f"Extracting insights from batch {i // batch_size + 1} "
                f"({len(batch)} papers)"
            )

            # Extract each category
            try:
                pp = self.extract_pain_points(abstracts_text)
                all_pain_points.extend(pp)
            except Exception as e:
                logger.error(f"Error extracting pain points from batch: {e}")

            try:
                bl = self.extract_baselines(abstracts_text)
                all_baselines.extend(bl)
            except Exception as e:
                logger.error(f"Error extracting baselines from batch: {e}")

            try:
                ds = self.extract_datasets(abstracts_text)
                all_datasets.extend(ds)
            except Exception as e:
                logger.error(f"Error extracting datasets from batch: {e}")

            try:
                tt = self.extract_tech_trends(abstracts_text)
                all_tech_trends.extend(tt)
            except Exception as e:
                logger.error(f"Error extracting tech trends from batch: {e}")

            try:
                rd = self.extract_research_directions(abstracts_text)
                all_research_directions.extend(rd)
            except Exception as e:
                logger.error(f"Error extracting research directions from batch: {e}")

        # Compute aggregate confidence scores
        all_confidence = self._compute_confidence_scores(
            all_pain_points, all_baselines, all_datasets, all_tech_trends
        )

        # Deduplicate across batches
        all_pain_points = self._deduplicate(all_pain_points, "description")
        all_baselines = self._deduplicate(all_baselines, "name")
        all_datasets = self._deduplicate(all_datasets, "name")
        all_tech_trends = self._deduplicate(all_tech_trends, "method_name")

        insights = SurveyInsights(
            source_papers=source_ids,
            extracted_at=datetime.now().isoformat(),
            pain_points=all_pain_points,
            baselines=all_baselines,
            datasets=all_datasets,
            tech_trends=all_tech_trends,
            research_directions=list(dict.fromkeys(all_research_directions)),  # deduplicate while preserving order
            confidence_scores=all_confidence,
        )

        logger.info(
            f"Extraction complete: {len(all_pain_points)} pain points, "
            f"{len(all_baselines)} baselines, {len(all_datasets)} datasets, "
            f"{len(all_tech_trends)} tech trends, "
            f"{len(all_research_directions)} research directions"
        )

        return insights

    # ------------------------------------------------------------------
    # Individual extractors
    # ------------------------------------------------------------------

    def extract_pain_points(self, abstracts: str) -> list[dict]:
        """Extract pain points (research challenges) from survey abstracts."""
        prompt = f"""你是一位遥感与深度学习领域的资深研究员。请分析以下综述论文摘要，提取其中提到的核心研究挑战和未解决问题。

{abstracts}

对于每个痛点，请提供：
- description: 痛点描述（中文，50-100字，需具体且可操作）
- category: 分类（data/model/task）
- severity: 严重程度（1-5，5最严重）
- frequency: 出现频率估算（1-100，多篇综述提到同一问题应更高）
- keywords: 关键词列表（英文，3-5个）
- confidence: 置信度（0-1，1表示非常确定该痛点真实存在且重要）

请以JSON格式输出：
{{
  "pain_points": [
    {{
      "description": "...",
      "category": "data|model|task",
      "severity": 1-5,
      "frequency": 1-100,
      "keywords": ["..."],
      "confidence": 0.0-1.0
    }}
  ]
}}"""
        return self._call_llm_and_parse(prompt, "pain_points")

    def extract_baselines(self, abstracts: str) -> list[dict]:
        """Extract baseline methods from survey abstracts."""
        prompt = f"""你是一位遥感与深度学习领域的资深研究员。请分析以下综述论文摘要，提取其中提到的重要基线方法和模型。

{abstracts}

对于每个基线方法，请提供：
- name: 方法/模型名称（英文，标准命名）
- venue: 发表会议/期刊（如"CVPR 2023"）
- year: 发表年份
- task: 主要适用任务（如"semantic_segmentation"）
- description: 简要描述（中文，50-100字）
- metrics: 常用评估指标（如["mIoU", "F1"]）
- confidence: 置信度（0-1）

请以JSON格式输出：
{{
  "baselines": [
    {{
      "name": "...",
      "venue": "...",
      "year": 2023,
      "task": "...",
      "description": "...",
      "metrics": ["..."],
      "confidence": 0.0-1.0
    }}
  ]
}}"""
        return self._call_llm_and_parse(prompt, "baselines")

    def extract_datasets(self, abstracts: str) -> list[dict]:
        """Extract datasets from survey abstracts."""
        prompt = f"""你是一位遥感与深度学习领域的资深研究员。请分析以下综述论文摘要，提取其中提到的重要数据集。

{abstracts}

对于每个数据集，请提供：
- name: 数据集名称
- type: 数据集类型（如"change_detection", "building_extraction"等）
- description: 简要描述（中文，30-80字）
- resolution: 空间分辨率
- year: 发布年份
- confidence: 置信度（0-1）

请以JSON格式输出：
{{
  "datasets": [
    {{
      "name": "...",
      "type": "...",
      "description": "...",
      "resolution": "...",
      "year": 2023,
      "confidence": 0.0-1.0
    }}
  ]
}}"""
        return self._call_llm_and_parse(prompt, "datasets")

    def extract_tech_trends(self, abstracts: str) -> list[dict]:
        """Extract technology transfer trends/patterns from survey abstracts."""
        prompt = f"""你是一位跨领域技术迁移专家。请分析以下综述论文摘要，提取其中隐含的技术迁移趋势和跨领域方法应用模式。

{abstracts}

对于每个技术迁移模式，请提供：
- source_domain: 源领域名称（如"Natural Language Processing"）
- method_name: 技术方法名称（英文）
- description: 方法描述（中文，50-100字）
- applicable_painpoints: 适用痛点关键词列表
- example_application: 在遥感中的应用示例（中文）
- key_insight: 迁移的核心洞察（中文）
- confidence: 置信度（0-1）

请以JSON格式输出：
{{
  "tech_trends": [
    {{
      "source_domain": "...",
      "method_name": "...",
      "description": "...",
      "applicable_painpoints": ["..."],
      "example_application": "...",
      "key_insight": "...",
      "confidence": 0.0-1.0
    }}
  ]
}}"""
        return self._call_llm_and_parse(prompt, "tech_trends")

    def extract_research_directions(self, abstracts: str) -> list[str]:
        """Extract promising research directions from survey abstracts."""
        prompt = f"""你是一位遥感与深度学习领域的资深研究员。请分析以下综述论文摘要，提取其中提到的有前景的未来研究方向。

{abstracts}

请列出5-10个具体的研究方向（中文，每个15-30字），以JSON格式输出：
{{
  "research_directions": [
    "研究方向1",
    "研究方向2"
  ]
}}"""
        result = self._call_llm_and_parse(prompt, "research_directions")
        return [r if isinstance(r, str) else str(r) for r in result]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _format_abstracts(self, papers: list[Paper]) -> str:
        """Format paper abstracts into a combined text for LLM input."""
        parts = []
        for i, paper in enumerate(papers):
            parts.append(
                f"Paper {i + 1}: {paper.title}\n"
                f"Year: {paper.year}, Citations: {paper.citation_count}\n"
                f"Abstract: {paper.abstract or '(No abstract available)'}"
            )
        return "\n\n".join(parts)

    def _call_llm_and_parse(self, prompt: str, key: str) -> list[dict]:
        """Call LLM with the given prompt and parse the JSON response for the given key."""
        if not self.llm:
            logger.warning("No LLM configured for survey insight extraction")
            return []

        messages = [
            Message(
                role="system",
                content=(
                    "你是遥感与深度学习领域的资深研究员，"
                    "擅长从综述论文中提取结构化的领域知识。"
                    "请严格按照要求的JSON格式输出，确保每个字段准确。"
                ),
            ),
            Message(role="user", content=prompt),
        ]

        try:
            response = self.llm.chat(messages, temperature=0.2)
            json_match = re.search(r"\{[\s\S]*\}", response.content)
            if not json_match:
                logger.warning(f"No JSON found in LLM response for {key}")
                return []

            data = json.loads(json_match.group())
            items = data.get(key, [])

            if not isinstance(items, list):
                logger.warning(f"Expected list for key '{key}', got {type(items)}")
                return []

            return items

        except json.JSONDecodeError as e:
            logger.error(f"JSON decode error for {key}: {e}")
            return []
        except Exception as e:
            logger.error(f"Error calling LLM for {key}: {e}")
            return []

    @staticmethod
    def _deduplicate(items: list[dict], key_field: str) -> list[dict]:
        """Deduplicate items by a key field, keeping the one with higher confidence."""
        seen = {}
        for item in items:
            key_val = item.get(key_field, "").strip().lower()
            if not key_val:
                continue
            if key_val not in seen:
                seen[key_val] = item
            else:
                # Keep the one with higher confidence
                existing_conf = seen[key_val].get("confidence", 0)
                new_conf = item.get("confidence", 0)
                if new_conf > existing_conf:
                    seen[key_val] = item
        return list(seen.values())

    @staticmethod
    def _compute_confidence_scores(
        pain_points: list[dict],
        baselines: list[dict],
        datasets: list[dict],
        tech_trends: list[dict],
    ) -> dict:
        """Compute aggregate confidence scores for each category."""
        def _avg(items: list[dict]) -> float:
            if not items:
                return 0.0
            scores = [item.get("confidence", 0) for item in items]
            return round(sum(scores) / len(scores), 3)

        return {
            "pain_points": _avg(pain_points),
            "baselines": _avg(baselines),
            "datasets": _avg(datasets),
            "tech_trends": _avg(tech_trends),
        }
