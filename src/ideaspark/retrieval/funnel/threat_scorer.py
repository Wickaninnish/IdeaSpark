"""Stage 5: Cheap LLM Threat Scoring for Funnel Retrieval Architecture.

Batches top papers (from multi-view scoring) into a single fast-model
LLM call to score 4 threat dimensions per paper:
  - architecture_overlap: Do they share architectural components?
  - claim_overlap: Do they make overlapping claims?
  - experimental_overlap: Same datasets/benchmarks?
  - transfer_overlap: Same technology transfer source?

Returns papers enriched with threat_scores dict and overall_threat.
Falls back to multi-view aggregated_threat on LLM failure.
"""

import json
import logging
import re
from typing import Optional

from ideaspark.models import IdeaProposal

logger = logging.getLogger(__name__)


class ThreatScorer:
    """Batch cheap-LLM threat scoring for top candidate papers.

    Uses the fast model (e.g. deepseek-v4-flash) in a single
    batched call to assign 4-dimensional threat scores to the
    most dangerous papers identified by multi-view scoring.
    """

    _STRING_TO_FLOAT_MAP: dict[str, float] = {
        "HIGH": 0.85, "STRONG": 0.85, "FULL": 0.9,
        "MODERATE": 0.5, "MEDIUM": 0.5, "PARTIAL": 0.4,
        "LOW": 0.2, "WEAK": 0.2, "NONE": 0.0, "NO": 0.0,
        "YES": 0.8, "UNKNOWN": 0.5,
    }

    def __init__(self):
        """Initialize ThreatScorer with lazy-loaded fast LLM."""
        self._llm = None

    @property
    def llm(self):
        """Lazy-load the fast LLM client."""
        if self._llm is None:
            from ideaspark.llm.deepseek import DeepSeekClient
            from ideaspark.config.settings import get_settings

            settings = get_settings()
            self._llm = DeepSeekClient(
                model=settings.fast_model or settings.deepseek_model,
            )
        return self._llm

    def score(
        self,
        idea: IdeaProposal,
        papers: list[dict],
        top_n: int = 20,
    ) -> list[dict]:
        """Batch threat-score papers using the fast LLM.

        Args:
            idea: The research idea to score threats against.
            papers: Papers from multi-view scoring (sorted by threat).
            top_n: Max papers to score with LLM (batched in one call).

        Returns:
            Papers enriched with threat_scores dict and overall_threat.
            Sorted by overall_threat descending.
        """
        if not papers:
            return []

        # Take top papers for LLM scoring
        candidates = papers[:min(top_n, len(papers))]

        try:
            from ideaspark.llm.base import Message

            prompt = self._build_prompt(idea, candidates)
            response = self.llm.chat(
                messages=[Message(role="user", content=prompt)],
                temperature=0.2,
                max_tokens=4000,
            )
            scored = self._parse_response(response.content, candidates)

            if scored:
                logger.info(
                    f"[ThreatScorer] LLM scored {len(scored)} papers, "
                    f"top threat={scored[0].get('overall_threat', 0):.3f}"
                )
                return scored

        except Exception as e:
            logger.warning(f"[ThreatScorer] LLM threat scoring failed: {e}")

        # Fallback: use multi-view aggregated_threat as overall_threat
        logger.info("[ThreatScorer] Falling back to multi-view scores")
        for p in candidates:
            p["threat_scores"] = {
                "architecture_overlap": 0.0,
                "claim_overlap": 0.0,
                "experimental_overlap": 0.0,
                "transfer_overlap": 0.0,
            }
            p["overall_threat"] = float(p.get("aggregated_threat", 0.0))

        candidates.sort(
            key=lambda p: float(p.get("overall_threat", 0.0)),
            reverse=True,
        )
        return candidates

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_prompt(idea: IdeaProposal, papers: list[dict]) -> str:
        """Build the batched threat scoring prompt."""
        # Build paper table
        paper_rows = []
        for i, p in enumerate(papers):
            title = p.get("title", p.get("metadata", {}).get("title", "?"))
            abstract = p.get("abstract", "")[:200]
            venue = p.get("venue", "")
            year = p.get("year", "")
            paper_rows.append(
                f"| P{i+1} | {title[:80]} | {venue} | {year} | {abstract[:120]} |"
            )

        papers_table = "\n".join(paper_rows)

        return (
            "你是一位研究新颖性评估专家。请评估以下论文列表中的每篇论文"
            "对给定研究想法的威胁程度。\n\n"
            f"## 研究想法\n"
            f"标题: {idea.title}\n"
            f"假设: {idea.hypothesis}\n"
            f"迁移方法: {idea.transferred_method}\n"
            f"来源领域: {idea.source_domain}\n"
            f"关键组件: {', '.join(idea.key_components) if idea.key_components else 'N/A'}\n\n"
            f"## 候选论文列表 ({len(papers)} 篇)\n"
            f"| ID | 标题 | 来源 | 年份 | 摘要片段 |\n"
            f"|---|---|---|---|---|\n"
            f"{papers_table}\n\n"
            "## 评分要求\n"
            "对每篇论文，在以下4个维度上评分（0.0-1.0）：\n\n"
            "1. **architecture_overlap** (架构重叠度): "
            "该论文是否使用相同/相似的架构组件（backbone/decoder/loss/fusion）？\n"
            "2. **claim_overlap** (声明重叠度): "
            "该论文是否做出类似的研究声明或贡献？\n"
            "3. **experimental_overlap** (实验重叠度): "
            "该论文是否在相同数据集/基准上评估？\n"
            "4. **transfer_overlap** (迁移重叠度): "
            "该论文是否使用了相同的技术迁移路径？\n\n"
            "## 输出格式\n"
            "请用 JSON 数组格式输出，每篇论文一个对象：\n"
            '[\n'
            '  {\n'
            '    "paper_id": "P1",\n'
            '    "architecture_overlap": 0.75,\n'
            '    "claim_overlap": 0.60,\n'
            '    "experimental_overlap": 0.30,\n'
            '    "transfer_overlap": 0.15\n'
            '  },\n'
            '  ...\n'
            ']\n\n'
            "评分指南:\n"
            "- 0.0-0.2: 完全不重叠\n"
            "- 0.3-0.5: 部分重叠\n"
            "- 0.6-0.8: 显著重叠\n"
            "- 0.9-1.0: 几乎相同\n\n"
            "只输出 JSON 数组，不要输出其他内容。"
        )

    @staticmethod
    def _parse_response(
        response: str,
        papers: list[dict],
    ) -> Optional[list[dict]]:
        """Parse LLM threat scoring response and merge into papers."""
        try:
            json_match = re.search(r"\[[\s\S]*\]", response)
            if not json_match:
                return None

            json_str = json_match.group()
            json_str = re.sub(r",\s*([}\]])", r"\1", json_str)
            data = json.loads(json_str)

            if not isinstance(data, list):
                return None

            # Build lookup: P1 → index 0, P2 → index 1, etc.
            scores_by_id: dict[str, dict] = {}
            for item in data:
                if isinstance(item, dict):
                    pid = str(item.get("paper_id", ""))
                    scores_by_id[pid] = item

            for i, paper in enumerate(papers):
                pid = f"P{i+1}"
                scores = scores_by_id.get(pid, {})

                arch = ThreatScorer._safe_float(
                    scores.get("architecture_overlap", 0.0)
                )
                claim = ThreatScorer._safe_float(
                    scores.get("claim_overlap", 0.0)
                )
                exp = ThreatScorer._safe_float(
                    scores.get("experimental_overlap", 0.0)
                )
                transfer = ThreatScorer._safe_float(
                    scores.get("transfer_overlap", 0.0)
                )

                overall = (
                    0.30 * arch + 0.35 * claim
                    + 0.20 * exp + 0.15 * transfer
                )

                paper["threat_scores"] = {
                    "architecture_overlap": round(arch, 4),
                    "claim_overlap": round(claim, 4),
                    "experimental_overlap": round(exp, 4),
                    "transfer_overlap": round(transfer, 4),
                }
                paper["overall_threat"] = round(overall, 4)

            papers.sort(
                key=lambda p: float(p.get("overall_threat", 0.0)),
                reverse=True,
            )
            return papers

        except (json.JSONDecodeError, ValueError, TypeError) as e:
            logger.warning(f"[ThreatScorer] Parse failed: {e}")
            return None

    @classmethod
    def _safe_float(cls, value, default: float = 0.5) -> float:
        """Convert a value to float, handling string labels."""
        if isinstance(value, (int, float)):
            return max(0.0, min(1.0, float(value)))
        if isinstance(value, str):
            try:
                return max(0.0, min(1.0, float(value)))
            except ValueError:
                mapped = cls._STRING_TO_FLOAT_MAP.get(value.strip().upper())
                if mapped is not None:
                    return mapped
        return default
