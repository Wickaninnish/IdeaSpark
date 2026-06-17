"""Level 3 Final Audit — one-shot R1 cross-validation.

Executed once after verification_decision returns "accept".
Uses deepseek-v4-pro (TaskType.REASONING) to do a complete
cross-validation of all claims, verdicts, and the overall idea.

Returns one of:
- "pass": idea is solid, proceed to finalize
- "conditional_pass": idea is acceptable with minor caveats
- "reject": fundamental issue found, go back to select_painpoint
"""

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Optional

from ideaspark.agents.base_agent import BaseAgent
from ideaspark.llm.base import BaseLLM, TaskType

logger = logging.getLogger(__name__)


@dataclass
class AuditResult:
    """Result of a Level 3 final audit."""

    verdict: str  # "pass" | "conditional_pass" | "reject"
    confidence: float
    summary: str
    caveats: list[str]

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "confidence": round(self.confidence, 4),
            "summary": self.summary,
            "caveats": self.caveats,
        }


class FinalAuditor(BaseAgent):
    """One-shot R1 final audit for accepted research ideas."""

    def __init__(self, llm: Optional[BaseLLM] = None):
        super().__init__(
            name="FinalAuditor",
            llm=llm,
            prompt_file=None,  # Inline prompt
            temperature=0.3,
            task_type=TaskType.REASONING,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def audit(
        self,
        idea_title: str,
        idea_hypothesis: str,
        claims: list[dict],
        claim_verdicts: list[dict],
        verification_result: Optional[dict] = None,
        threat_papers: Optional[list[dict]] = None,
    ) -> AuditResult:
        """Run a one-shot R1 audit on the fully verified idea.

        Args:
            idea_title: Idea title.
            idea_hypothesis: Idea hypothesis.
            claims: List of claim dicts.
            claim_verdicts: List of verdict dicts.
            verification_result: Optional full VerificationResult dict.
            threat_papers: Optional list of threat papers from funnel retrieval.

        Returns:
            AuditResult
        """
        prompt = self._build_prompt(
            idea_title, idea_hypothesis, claims, claim_verdicts, verification_result,
            threat_papers=threat_papers,
        )

        try:
            response = self._call_llm(prompt)
            return self._parse_response(response)
        except Exception as e:
            logger.warning(f"[FinalAuditor] Audit failed: {e}")
            # Fail-open: conditional pass on error
            return AuditResult(
                verdict="conditional_pass",
                confidence=0.5,
                summary=f"审计过程出错 ({e})，条件性通过",
                caveats=["审计未能完成"],
            )

    def run(self, input_data: dict) -> dict:
        """Implement BaseAgent.run() for FinalAuditor.

        Args:
            input_data: Dict containing:
                - idea_title: str
                - idea_hypothesis: str
                - claims: list[dict]
                - claim_verdicts: list[dict]
                - verification_result: Optional[dict]

        Returns:
            Dict containing audit_result.
        """
        result = self.audit(
            idea_title=input_data.get("idea_title", ""),
            idea_hypothesis=input_data.get("idea_hypothesis", ""),
            claims=input_data.get("claims", []),
            claim_verdicts=input_data.get("claim_verdicts", []),
            verification_result=input_data.get("verification_result"),
            threat_papers=input_data.get("threat_papers"),
        )
        return {"audit_result": result.to_dict()}

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @staticmethod
    def _build_prompt(
        idea_title: str,
        idea_hypothesis: str,
        claims: list[dict],
        claim_verdicts: list[dict],
        verification_result: Optional[dict],
        threat_papers: Optional[list[dict]] = None,
    ) -> str:
        """Build the audit prompt."""
        claims_text = "\n".join(
            f"- [{c.get('claim_type', '?')}] {c.get('statement', '')}"
            for c in claims
        )

        verdicts_text = "\n".join(
            f"- claim_id={v.get('claim_id', '?')}: "
            f"status={v.get('status', '?')}, "
            f"overlap={v.get('overlap_level', '?')}, "
            f"evidence_count={len(v.get('evidence', []))}"
            for v in claim_verdicts
        )

        confidence_info = ""
        if verification_result:
            confidence_info = (
                f"\n综合置信度: {verification_result.get('overall_confidence', 'N/A')}\n"
                f"矛盾比例: {verification_result.get('contradiction_ratio', 'N/A')}\n"
                f"可行性置信度: {verification_result.get('feasibility_confidence', 'N/A')}\n"
            )

        prompt = (
            "你是一位资深审稿人，请对以下经过验证的研究想法做最终审计。\n\n"
            f"## 研究想法\n标题: {idea_title}\n假设: {idea_hypothesis}\n\n"
            f"## 已提取的声明 ({len(claims)} 条)\n{claims_text}\n\n"
            f"## 验证结果\n{verdicts_text}\n"
            f"{confidence_info}\n"
        )

        # Append threat paper context when available
        if threat_papers:
            threat_lines = []
            for i, tp in enumerate(threat_papers[:10], 1):
                title = tp.get("title", tp.get("metadata", {}).get("title", "?"))
                year = tp.get("year", tp.get("metadata", {}).get("year", "?"))
                score = tp.get("overall_threat", tp.get("threat_score", "?"))
                if isinstance(score, float):
                    score = f"{score:.2f}"
                threat_lines.append(
                    f"| {i} | {title[:80]} | {year} | {score} |"
                )

            prompt += (
                f"\n## 最具威胁的竞争论文（漏斗检索识别）\n"
                f"| # | 标题 | 年份 | 威胁分 |\n"
                f"|---|---|---|---|\n"
                + "\n".join(threat_lines) +
                f"\n\n请特别关注：上述论文中是否存在会使该想法失去新颖性的 prior art？\n"
            )

        prompt += (
            "## 审计要求\n"
            "1. 交叉验证所有声明之间是否存在内在矛盾\n"
            "2. 评估整体研究的学术贡献是否足够发表在顶级会议/期刊\n"
            "3. 判断方法论是否可行且合理\n"
            "4. 给出最终裁决\n\n"
            "请用 JSON 格式回答:\n"
            '{"verdict": "pass"|"conditional_pass"|"reject",\n'
            ' "confidence": 0.0-1.0,\n'
            ' "summary": "一句话总结",\n'
            ' "caveats": ["注意事项1", "注意事项2"]}\n\n'
            "verdict 含义:\n"
            "- pass: 研究想法质量高，可以直接进入提案生成\n"
            "- conditional_pass: 基本可行但有一些需要注意的局限性\n"
            "- reject: 存在根本性问题，应回到痛点选择阶段"
        )

        return prompt

    _STRING_TO_FLOAT_MAP: dict[str, float] = {
        "HIGH": 0.8, "STRONG": 0.8, "FULL": 0.9,
        "MODERATE": 0.5, "MEDIUM": 0.5, "PARTIAL": 0.4,
        "LOW": 0.2, "WEAK": 0.2, "NONE": 0.0,
    }

    @staticmethod
    def _safe_float(value, default=0.5) -> float:
        """Convert a value to float, handling string labels like 'MODERATE'."""
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value)
            except ValueError:
                mapped = FinalAuditor._STRING_TO_FLOAT_MAP.get(value.strip().upper())
                if mapped is not None:
                    return mapped
        return default

    @staticmethod
    def _parse_response(response: str) -> AuditResult:
        """Parse LLM response into AuditResult."""
        try:
            json_match = re.search(r"\{[\s\S]*\}", response)
            if json_match:
                # Pre-clean: remove trailing commas before } or ] (common LLM error)
                json_str = re.sub(r",\s*([}\]])", r"\1", json_match.group())
                data = json.loads(json_str)
                verdict = data.get("verdict", "conditional_pass")
                if verdict not in ("pass", "conditional_pass", "reject"):
                    verdict = "conditional_pass"
                return AuditResult(
                    verdict=verdict,
                    confidence=FinalAuditor._safe_float(data.get("confidence", 0.5), default=0.5),
                    summary=str(data.get("summary", "")),
                    caveats=data.get("caveats", []),
                )
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"[FinalAuditor] Parse failed: {e}")

        return AuditResult(
            verdict="conditional_pass",
            confidence=0.5,
            summary="审计结果解析失败，条件性通过",
            caveats=["解析失败"],
        )
