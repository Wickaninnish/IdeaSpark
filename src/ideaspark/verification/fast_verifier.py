"""Level 1 Fast Verifier — quick sanity check using v4-flash.

Takes the top-3 highest priority claims and performs a lightweight
verification using the fast model (deepseek-v4-flash). Each claim gets
at most 1 round of tool calling (vs 3 in full verification).

If any claim is flagged as a "red flag" (high contradiction / no support),
the idea is sent to targeted_refine or select_painpoint instead of the
expensive Level 2 full verification.
"""

import json
import logging
import re
from dataclasses import dataclass
from typing import Optional

from ideaspark.agents.base_agent import BaseAgent
from ideaspark.llm.base import BaseLLM, TaskType
from ideaspark.models import Claim

logger = logging.getLogger(__name__)


@dataclass
class FastVerifyResult:
    """Result of a Level 1 fast verification."""

    action: str  # "proceed" | "reject"
    quick_confidence: float
    red_flags: list[str]
    checked_claims: int

    def to_dict(self) -> dict:
        return {
            "action": self.action,
            "quick_confidence": round(self.quick_confidence, 4),
            "red_flags": self.red_flags,
            "checked_claims": self.checked_claims,
        }


class FastVerifier(BaseAgent):
    """Lightweight Level 1 verifier using the fast model.

    Checks top-3 claims with at most 1 tool round each.
    """

    def __init__(self, llm: Optional[BaseLLM] = None):
        super().__init__(
            name="FastVerifier",
            llm=llm,
            prompt_file=None,  # Inline prompt (no yaml)
            temperature=0.2,
            task_type=TaskType.FAST,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def verify(
        self,
        idea_title: str,
        idea_hypothesis: str,
        claims: list[Claim],
    ) -> FastVerifyResult:
        """Run a fast verification on the top-N claims.

        Uses lightweight retrieval to gather evidence before LLM check.

        Args:
            idea_title: The idea title.
            idea_hypothesis: The idea hypothesis.
            claims: List of Claim objects (already sorted by priority desc).

        Returns:
            FastVerifyResult
        """
        # Take top-3 claims by priority
        top_claims = claims[:3]

        if not top_claims:
            return FastVerifyResult(
                action="proceed",
                quick_confidence=0.5,
                red_flags=[],
                checked_claims=0,
            )

        # Lightweight retrieval: gather evidence for each claim
        claim_evidence = self._retrieve_evidence(top_claims)

        red_flags: list[str] = []
        confidence_scores: list[float] = []

        for claim in top_claims:
            evidence = claim_evidence.get(claim.statement, "")
            verdict = self._check_single_claim(idea_title, idea_hypothesis, claim, evidence)
            confidence_scores.append(verdict["confidence"])
            if verdict.get("red_flag"):
                red_flags.append(
                    f"[{claim.claim_type.value}] {claim.statement[:60]}... "
                    f"→ {verdict['reason']}"
                )

        avg_confidence = (
            sum(confidence_scores) / len(confidence_scores)
            if confidence_scores
            else 0.0
        )

        # Decision: reject if any red flag or average confidence < 0.3
        if red_flags or avg_confidence < 0.3:
            return FastVerifyResult(
                action="reject",
                quick_confidence=avg_confidence,
                red_flags=red_flags,
                checked_claims=len(top_claims),
            )

        return FastVerifyResult(
            action="proceed",
            quick_confidence=avg_confidence,
            red_flags=[],
            checked_claims=len(top_claims),
        )

    def _retrieve_evidence(self, claims: list[Claim]) -> dict[str, str]:
        """Lightweight retrieval: gather evidence for each claim from vector store.

        Returns a dict mapping claim.statement -> concatenated evidence text.
        """
        evidence_map: dict[str, str] = {}
        try:
            from ideaspark.knowledge.vectorstore import get_vector_store
            vector_store = get_vector_store()
        except Exception as e:
            logger.debug(f"[FastVerifier] Vector store unavailable, skipping retrieval: {e}")
            return evidence_map

        for claim in claims:
            try:
                # Use claim statement as query for lightweight retrieval
                results = vector_store.retrieve(claim.statement, top_k=3)
                if results:
                    # Concatenate top results as evidence
                    evidence_parts = []
                    for r in results:
                        title = r.get("metadata", {}).get("title", "")
                        doc = r.get("document", "")
                        sim = r.get("similarity", 0)
                        if doc:
                            evidence_parts.append(f"[{title}] (sim={sim:.2f}): {doc[:500]}")
                    if evidence_parts:
                        evidence_map[claim.statement] = "\n---\n".join(evidence_parts)
            except Exception as e:
                logger.debug(f"[FastVerifier] Evidence retrieval failed for claim: {e}")
                continue

        return evidence_map

    def run(self, input_data: dict) -> dict:
        """Implement BaseAgent.run() for FastVerifier.

        Args:
            input_data: Dict containing:
                - idea_title: str
                - idea_hypothesis: str
                - claims: list[Claim]

        Returns:
            Dict containing fast_verify_result.
        """
        idea_title = input_data.get("idea_title", "")
        idea_hypothesis = input_data.get("idea_hypothesis", "")
        claims = input_data.get("claims", [])
        result = self.verify(idea_title, idea_hypothesis, claims)
        return {"fast_verify_result": result.to_dict()}

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _check_single_claim(
        self,
        idea_title: str,
        idea_hypothesis: str,
        claim: Claim,
        evidence: str = "",
    ) -> dict:
        """Check a single claim using the fast model with retrieved evidence.

        Returns a dict with keys: confidence (float), red_flag (bool), reason (str).
        """
        evidence_section = ""
        if evidence:
            evidence_section = (
                f"\n## 检索到的相关文献\n{evidence}\n\n"
                "请结合上述文献证据评估声明的可信度。如果文献支持声明，提高 confidence；"
                "如果文献与声明矛盾，降低 confidence 并设置 red_flag=true。\n"
            )

        prompt = (
            "你是一个研究想法的快速验证专家。请评估以下研究声明的可信度。\n\n"
            f"## 研究想法\n标题: {idea_title}\n假设: {idea_hypothesis}\n\n"
            f"## 待验证声明\n类型: {claim.claim_type.value}\n"
            f"声明: {claim.statement}\n"
            f"{evidence_section}"
            "请用 JSON 格式回答:\n"
            '{"confidence": 0.0-1.0, "red_flag": true/false, '
            '"reason": "简短理由"}\n\n'
            "confidence 含义:\n"
            "- >= 0.7: 高度可信，有现有研究支撑\n"
            "- 0.4-0.7: 一般可信，部分支撑\n"
            "- < 0.4: 可信度低，缺乏支撑或存在明显矛盾\n\n"
            "red_flag = true 当且仅当:\n"
            "- 声明与已知事实明显矛盾\n"
            "- 声明涉及不存在的方法/数据集\n"
            "- 声明在技术上明显不可行"
        )

        try:
            response = self._call_llm(prompt)
            return self._parse_verdict(response)
        except Exception as e:
            logger.warning(f"[FastVerifier] Claim check failed: {e}")
            # Fail-open: give moderate confidence
            return {"confidence": 0.5, "red_flag": False, "reason": f"检查失败: {e}"}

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
                mapped = FastVerifier._STRING_TO_FLOAT_MAP.get(value.strip().upper())
                if mapped is not None:
                    return mapped
        return default

    @staticmethod
    def _parse_verdict(response: str) -> dict:
        """Parse LLM response into a verdict dict."""
        try:
            json_match = re.search(r"\{[\s\S]*\}", response)
            if json_match:
                # Pre-clean: remove trailing commas before } or ] (common LLM error)
                json_str = re.sub(r",\s*([}\]])", r"\1", json_match.group())
                data = json.loads(json_str)
                return {
                    "confidence": FastVerifier._safe_float(data.get("confidence", 0.5), default=0.5),
                    "red_flag": bool(data.get("red_flag", False)),
                    "reason": str(data.get("reason", "")),
                }
        except (json.JSONDecodeError, ValueError):
            pass

        return {"confidence": 0.5, "red_flag": False, "reason": "解析失败，默认中等置信度"}
