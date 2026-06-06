"""Adversarial Verification Agent for Research Verification Runtime.

Performs adversarial search to find refutation evidence for each claim.
Uses the ReAct tool-calling pattern from BaseAgent.
"""

import json
import logging
import re
from typing import Any, Optional

from ideaspark.agents.base_agent import BaseAgent
from ideaspark.llm.base import BaseLLM, TaskType
from ideaspark.models import (
    Claim,
    ClaimVerdict,
    EvidenceItem,
    IdeaProposal,
    RelationType,
    VerificationStatus,
)

logger = logging.getLogger(__name__)


class VerificationAgent(BaseAgent):
    """Adversarial Reviewer Agent that actively seeks refutation evidence.
    
    For each claim, this agent:
    1. Generates adversarial search queries (prove me wrong)
    2. Calls search tools to find counter-evidence
    3. Analyzes results for prior art, overlap, contradictions
    4. Returns a structured ClaimVerdict
    """

    def __init__(self, llm: Optional[BaseLLM] = None):
        """Initialize Verification Agent.
        
        Args:
            llm: LLM client (defaults to reasoning model for careful analysis)
        """
        super().__init__(
            name="VerificationAgent",
            llm=llm,
            prompt_file="verification.yaml",
            temperature=0.2,  # Low temperature for consistent evaluation
            task_type=TaskType.REASONING,
        )

    def run(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Verify a single claim.
        
        Args:
            input_data: Dict containing:
                - claim: Claim object
                - idea: IdeaProposal object (for context)
                
        Returns:
            Dict containing:
                - verdict: ClaimVerdict object
                - raw_response: Raw LLM response
        """
        claim = input_data.get("claim")
        idea = input_data.get("idea")

        if not isinstance(claim, Claim):
            raise ValueError("Input must contain a Claim")

        verdict = self.verify_claim(claim, idea)
        return {"verdict": verdict}

    def verify_all(
        self,
        claims: list[Claim],
        idea: Optional[IdeaProposal] = None,
    ) -> list[ClaimVerdict]:
        """Verify all claims sequentially.
        
        Claims are processed in priority order (highest first).
        
        Args:
            claims: List of claims to verify
            idea: Optional idea context
            
        Returns:
            List of ClaimVerdict objects
        """
        # Sort by priority (already sorted in ClaimExtractor, but ensure)
        sorted_claims = sorted(claims, key=lambda c: c.verification_priority, reverse=True)

        verdicts = []
        for claim in sorted_claims:
            try:
                verdict = self.verify_claim(claim, idea)
                verdicts.append(verdict)
            except Exception as e:
                logger.warning(f"[{self.name}] Failed to verify claim {claim.id}: {e}")
                # Return insufficient_evidence verdict on failure
                verdicts.append(ClaimVerdict(
                    claim_id=claim.id,
                    status=VerificationStatus.INSUFFICIENT_EVIDENCE,
                    confidence=0.3,
                    weakness=[f"验证过程出错: {str(e)}"],
                ))
            # Clear memory between claims to avoid context bleed
            self.clear_memory()

        return verdicts

    def verify_experiment_design(
        self,
        claim: Claim,
        idea: Optional[IdeaProposal] = None,
    ) -> ClaimVerdict:
        """Verify experiment design claims (benchmark/dataset consistency).
        
        Checks:
        - Are the evaluation metrics standard for this domain?
        - Are the datasets commonly used for this task?
        - Are baselines appropriate?
        
        Args:
            claim: A benchmark or dataset type claim
            idea: Optional idea context
            
        Returns:
            ClaimVerdict with experiment validation evidence
        """
        user_prompt = (
            f"验证以下实验设计断言的合理性:\n\n"
            f"断言: {claim.statement}\n"
            f"上下文: {claim.source_context}\n\n"
            f"研究方向: {idea.title if idea else 'N/A'}\n"
            f"目标痛点: {idea.painpoint if idea else 'N/A'}\n\n"
            f"请执行以下验证:\n"
            f"1. 搜索该领域的标准benchmark和评估指标 (如 DOTA用mAP, ImageNet用Top-1 Acc)\n"
            f"2. 验证所提数据集是否适合该任务\n"
            f"3. 检查评估指标是否与领域惯例一致\n"
            f"4. 验证对比基线是否为公认SOTA\n\n"
            f"输出JSON格式的verdict，包含status, evidence, overlap_level, confidence, "
            f"weakness, remaining_novelty字段。"
        )

        logger.info(
            f"[{self.name}] Verifying experiment design: {claim.id}"
        )

        response = self._call_llm_with_tools(user_prompt, max_tool_rounds=2)
        return self._parse_verdict(response, claim.id)

    def verify_code_feasibility(
        self,
        claim: Claim,
        idea: Optional[IdeaProposal] = None,
    ) -> ClaimVerdict:
        """Verify code/implementation feasibility claims.
        
        Checks:
        - Do the referenced APIs actually exist?
        - Are required libraries available and maintained?
        - Can the proposed architecture be implemented with existing tools?
        - Flags "Hallucinated API" risks
        
        Args:
            claim: A feasibility or architecture type claim
            idea: Optional idea context
            
        Returns:
            ClaimVerdict with code validation evidence
        """
        user_prompt = (
            f"验证以下代码/实现可行性断言:\n\n"
            f"断言: {claim.statement}\n"
            f"上下文: {claim.source_context}\n\n"
            f"研究方向: {idea.title if idea else 'N/A'}\n"
            f"关键组件: {', '.join(idea.key_components) if idea and idea.key_components else 'N/A'}\n\n"
            f"请执行以下验证:\n"
            f"1. 搜索关键API/模块是否真实存在 (如 timm.models.xxx, torch.nn.xxx)\n"
            f"2. 验证依赖的开源库是否可用且维护中\n"
            f"3. 检查是否存在类似的开源实现可供参考\n"
            f"4. 标记可能的 'Hallucinated API' 风险 (LLM生成的不存在的接口)\n\n"
            f"输出JSON格式的verdict，包含status, evidence, overlap_level, confidence, "
            f"weakness, remaining_novelty字段。"
        )

        logger.info(
            f"[{self.name}] Verifying code feasibility: {claim.id}"
        )

        response = self._call_llm_with_tools(user_prompt, max_tool_rounds=2)
        verdict = self._parse_verdict(response, claim.id)

        # Flag hallucinated API risk in weakness if evidence is contradicting
        has_contradictions = any(
            ev.relation_type == RelationType.CONTRADICTS
            for ev in verdict.evidence
        )
        if has_contradictions and "Hallucinated API" not in " ".join(verdict.weakness):
            verdict.weakness.append("⚠️ Hallucinated API 风险：部分引用的接口/模块可能不存在")

        return verdict

    def verify_claim(
        self,
        claim: Claim,
        idea: Optional[IdeaProposal] = None,
    ) -> ClaimVerdict:
        """Verify a single claim using the most appropriate strategy.
        
        Routes to specialized verification methods based on claim type:
        - BENCHMARK/DATASET claims → verify_experiment_design
        - FEASIBILITY/ARCHITECTURE claims → verify_code_feasibility
        - Others → adversarial search (default)
        
        Args:
            claim: The claim to verify
            idea: Optional idea context for richer queries
            
        Returns:
            ClaimVerdict with evidence and assessment
        """
        from ideaspark.models import ClaimType

        # Route to specialized verification based on claim type
        if claim.claim_type in (ClaimType.BENCHMARK, ClaimType.DATASET):
            return self.verify_experiment_design(claim, idea)
        elif claim.claim_type in (ClaimType.FEASIBILITY, ClaimType.ARCHITECTURE):
            return self.verify_code_feasibility(claim, idea)

        # Default: adversarial search
        return self._verify_claim_adversarial(claim, idea)

    def _verify_claim_adversarial(
        self,
        claim: Claim,
        idea: Optional[IdeaProposal] = None,
    ) -> ClaimVerdict:
        """Default adversarial verification for novelty/method claims.
        
        Args:
            claim: The claim to verify
            idea: Optional idea context for richer queries
            
        Returns:
            ClaimVerdict with evidence and assessment
        """
        # Build prompt with claim and idea context
        user_prompt = self._format_user_prompt(
            claim_id=claim.id,
            claim_type=claim.claim_type.value,
            statement=claim.statement,
            source_context=claim.source_context,
            priority=claim.verification_priority,
            idea_title=idea.title if idea else "N/A",
            transferred_method=idea.transferred_method if idea else "N/A",
            source_domain=idea.source_domain if idea else "N/A",
            painpoint=idea.painpoint if idea else "N/A",
        )

        logger.info(
            f"[{self.name}] Verifying claim (adversarial): {claim.id} "
            f"({claim.claim_type.value}, priority={claim.verification_priority})"
        )

        # Use tool-calling ReAct loop for adversarial search
        response = self._call_llm_with_tools(
            user_prompt,
            max_tool_rounds=3,
        )

        # Parse the verdict from response
        verdict = self._parse_verdict(response, claim.id)
        return verdict

    def _parse_verdict(self, response: str, claim_id: str) -> ClaimVerdict:
        """Parse LLM response into a ClaimVerdict.
        
        Args:
            response: Raw LLM response text
            claim_id: The claim ID being verified
            
        Returns:
            ClaimVerdict object
        """
        try:
            json_match = re.search(r'\{[\s\S]*\}', response)
            if not json_match:
                raise ValueError("No JSON found in response")

            data = json.loads(json_match.group())

            # Parse status
            raw_status = data.get("status", "insufficient_evidence")
            try:
                status = VerificationStatus(raw_status)
            except ValueError:
                status = VerificationStatus.INSUFFICIENT_EVIDENCE

            # Parse evidence items
            evidence_list = []
            for ev in data.get("evidence", []):
                if not isinstance(ev, dict):
                    continue
                try:
                    relation = RelationType(ev.get("relation_type", "neutral"))
                except ValueError:
                    relation = RelationType.NEUTRAL

                evidence_list.append(EvidenceItem(
                    source=ev.get("source", ""),
                    title=ev.get("title", ""),
                    content=ev.get("content", "")[:500],
                    url=ev.get("url", ""),
                    relevance_score=max(0, min(1, float(ev.get("relevance_score", 0.5)))),
                    relation_type=relation,
                ))

            return ClaimVerdict(
                claim_id=claim_id,
                status=status,
                evidence=evidence_list,
                overlap_level=max(0, min(1, float(data.get("overlap_level", 0)))),
                confidence=max(0, min(1, float(data.get("confidence", 0.5)))),
                weakness=data.get("weakness", []),
                remaining_novelty=data.get("remaining_novelty", []),
            )

        except (json.JSONDecodeError, ValueError, TypeError) as e:
            logger.warning(f"[{self.name}] Failed to parse verdict for {claim_id}: {e}")
            return ClaimVerdict(
                claim_id=claim_id,
                status=VerificationStatus.INSUFFICIENT_EVIDENCE,
                confidence=0.3,
                weakness=[f"验证结果解析失败: {str(e)}"],
            )
