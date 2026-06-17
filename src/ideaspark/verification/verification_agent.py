"""Adversarial Verification Agent for Research Verification Runtime.

Performs adversarial search to find refutation evidence for each claim.
Uses the ReAct tool-calling pattern from BaseAgent.
"""

import json
import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Optional

import numpy as np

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

    # String label → float value mapping for LLM outputs
    _STRING_TO_FLOAT_MAP: dict[str, float] = {
        "HIGH": 0.8, "STRONG": 0.8, "FULL": 0.9,
        "MODERATE": 0.5, "MEDIUM": 0.5, "PARTIAL": 0.4,
        "LOW": 0.2, "WEAK": 0.2, "NONE": 0.0,
    }

    @staticmethod
    def _safe_float(value: Any, default: float = 0.5) -> float:
        """Convert a value to float, handling string labels gracefully.

        LLMs sometimes output string labels like 'MODERATE', 'LOW', 'medium'
        instead of numeric float values. This method maps those labels to
        sensible numeric equivalents before falling back to the default.

        Args:
            value: The value to convert (int, float, or str).
            default: Fallback value if conversion fails.

        Returns:
            float value.
        """
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value)
            except ValueError:
                mapped = VerificationAgent._STRING_TO_FLOAT_MAP.get(value.strip().upper())
                if mapped is not None:
                    return mapped
        return default

    # Minimum cosine similarity for an evidence item to be considered grounded
    # in an actually-retrieved document (H3).
    _GROUNDING_SIM_THRESHOLD = 0.6

    @property
    def embedding_model(self):
        """Lazy-load the shared embedding model (same util as EvidenceAligner)."""
        if getattr(self, "_embedding_model", None) is None:
            try:
                from ideaspark.knowledge.vectorstore import get_embedding_model
                self._embedding_model = get_embedding_model()
            except Exception as e:
                logger.debug(f"[{self.name}] Embedding model unavailable: {e}")
                self._embedding_model = False  # sentinel: tried and failed
        return self._embedding_model or None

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
        """Verify all claims with top-3 priority batch first, then expand.
        
        Optimization: first verify only the top-3 highest priority claims
        using a single batch LLM call. If overall confidence is high enough,
        skip remaining claims. Otherwise, verify remaining claims in
        parallel groups (P1-5).
        
        Args:
            claims: List of claims to verify
            idea: Optional idea context
            
        Returns:
            List of ClaimVerdict objects
        """
        # Sort by priority (already sorted in ClaimExtractor, but ensure)
        sorted_claims = sorted(claims, key=lambda c: c.verification_priority, reverse=True)

        # Phase 1: Batch verify top-3 claims
        top_claims = sorted_claims[:3]
        remaining_claims = sorted_claims[3:]

        verdicts = []
        if top_claims:
            try:
                batch_verdicts = self._verify_claims_batch(top_claims, idea)
                verdicts.extend(batch_verdicts)
            except Exception as e:
                logger.warning(f"[{self.name}] Batch verification failed, falling back to individual: {e}")
                # Fall back to individual verification for top claims
                for claim in top_claims:
                    try:
                        verdict = self.verify_claim(claim, idea)
                        verdicts.append(verdict)
                    except Exception as e2:
                        logger.warning(f"[{self.name}] Failed to verify claim {claim.id}: {e2}")
                        verdicts.append(ClaimVerdict(
                            claim_id=claim.id,
                            status=VerificationStatus.INSUFFICIENT_EVIDENCE,
                            confidence=0.3,
                            weakness=[f"验证过程出错: {str(e2)}"],
                        ))
                    self.clear_memory()

            # Phase 2: Check if we need to verify remaining claims
            # Only expand if top-3 verdicts show borderline confidence
            should_expand = self._should_expand_verification(verdicts)
            
            if should_expand and remaining_claims:
                logger.info(
                    f"[{self.name}] Top-3 verdicts borderline, expanding to {len(remaining_claims)} remaining claims"
                )
                # P1-5: 分组批量 + 并行验证剩余 claims
                expanded_verdicts = self._verify_remaining_parallel(remaining_claims, idea)
                verdicts.extend(expanded_verdicts)
            else:
                # For remaining claims, return lightweight insufficient_evidence verdicts
                for claim in remaining_claims:
                    verdicts.append(ClaimVerdict(
                        claim_id=claim.id,
                        status=VerificationStatus.INSUFFICIENT_EVIDENCE,
                        confidence=0.5,
                        weakness=["未进入深度验证（top-3 已足够判断）"],
                    ))

        return verdicts

    def _verify_remaining_parallel(
        self,
        claims: list[Claim],
        idea: Optional[IdeaProposal] = None,
    ) -> list[ClaimVerdict]:
        """P1-5: 并行验证剩余 claims，每条使用独立的无状态 agent 会话。
        
        先尝试分组批量（每 3 条一组），组间并行；
        批量失败时降级为逐条并行验证。
        """
        from ideaspark.config.settings import get_settings
        settings = get_settings()
        max_workers = settings.verification_parallel_workers

        # 分组批量：每 3 条一组
        groups = [claims[i:i+3] for i in range(0, len(claims), 3)]

        if len(groups) == 1 and len(groups[0]) <= 3:
            # 单组，直接批量验证
            try:
                return self._verify_claims_batch(groups[0], idea)
            except Exception as e:
                logger.warning(f"[{self.name}] Single batch failed, falling back to parallel individual: {e}")
                return self._verify_claims_parallel(claims, idea, max_workers)

        # 多组并行批量验证
        results: dict[int, list[ClaimVerdict]] = {}
        results_lock = threading.Lock()

        def _verify_group(idx: int, group: list[Claim]) -> None:
            worker = VerificationAgent(llm=self._llm)
            try:
                group_verdicts = worker._verify_claims_batch(group, idea)
                with results_lock:
                    results[idx] = group_verdicts
            except Exception as e:
                logger.warning(f"[{self.name}] Batch group {idx} failed, falling back to individual: {e}")
                # 降级为逐条验证
                group_verdicts = []
                for claim in group:
                    try:
                        verdict = worker.verify_claim(claim, idea)
                        group_verdicts.append(verdict)
                    except Exception as e2:
                        group_verdicts.append(ClaimVerdict(
                            claim_id=claim.id,
                            status=VerificationStatus.INSUFFICIENT_EVIDENCE,
                            confidence=0.3,
                            weakness=[f"验证出错: {e2}"],
                        ))
                    worker.clear_memory()
                with results_lock:
                    results[idx] = group_verdicts

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = [ex.submit(_verify_group, i, g) for i, g in enumerate(groups)]
            for f in as_completed(futures):
                try:
                    f.result()  # 触发异常（如果有）
                except Exception as e:
                    logger.error(f"[{self.name}] Parallel verification error: {e}")

        # 按组顺序合并结果
        all_verdicts = []
        for i in range(len(groups)):
            all_verdicts.extend(results.get(i, [
                ClaimVerdict(
                    claim_id=c.id,
                    status=VerificationStatus.INSUFFICIENT_EVIDENCE,
                    confidence=0.3,
                    weakness=["并行验证组丢失"],
                ) for c in groups[i]
            ]))
        return all_verdicts

    def _verify_claims_parallel(
        self,
        claims: list[Claim],
        idea: Optional[IdeaProposal] = None,
        max_workers: int = 3,
    ) -> list[ClaimVerdict]:
        """P1-5: 逐条并行验证多条 claims，每条使用独立的无状态 agent 会话。"""
        results: dict[str, tuple[ClaimVerdict, list[dict]]] = {}
        results_lock = threading.Lock()

        def _verify_one(claim: Claim) -> None:
            worker = VerificationAgent(llm=self._llm)
            try:
                verdict = worker.verify_claim(claim, idea)
                papers = list(worker._collected_papers)
                with results_lock:
                    results[claim.id] = (verdict, papers)
            except Exception as e:
                with results_lock:
                    results[claim.id] = (ClaimVerdict(
                        claim_id=claim.id,
                        status=VerificationStatus.INSUFFICIENT_EVIDENCE,
                        confidence=0.3,
                        weakness=[f"验证出错: {e}"],
                    ), [])

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = [ex.submit(_verify_one, c) for c in claims]
            for f in as_completed(futures):
                try:
                    f.result()
                except Exception as e:
                    logger.error(f"[{self.name}] Parallel claim verification error: {e}")

        # 收集论文并按原顺序返回 verdicts
        for c in claims:
            if c.id in results:
                self._collected_papers.extend(results[c.id][1])

        return [results[c.id][0] if c.id in results else ClaimVerdict(
            claim_id=c.id,
            status=VerificationStatus.INSUFFICIENT_EVIDENCE,
            confidence=0.3,
            weakness=["并行验证结果丢失"],
        ) for c in claims]

    def _verify_claims_batch(
        self,
        claims: list[Claim],
        idea: Optional[IdeaProposal] = None,
    ) -> list[ClaimVerdict]:
        """Verify multiple claims in a single batch LLM call.
        
        Uses a single prompt to get verdicts for all claims at once,
        significantly reducing latency compared to serial verification.
        """
        claims_text = ""
        for i, claim in enumerate(claims):
            claims_text += (
                f"\n### Claim {i+1} (ID: {claim.id})\n"
                f"- Type: {claim.claim_type.value}\n"
                f"- Statement: {claim.statement}\n"
                f"- Context: {claim.source_context}\n"
                f"- Priority: {claim.verification_priority}\n"
            )

        idea_context = ""
        if idea:
            idea_context = (
                f"\n## Idea Context\n"
                f"- Title: {idea.title}\n"
                f"- Method: {idea.transferred_method} (from {idea.source_domain})\n"
                f"- Painpoint: {idea.painpoint}\n"
            )

        batch_prompt = (
            "你是一个严格的研究验证专家。请对以下研究声明进行批量对抗性验证。\n"
            "对每条声明，评估其可信度、与已有工作的重叠程度、以及剩余新颖性。\n\n"
            f"{idea_context}\n"
            f"## 待验证声明\n{claims_text}\n\n"
            "请以JSON数组格式输出每条声明的verdict：\n[\n"
        )
        for i, claim in enumerate(claims):
            batch_prompt += (
                f'  {{\n'
                f'    "claim_id": "{claim.id}",\n'
                f'    "status": "supported|partial_overlap|refuted|insufficient_evidence",\n'
                f'    "overlap_level": 0.0-1.0,\n'
                f'    "confidence": 0.0-1.0,\n'
                f'    "weakness": ["弱点1"],\n'
                f'    "remaining_novelty": ["新颖点1"],\n'
                f'    "evidence": [{{"source": "", "title": "", "content": "", "relation_type": "supports|contradicts|neutral", "relevance_score": 0.0-1.0}}]\n'
                f'  }}{"," if i < len(claims) - 1 else ""}\n'
            )
        batch_prompt += "]"

        logger.info(f"[{self.name}] Batch verifying {len(claims)} claims in single LLM call")
        papers_before = len(getattr(self, "_collected_papers", []) or [])
        response = self._call_llm_with_tools(batch_prompt, max_tool_rounds=3)
        tools_were_called = len(getattr(self, "_collected_papers", []) or []) > papers_before

        # Parse batch verdicts
        verdicts = self._parse_batch_verdicts(response, claims)
        # H3/H3b: reconcile each verdict's evidence against retrieved documents
        for v in verdicts:
            self._reconcile_evidence(v, tools_were_called)
        return verdicts

    def _parse_batch_verdicts(
        self,
        response: str,
        claims: list[Claim],
    ) -> list[ClaimVerdict]:
        """Parse batch verification response into ClaimVerdict objects."""
        try:
            json_match = re.search(r'\[[\s\S]*\]', response)
            if not json_match:
                raise ValueError("No JSON array found in batch verdict response")

            data_list = json.loads(json_match.group())
            if not isinstance(data_list, list):
                data_list = [data_list]

            # Build a map from claim_id to parsed verdict
            verdict_map = {}
            for item in data_list:
                if not isinstance(item, dict):
                    continue
                claim_id = item.get("claim_id", "")
                
                try:
                    status = VerificationStatus(item.get("status", "insufficient_evidence"))
                except ValueError:
                    status = VerificationStatus.INSUFFICIENT_EVIDENCE

                evidence_list = []
                for ev in item.get("evidence", []):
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
                        relevance_score=max(0, min(1, self._safe_float(ev.get("relevance_score", 0.5), default=0.5))),
                        relation_type=relation,
                    ))

                verdict_map[claim_id] = ClaimVerdict(
                    claim_id=claim_id,
                    status=status,
                    evidence=evidence_list,
                    overlap_level=max(0, min(1, self._safe_float(item.get("overlap_level", 0), default=0))),
                    confidence=max(0, min(1, self._safe_float(item.get("confidence", 0.5), default=0.5))),
                    weakness=item.get("weakness", []),
                    remaining_novelty=item.get("remaining_novelty", []),
                )

            # Map back to original claim order
            verdicts = []
            for claim in claims:
                if claim.id in verdict_map:
                    verdicts.append(verdict_map[claim.id])
                else:
                    verdicts.append(ClaimVerdict(
                        claim_id=claim.id,
                        status=VerificationStatus.INSUFFICIENT_EVIDENCE,
                        confidence=0.5,
                        weakness=["批量验证解析缺失"],
                    ))

            return verdicts

        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"[{self.name}] Failed to parse batch verdicts: {e}")
            # Return insufficient_evidence for all claims
            return [
                ClaimVerdict(
                    claim_id=claim.id,
                    status=VerificationStatus.INSUFFICIENT_EVIDENCE,
                    confidence=0.5,
                    weakness=[f"批量验证解析失败: {str(e)}"],
                )
                for claim in claims
            ]

    # ------------------------------------------------------------------
    # H3: Evidence grounding / reconciliation
    # ------------------------------------------------------------------

    def _reconcile_evidence(
        self,
        verdict: ClaimVerdict,
        tools_were_called: bool,
    ) -> None:
        """Cross-check each evidence item against actually-retrieved documents.

        H3: the LLM-emitted `evidence[]` is self-report. Here we tag each item
        with a boolean `grounded` flag by matching its title/url/content against
        the documents the tools actually returned (self._collected_papers),
        using case-insensitive substring match on title OR embedding cosine
        similarity >= threshold.

        H3b: if the verdict claims evidence but no tool ran in this session
        (collected_papers empty or tools_were_called is False), every item is
        marked ungrounded so it cannot inflate confidence downstream.

        Mutates verdict.evidence items in place (adds a `grounded` attribute).
        Fails safe: never raises.
        """
        try:
            papers = list(getattr(self, "_collected_papers", []) or [])
            has_retrieval = bool(papers) and tools_were_called

            if not verdict.evidence:
                return

            if not has_retrieval:
                # H3b: evidence present but nothing was actually retrieved.
                for ev in verdict.evidence:
                    ev.grounded = False
                if verdict.evidence:
                    logger.warning(
                        f"[{self.name}] Verdict {verdict.claim_id} has "
                        f"{len(verdict.evidence)} evidence item(s) but no tool "
                        f"retrieval occurred; marking all ungrounded."
                    )
                return

            # Precompute lowercased doc strings for substring matching
            doc_titles = []
            doc_blobs = []
            for p in papers:
                if not isinstance(p, dict):
                    continue
                title = str(p.get("title", "") or "")
                url = str(p.get("url", "") or "")
                abstract = str(p.get("abstract", "") or p.get("content", "") or "")
                doc_titles.append(title.lower())
                doc_blobs.append(f"{title} {abstract} {url}".lower())

            # Optional embedding-based matching
            doc_embs = None
            model = self.embedding_model
            if model is not None and doc_titles:
                try:
                    doc_texts = [
                        f"{str(p.get('title', '') or '')} {str(p.get('abstract', '') or p.get('content', '') or '')}"
                        for p in papers if isinstance(p, dict)
                    ]
                    doc_embs = model.encode(doc_texts, normalize_embeddings=True)
                except Exception as e:
                    logger.debug(f"[{self.name}] Doc embedding failed: {e}")
                    doc_embs = None

            for ev in verdict.evidence:
                ev.grounded = self._is_evidence_grounded(
                    ev, doc_titles, doc_blobs, doc_embs, model
                )

            grounded_n = sum(1 for ev in verdict.evidence if getattr(ev, "grounded", False))
            if grounded_n < len(verdict.evidence):
                logger.info(
                    f"[{self.name}] Verdict {verdict.claim_id}: "
                    f"{grounded_n}/{len(verdict.evidence)} evidence items grounded "
                    f"in retrieved documents."
                )
        except Exception as e:
            # Fail safe: on any error, do not crash; leave items conservatively ungrounded
            logger.warning(f"[{self.name}] Evidence reconciliation error: {e}")
            for ev in getattr(verdict, "evidence", []) or []:
                if not hasattr(ev, "grounded"):
                    ev.grounded = False

    def _is_evidence_grounded(
        self,
        ev: EvidenceItem,
        doc_titles: list[str],
        doc_blobs: list[str],
        doc_embs,
        model,
    ) -> bool:
        """Return True if an evidence item matches a retrieved document."""
        ev_title = (ev.title or "").strip().lower()
        ev_url = (ev.url or "").strip().lower()

        # 1) Case-insensitive substring match on title (both directions)
        if ev_title and len(ev_title) >= 8:
            for dt in doc_titles:
                if dt and (ev_title in dt or dt in ev_title):
                    return True

        # 2) URL match
        if ev_url and len(ev_url) >= 8:
            for blob in doc_blobs:
                if ev_url in blob:
                    return True

        # 3) Embedding cosine similarity match
        if doc_embs is not None and model is not None:
            try:
                ev_text = f"{ev.title} {ev.content}".strip()
                if ev_text:
                    ev_emb = model.encode(ev_text, normalize_embeddings=True)
                    sims = np.dot(doc_embs, ev_emb)
                    if float(np.max(sims)) >= self._GROUNDING_SIM_THRESHOLD:
                        return True
            except Exception as e:
                logger.debug(f"[{self.name}] Evidence embedding match failed: {e}")

        return False

    def _should_expand_verification(self, top_verdicts: list[ClaimVerdict]) -> bool:
        """Decide whether to expand verification beyond top-3 claims.
        
        Returns True if:
        - Average confidence is in the borderline range (0.35-0.7)
        - Any claim has a refuted status
        - Overall results are ambiguous
        """
        if not top_verdicts:
            return False

        avg_confidence = sum(v.confidence for v in top_verdicts) / len(top_verdicts)
        has_refuted = any(v.status == VerificationStatus.REFUTED for v in top_verdicts)
        
        # Expand if borderline confidence or has refuted claims
        return (0.35 <= avg_confidence <= 0.7) or has_refuted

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

        papers_before = len(getattr(self, "_collected_papers", []) or [])
        response = self._call_llm_with_tools(user_prompt, max_tool_rounds=4)
        tools_were_called = len(getattr(self, "_collected_papers", []) or []) > papers_before
        verdict = self._parse_verdict(response, claim.id)
        self._reconcile_evidence(verdict, tools_were_called)
        return verdict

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

        papers_before = len(getattr(self, "_collected_papers", []) or [])
        response = self._call_llm_with_tools(user_prompt, max_tool_rounds=4)
        tools_were_called = len(getattr(self, "_collected_papers", []) or []) > papers_before
        verdict = self._parse_verdict(response, claim.id)
        self._reconcile_evidence(verdict, tools_were_called)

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
        papers_before = len(getattr(self, "_collected_papers", []) or [])
        response = self._call_llm_with_tools(
            user_prompt,
            max_tool_rounds=5,
        )
        tools_were_called = len(getattr(self, "_collected_papers", []) or []) > papers_before

        # Parse the verdict from response
        verdict = self._parse_verdict(response, claim.id)
        self._reconcile_evidence(verdict, tools_were_called)
        return verdict

    def _parse_verdict(self, response: str, claim_id: str) -> ClaimVerdict:
        """Parse LLM response into a ClaimVerdict.

        Includes robust JSON repair for common LLM formatting errors:
        - Trailing commas before } or ]
        - Single quotes instead of double quotes
        - Unescaped quotes inside strings
        - Unclosed arrays/objects
        - Missing quotes around keys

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

            json_str = json_match.group()

            # Step 1: Remove trailing commas before } or ]
            json_str = re.sub(r',\s*([}\]])', r'\1', json_str)

            # Step 2: Try parsing directly
            try:
                data = json.loads(json_str)
            except json.JSONDecodeError:
                # Step 3: Attempt JSON repair
                data = self._repair_json(json_str)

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
                    relevance_score=max(0, min(1, self._safe_float(ev.get("relevance_score", 0.5), default=0.5))),
                    relation_type=relation,
                ))

            return ClaimVerdict(
                claim_id=claim_id,
                status=status,
                evidence=evidence_list,
                overlap_level=max(0, min(1, self._safe_float(data.get("overlap_level", 0), default=0))),
                confidence=max(0, min(1, self._safe_float(data.get("confidence", 0.5), default=0.5))),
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

    @staticmethod
    def _repair_json(json_str: str) -> dict:
        """Attempt to repair common JSON formatting errors from LLM output.

        Handles:
        - Single quotes instead of double quotes
        - Unescaped inner double quotes
        - Unclosed arrays/objects
        - Missing quotes around keys
        - Boolean/null Python-style values (True/False/None -> true/false/null)

        Args:
            json_str: Malformed JSON string

        Returns:
            Parsed dict

        Raises:
            json.JSONDecodeError: If repair fails
        """
        import re as _re

        s = json_str.strip()

        # Replace Python-style booleans and None
        s = _re.sub(r'\bTrue\b', 'true', s)
        s = _re.sub(r'\bFalse\b', 'false', s)
        s = _re.sub(r'\bNone\b', 'null', s)

        # Replace single-quoted strings with double-quoted strings
        # This is a simple heuristic; complex nested quotes may still fail
        def _replace_single_quotes(match):
            content = match.group(1)
            # Escape any double quotes inside the content
            content = content.replace('"', '\\"')
            return f'"{content}"'

        s = _re.sub(r"'([^']*)'", _replace_single_quotes, s)

        # Fix unquoted keys: look for patterns like word: or word = before :
        s = _re.sub(r'(?<=[{,])\s*(\w+)\s*:', r' "\1":', s)

        # Count brackets to try to close unclosed structures
        open_braces = s.count('{') - s.count('}')
        open_brackets = s.count('[') - s.count(']')

        if open_braces > 0:
            s += '}' * open_braces
        if open_brackets > 0:
            s += ']' * open_brackets

        # Try to use json_repair if available, otherwise use our repair
        try:
            import json_repair
            return json_repair.loads(s)
        except ImportError:
            pass

        return json.loads(s)
