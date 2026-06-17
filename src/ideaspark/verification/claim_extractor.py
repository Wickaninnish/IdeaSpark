"""Claim Extraction module for Research Verification Runtime.

Extracts verifiable claims from research proposals using LLM.
"""

import json
import logging
import re
from typing import Any, Optional

from ideaspark.agents.base_agent import BaseAgent
from ideaspark.llm.base import BaseLLM, TaskType
from ideaspark.models import Claim, ClaimType, IdeaProposal

logger = logging.getLogger(__name__)


class ClaimExtractor(BaseAgent):
    """Extract verifiable claims from a research proposal.
    
    Decomposes a research idea into 5-8 independently verifiable claims,
    each with a type and verification priority.
    """

    def __init__(self, llm: Optional[BaseLLM] = None):
        """Initialize Claim Extractor.
        
        Args:
            llm: LLM client (defaults to reasoning model)
        """
        super().__init__(
            name="ClaimExtractor",
            llm=llm,
            prompt_file="claim_extractor.yaml",
            temperature=0.3,
            task_type=TaskType.FAST,
        )

    def run(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Extract claims from an idea proposal.
        
        Args:
            input_data: Dict containing:
                - idea: IdeaProposal object
                
        Returns:
            Dict containing:
                - claims: list[Claim]
                - raw_response: Raw LLM response
        """
        idea = input_data.get("idea")
        if not isinstance(idea, IdeaProposal):
            raise ValueError("Input must contain an IdeaProposal")

        claims = self.extract_claims(idea)
        return {"claims": claims}

    def extract_claims(self, idea: IdeaProposal) -> list[Claim]:
        """Extract verifiable claims from an idea proposal.
        
        Args:
            idea: The research idea to decompose
            
        Returns:
            List of extracted Claim objects, sorted by priority (high first)
        """
        user_prompt = self._format_user_prompt(
            title=idea.title,
            hypothesis=idea.hypothesis,
            source_domain=idea.source_domain,
            transferred_method=idea.transferred_method,
            painpoint=idea.painpoint,
            key_components=", ".join(idea.key_components),
            expected_gain=idea.expected_gain,
        )

        logger.info(f"[{self.name}] Extracting claims from: {idea.title}")
        # M8: parse with one retry-on-failure before idea-aware fallback.
        schema_hint = (
            '[{"id": "claim_001", "claim_type": "novelty|method|dataset|'
            'benchmark|architecture|feasibility", "statement": "...", '
            '"source_context": "...", "verification_priority": 1-5}]'
        )
        try:
            data = self._call_llm_json(user_prompt, schema_hint=schema_hint, array=True)
            claims = self._claims_from_list(data, idea.id)
            if not claims:
                raise ValueError("No valid claims parsed")
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(
                f"[{self.name}] Claim extraction failed after retry ({e}); "
                f"using DEGRADED idea-aware fallback claims"
            )
            claims = self._generate_fallback_claims(idea)

        # Sort by priority descending
        claims.sort(key=lambda c: c.verification_priority, reverse=True)

        logger.info(f"[{self.name}] Extracted {len(claims)} claims")
        return claims

    def _claims_from_list(self, data: Any, idea_id: str) -> list[Claim]:
        """Build Claim objects from a parsed JSON list."""
        if not isinstance(data, list):
            raise ValueError("Expected a JSON array")

        claims = []
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                continue

            # Validate claim_type
            raw_type = item.get("claim_type", "method")
            try:
                claim_type = ClaimType(raw_type)
            except ValueError:
                claim_type = ClaimType.METHOD

            # Generate stable claim ID
            claim_id = item.get("id", f"claim_{idea_id}_{i:03d}")

            claims.append(Claim(
                id=claim_id,
                claim_type=claim_type,
                statement=item.get("statement", ""),
                source_context=item.get("source_context", ""),
                verification_priority=max(1, min(5, int(item.get("verification_priority", 3)))),
            ))

        return claims

    def _parse_claims(self, response: str, idea_id: str) -> list[Claim]:
        """Parse LLM response into Claim objects (legacy single-shot parser)."""
        try:
            data = self.extract_json(response, array=True)
            return self._claims_from_list(data, idea_id)
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"[{self.name}] Failed to parse claims: {e}")
            return []

    def _generate_fallback_claims(self, idea: IdeaProposal) -> list[Claim]:
        """Generate idea-aware fallback claims when LLM parsing fails.

        M8: Instead of idea-agnostic boilerplate (which causes the pipeline to
        "verify" generic claims), these claims reference the actual idea's
        title/method/hypothesis so downstream verification stays meaningful.
        Each claim is flagged as degraded via source_context.

        Returns:
            A minimal list of idea-specific claims.
        """
        idea_id = idea.id
        title = idea.title or "该研究"
        method = idea.transferred_method or "所提方法"
        source = idea.source_domain or "源领域"
        painpoint = idea.painpoint or "目标痛点"
        hypothesis = idea.hypothesis or ""
        gain = idea.expected_gain or "预期提升"

        degraded = "[extraction_degraded] 自动降级生成，未经LLM结构化提取"

        claims = [
            Claim(
                id=f"claim_{idea_id}_fallback_001",
                claim_type=ClaimType.NOVELTY,
                statement=(
                    f"将{method}（源自{source}）应用于'{painpoint}'是全新的组合，"
                    f"尚无高度相似的已发表工作（'{title}'）"
                ),
                source_context=degraded,
                verification_priority=5,
            ),
            Claim(
                id=f"claim_{idea_id}_fallback_002",
                claim_type=ClaimType.FEASIBILITY,
                statement=(
                    f"'{title}'所提出的技术路线（{method}）在现有工具和框架下可实现"
                ),
                source_context=degraded,
                verification_priority=4,
            ),
            Claim(
                id=f"claim_{idea_id}_fallback_003",
                claim_type=ClaimType.METHOD,
                statement=(
                    (hypothesis.strip() or f"{method}在'{painpoint}'场景下有效")
                ),
                source_context=degraded,
                verification_priority=3,
            ),
            Claim(
                id=f"claim_{idea_id}_fallback_004",
                claim_type=ClaimType.FEASIBILITY,
                statement=f"'{title}'可达成预期效果：{gain}",
                source_context=degraded,
                verification_priority=2,
            ),
        ]
        return claims
