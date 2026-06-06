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
            task_type=TaskType.REASONING,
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
        response = self._call_llm(user_prompt)

        claims = self._parse_claims(response, idea.id)
        # Sort by priority descending
        claims.sort(key=lambda c: c.verification_priority, reverse=True)

        logger.info(f"[{self.name}] Extracted {len(claims)} claims")
        return claims

    def _parse_claims(self, response: str, idea_id: str) -> list[Claim]:
        """Parse LLM response into Claim objects.
        
        Args:
            response: Raw LLM response text
            idea_id: Parent idea ID for generating claim IDs
            
        Returns:
            List of Claim objects
        """
        try:
            # Extract JSON array from response
            json_match = re.search(r'\[[\s\S]*\]', response)
            if not json_match:
                raise ValueError("No JSON array found in response")

            data = json.loads(json_match.group())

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

                claim = Claim(
                    id=claim_id,
                    claim_type=claim_type,
                    statement=item.get("statement", ""),
                    source_context=item.get("source_context", ""),
                    verification_priority=max(1, min(5, int(item.get("verification_priority", 3)))),
                )
                claims.append(claim)

            return claims

        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"[{self.name}] Failed to parse claims: {e}")
            # Generate a minimal set of fallback claims from the idea
            return self._generate_fallback_claims(idea_id)

    def _generate_fallback_claims(self, idea_id: str) -> list[Claim]:
        """Generate minimal fallback claims when LLM parsing fails.
        
        Returns:
            A minimal list of generic claims
        """
        return [
            Claim(
                id=f"claim_{idea_id}_fallback_001",
                claim_type=ClaimType.NOVELTY,
                statement="该研究组合是全新的，尚无高度相似的已发表工作",
                source_context="核心创新声明",
                verification_priority=5,
            ),
            Claim(
                id=f"claim_{idea_id}_fallback_002",
                claim_type=ClaimType.FEASIBILITY,
                statement="所提出的技术路线在现有工具和框架下可实现",
                source_context="技术可行性",
                verification_priority=4,
            ),
            Claim(
                id=f"claim_{idea_id}_fallback_003",
                claim_type=ClaimType.METHOD,
                statement="所迁移的方法在目标场景下有效",
                source_context="方法论假设",
                verification_priority=3,
            ),
        ]
