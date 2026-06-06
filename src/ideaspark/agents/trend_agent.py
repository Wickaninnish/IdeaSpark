"""Trend Agent for discovering emerging research directions."""

import json
import logging
import re
from typing import Any, Optional

from ideaspark.agents.base_agent import BaseAgent
from ideaspark.llm.base import BaseLLM, TaskType

logger = logging.getLogger(__name__)


class TrendAgent(BaseAgent):
    """Agent for monitoring arXiv trends and identifying emerging research directions.

    Responsibilities:
    - Monitor arXiv for cutting-edge trends
    - Identify emerging research directions
    - Provide trend context for Ideation Agent
    """

    def __init__(
        self,
        llm: Optional[BaseLLM] = None,
        temperature: float = 0.5,
    ):
        """
        Initialize Trend Agent.

        Args:
            llm: LLM client
            temperature: Moderate temperature for balanced creativity/accuracy
        """
        super().__init__(
            name="TrendAgent",
            llm=llm,
            prompt_file="trend_agent.yaml",
            temperature=temperature,
            task_type=TaskType.REASONING,
        )

    def run(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """
        Analyze research trends for a given domain.

        Args:
            input_data: Dict containing:
                - research_domain: The research domain to analyze
                - keywords: Optional additional keywords to focus on

        Returns:
            Dict containing:
                - trends: Parsed trend analysis result
                - raw_response: Raw LLM response
        """
        research_domain = input_data.get("research_domain", "")
        keywords = input_data.get("keywords", [])

        if not research_domain:
            return {
                "trends": None,
                "raw_response": "",
                "error": "No research domain specified",
            }

        # Build prompt from template
        user_prompt = self.user_template.format(
            research_domain=research_domain,
            discipline_name=self._discipline_vars.get("discipline_name", ""),
        )

        # If additional keywords provided, append them
        if keywords:
            user_prompt += f"\n\n**补充关键词**: {', '.join(keywords)}"

        # Call LLM with tool support for agentic search
        response = self._call_llm_with_tools(
            user_prompt=user_prompt,
            max_rounds=3,
        )

        # Parse the response
        trends = self._parse_trends(response)

        return {
            "trends": trends,
            "raw_response": response,
        }

    def analyze_trends(
        self,
        research_domain: str,
        keywords: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """Convenience method to analyze trends.

        Args:
            research_domain: Research domain string
            keywords: Optional focus keywords

        Returns:
            Parsed trend analysis
        """
        return self.run({
            "research_domain": research_domain,
            "keywords": keywords or [],
        })

    def _parse_trends(self, response: str) -> Optional[dict]:
        """Parse trend analysis from LLM response."""
        if not response:
            return None

        # Try to extract JSON from response
        try:
            # Look for JSON block in response
            json_match = re.search(r'\{[\s\S]*"emerging_trends"[\s\S]*\}', response)
            if json_match:
                return json.loads(json_match.group())
        except (json.JSONDecodeError, AttributeError):
            pass

        # Try code block extraction
        try:
            code_block = re.search(r'```(?:json)?\s*\n([\s\S]*?)\n```', response)
            if code_block:
                return json.loads(code_block.group(1))
        except (json.JSONDecodeError, AttributeError):
            pass

        logger.warning(f"Failed to parse trend analysis from response: {response[:200]}")
        return None

    def get_trend_summary(self, research_domain: str) -> str:
        """Get a brief text summary of current trends for injection into other agents.

        Args:
            research_domain: Research domain to analyze

        Returns:
            A brief text summary suitable for prompt injection
        """
        result = self.analyze_trends(research_domain)
        trends = result.get("trends")

        if not trends:
            return ""

        # Build concise summary
        lines = ["当前研究趋势:"]

        emerging = trends.get("emerging_trends", [])
        for t in emerging[:3]:  # Top 3 trends
            lines.append(f"- {t.get('trend_name', '')}: {t.get('description', '')}")

        hot_keywords = trends.get("hot_keywords", [])
        if hot_keywords:
            lines.append(f"热点关键词: {', '.join(hot_keywords[:5])}")

        return "\n".join(lines)
