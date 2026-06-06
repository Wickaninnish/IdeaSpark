"""
Retrieval Evaluator (CRAG - Corrective Retrieval Augmented Generation)

Uses LLM to evaluate relevance of each retrieved paper against the query.
Returns a score in [-1, 1]:
  - Near 1: Paper is highly relevant, contains critical information
  - Near 0: Paper is partially relevant or uncertain
  - Near -1: Paper is completely irrelevant

Based on the CRAG paper's retrieval evaluation strategy, adapted for
IdeaSpark's LLM infrastructure.
"""

import json
import logging
import re
from typing import List, Dict, Tuple

from ideaspark.config.settings import get_settings
from ideaspark.llm.base import BaseLLM, LLMRouter, Message, TaskType

logger = logging.getLogger(__name__)


EVALUATION_PROMPT = """你是一个学术论文相关性评估器。给定一个研究查询/痛点描述和一篇检索到的论文摘要，
请评估该论文是否与研究查询相关，能否为解决该研究问题提供有价值的参考。

评分标准:
- 1.0: 论文直接针对该研究问题，包含关键方法或解决方案
- 0.5: 论文与研究问题相关，包含可借鉴的技术或思路
- 0.0: 论文与研究主题相关但无直接帮助
- -0.5: 论文与研究问题只有微弱关联
- -1.0: 论文与研究问题完全无关

请直接输出分数（一个数字，范围 -1.0 到 1.0），不需要其他内容。

研究查询: {query}

论文内容:
{document}

分数:"""


class RetrievalEvaluator:
    """Retrieval evaluator using LLM to score paper relevance.
    
    Implements the CRAG evaluation strategy:
    1. Score each retrieved document for relevance
    2. Determine action based on score distribution (CORRECT/INCORRECT/AMBIGUOUS)
    """

    def __init__(self, llm: BaseLLM = None):
        """
        Initialize the retrieval evaluator.
        
        Args:
            llm: LLM client instance. If None, uses LLMRouter with REASONING task type.
        """
        self.llm = llm or LLMRouter.get_llm(TaskType.REASONING)
        self.settings = get_settings()

    def _parse_score(self, text: str) -> float:
        """
        Parse score from LLM response text, supporting multiple formats:
        - Pure number: "0.5"
        - JSON: {"score": 0.5}
        - With prefix: "score: 0.5"
        - Mixed text: "评分为 0.5"
        """
        text = text.strip()

        # Remove markdown code blocks
        if "```" in text:
            text = re.sub(r'```\w*\n?', '', text).strip()

        # Attempt 1: Pure number
        try:
            score = float(text)
            return max(-1.0, min(1.0, score))
        except ValueError:
            pass

        # Attempt 2: JSON format
        try:
            result = json.loads(text)
            if isinstance(result, dict):
                score = float(result.get("score", result.get("Score", 0.0)))
                return max(-1.0, min(1.0, score))
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

        # Attempt 3: Regex extract number (-1.0 to 1.0 range)
        match = re.search(r'(-?\d+\.?\d*)', text)
        if match:
            try:
                score = float(match.group(1))
                return max(-1.0, min(1.0, score))
            except ValueError:
                pass

        # Default to 0
        return 0.0

    def score(self, query: str, document: str) -> Tuple[float, str]:
        """
        Evaluate relevance of a single document to the query.

        Args:
            query: Research query or painpoint description
            document: Retrieved paper content/abstract

        Returns:
            (score, reason): Relevance score and raw LLM output
        """
        prompt = EVALUATION_PROMPT.format(query=query, document=document[:2000])

        try:
            response = self.llm.chat(
                messages=[
                    Message(role="system", content="你是一个学术论文相关性评估器。请只输出一个 -1.0 到 1.0 之间的数字。"),
                    Message(role="user", content=prompt),
                ],
                temperature=0.0,
                max_tokens=50,
            )

            result_text = response.content.strip()
            score = self._parse_score(result_text)
            return score, f"raw: {result_text[:50]}"

        except Exception as e:
            logger.warning(f"[RetrievalEvaluator] Scoring failed: {e}")
            return 0.0, f"评估失败: {str(e)[:50]}"

    def evaluate_papers(self, query: str, papers: List[Dict]) -> List[Dict]:
        """
        Batch evaluate retrieved papers for relevance.

        Args:
            query: Research query or painpoint description
            papers: List of retrieved paper dicts (must contain 'document' key)

        Returns:
            Papers list with added 'relevance_score' and 'relevance_reason' fields
        """
        evaluated_papers = []

        for i, paper in enumerate(papers):
            # Get document content from paper dict
            content = paper.get("document", "")
            if not content:
                # Fallback: try metadata title + other info
                metadata = paper.get("metadata", {})
                content = metadata.get("title", "") + " " + metadata.get("venue", "")

            score, reason = self.score(query, content)

            evaluated_papers.append({
                **paper,
                "relevance_score": score,
                "relevance_reason": reason,
            })
            logger.debug(f"  Paper {i+1}: score={score:.2f} | {reason}")

        return evaluated_papers

    def determine_action(self, scores: List[float]) -> str:
        """
        Determine CRAG action based on score distribution.

        Args:
            scores: List of relevance scores for all retrieved papers

        Returns:
            "CORRECT": At least one paper is highly relevant
            "INCORRECT": All papers are irrelevant
            "AMBIGUOUS": Uncertain - papers are partially relevant
        """
        if not scores:
            return "INCORRECT"

        max_score = max(scores)
        upper = self.settings.crag_upper_threshold
        lower = self.settings.crag_lower_threshold

        if max_score >= upper:
            return "CORRECT"
        elif max_score < lower:
            return "INCORRECT"
        else:
            return "AMBIGUOUS"
