"""Reviewer Agent for evaluating research ideas."""

import json
import logging
import re
from typing import Any, Optional

from ideaspark.agents.base_agent import BaseAgent
from ideaspark.llm.base import BaseLLM, TaskType
from ideaspark.models import IdeaProposal, ReviewResult

logger = logging.getLogger(__name__)


class ReviewerAgent(BaseAgent):
    """Agent for reviewing and scoring research ideas like a TGRS reviewer."""
    
    def __init__(
        self,
        llm: Optional[BaseLLM] = None,
        temperature: float = 0.3,  # Lower temperature for consistent scoring
    ):
        """
        Initialize Reviewer Agent.
        
        Args:
            llm: LLM client
            temperature: Lower temperature for more consistent reviews
        """
        super().__init__(
            name="ReviewerAgent",
            llm=llm,
            prompt_file="reviewer.yaml",
            temperature=temperature,
            task_type=TaskType.REASONING,
        )
    
    def run(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """
        Review a research idea.
        
        Args:
            input_data: Dict containing:
                - idea: IdeaProposal object
                - related_work: Optional list of similar papers
                
        Returns:
            Dict containing:
                - review: ReviewResult object
                - raw_response: Raw LLM response
        """
        idea = input_data.get("idea")
        related_work = input_data.get("related_work", [])
        
        if not isinstance(idea, IdeaProposal):
            raise ValueError("Input must contain an IdeaProposal")
        
        # Format related work
        related_text = self._format_related_work(related_work)
        
        # Build prompt
        user_prompt = self._format_user_prompt(
            title=idea.title,
            painpoint=idea.painpoint,
            hypothesis=idea.hypothesis,
            source_domain=idea.source_domain,
            transferred_method=idea.transferred_method,
            expected_gain=idea.expected_gain,
            key_components=", ".join(idea.key_components),
            related_work=related_text,
        )
        
        # Call LLM with tools (can verify novelty by searching)
        logger.info(f"[{self.name}] Reviewing idea: {idea.title}")
        response = self._call_llm_with_tools(user_prompt)
        
        # Parse response
        review = self._parse_response(response, idea.id)
        
        return {
            "review": review,
            "raw_response": response,
        }
    
    def _format_related_work(self, related_work: list[dict]) -> str:
        """Format related work for prompt."""
        if not related_work:
            return "暂无检索到的相关已发表工作"
        
        lines = []
        for i, work in enumerate(related_work[:5], 1):
            if isinstance(work, dict):
                title = work.get("title", work.get("metadata", {}).get("title", "Unknown"))
                similarity = work.get("similarity", 0)
                lines.append(f"{i}. {title} (相似度: {similarity:.2f})")
            else:
                lines.append(f"{i}. {str(work)[:100]}")
        
        return "\n".join(lines)
    
    def _parse_response(self, response: str, idea_id: str) -> ReviewResult:
        """Parse LLM response into ReviewResult."""
        try:
            # Extract JSON from response
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                data = json.loads(json_match.group())
            else:
                raise ValueError("No JSON found in response")
            
            return ReviewResult(
                idea_id=idea_id,
                novelty_score=self._clamp_score(data.get("novelty_score", 3)),
                feasibility_score=self._clamp_score(data.get("feasibility_score", 3)),
                impact_score=self._clamp_score(data.get("impact_score", 3)),
                experiment_score=self._clamp_score(data.get("experiment_score", 3)),
                comments=data.get("comments", ""),
                strengths=data.get("strengths", []),
                weaknesses=data.get("weaknesses", []),
                suggestions=data.get("suggestions", []),
            )
            
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"Failed to parse review response: {e}")
            
            # Return neutral review on parse failure
            return ReviewResult(
                idea_id=idea_id,
                novelty_score=3,
                feasibility_score=3,
                impact_score=3,
                experiment_score=3,
                comments="评审解析失败，使用默认中性评分",
                strengths=[],
                weaknesses=["评审响应格式异常"],
                suggestions=["请重新生成评审意见"],
            )
    
    def _clamp_score(self, score: Any) -> int:
        """Clamp score to valid range 1-5."""
        try:
            score = int(score)
            return max(1, min(5, score))
        except (TypeError, ValueError):
            return 3
    
    def review_batch(
        self,
        ideas: list[IdeaProposal],
        related_works: Optional[dict[str, list[dict]]] = None,
    ) -> list[ReviewResult]:
        """
        Review multiple ideas.
        
        Args:
            ideas: List of ideas to review
            related_works: Dict mapping idea_id to related work list
            
        Returns:
            List of ReviewResult objects
        """
        related_works = related_works or {}
        reviews = []
        
        for idea in ideas:
            result = self.run({
                "idea": idea,
                "related_work": related_works.get(idea.id, []),
            })
            reviews.append(result["review"])
        
        return reviews
    
    def get_best_idea(
        self,
        ideas: list[IdeaProposal],
        reviews: list[ReviewResult],
    ) -> tuple[IdeaProposal, ReviewResult]:
        """
        Get the best idea based on reviews.
        
        Args:
            ideas: List of ideas
            reviews: Corresponding reviews
            
        Returns:
            Tuple of (best idea, its review)
        """
        if len(ideas) != len(reviews):
            raise ValueError("Ideas and reviews must have same length")
        
        # Sort by overall score
        pairs = list(zip(ideas, reviews))
        pairs.sort(key=lambda x: x[1].overall_score, reverse=True)
        
        return pairs[0]
