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
        
        # Call LLM without tools (reviewer should use existing retrieved_papers, not re-search)
        logger.info(f"[{self.name}] Reviewing idea: {idea.title}")
        # M8: parse with one retry-on-failure before falling back to neutral scores.
        schema_hint = (
            '{"novelty_score": 1-5, "feasibility_score": 1-5, "impact_score": 1-5, '
            '"experiment_score": 1-5, "strengths": [], "weaknesses": [], '
            '"suggestions": [], "comments": ""}'
        )
        try:
            data = self._call_llm_json(user_prompt, schema_hint=schema_hint)
            review = self._review_from_dict(data, idea.id)
            response = json.dumps(data, ensure_ascii=False)
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"[{self.name}] Review parse failed after retry: {e}")
            review = self._neutral_review(idea.id)
            response = ""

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
    
    def _review_from_dict(self, data: dict, idea_id: str) -> ReviewResult:
        """Build a ReviewResult from a parsed JSON dict."""
        if not isinstance(data, dict):
            raise ValueError("Review JSON is not an object")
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

    def _neutral_review(self, idea_id: str) -> ReviewResult:
        """Return a neutral review used only after retry also fails."""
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

    def _parse_response(self, response: str, idea_id: str) -> ReviewResult:
        """Parse LLM response into ReviewResult (legacy single-shot parser)."""
        try:
            data = self.extract_json(response)
            return self._review_from_dict(data, idea_id)
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"Failed to parse review response: {e}")
            return self._neutral_review(idea_id)
    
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

    def review_batch_once(
        self,
        ideas: list[IdeaProposal],
    ) -> list[ReviewResult]:
        """
        Review multiple ideas in a single LLM call (batch mode).
        
        Instead of reviewing each idea individually (serial), this method
        sends all ideas to the LLM at once and asks for a ranked evaluation,
        significantly reducing total latency.
        
        Args:
            ideas: List of ideas to review
            
        Returns:
            List of ReviewResult objects (in the same order as input)
        """
        if not ideas:
            return []

        if len(ideas) == 1:
            result = self.run({"idea": ideas[0]})
            return [result["review"]]

        # Build batch prompt with all ideas
        ideas_text = ""
        for i, idea in enumerate(ideas, 1):
            ideas_text += (
                f"\n### 想法 {i}\n"
                f"**标题**: {idea.title}\n"
                f"**痛点**: {idea.painpoint}\n"
                f"**假设**: {idea.hypothesis}\n"
                f"**迁移方法**: {idea.transferred_method} (来自 {idea.source_domain})\n"
                f"**预期收益**: {idea.expected_gain}\n"
                f"**关键组件**: {', '.join(idea.key_components)}\n"
            )

        batch_prompt = (
            "请对以下研究想法进行批量评审和排序。"
            "请严格遵循上文 system 提示中给出的评审人身份、评审维度与评分标准。\n\n"
            f"{ideas_text}\n\n"
            "请对每个想法按以下维度打分（1-5分），并给出排序建议：\n"
            "- novelty_score: 新颖性\n"
            "- feasibility_score: 可行性\n"
            "- impact_score: 影响力\n"
            "- experiment_score: 实验设计合理性\n\n"
            "以JSON数组格式输出评审结果：\n"
            "[\n"
        )
        for i in range(len(ideas)):
            batch_prompt += (
                f'  {{\n'
                f'    "idea_index": {i},\n'
                f'    "novelty_score": 1-5,\n'
                f'    "feasibility_score": 1-5,\n'
                f'    "impact_score": 1-5,\n'
                f'    "experiment_score": 1-5,\n'
                f'    "comments": "综合评语",\n'
                f'    "strengths": ["优点1"],\n'
                f'    "weaknesses": ["不足1"],\n'
                f'    "suggestions": ["建议1"]\n'
                f'  }}{"," if i < len(ideas) - 1 else ""}\n'
            )
        batch_prompt += "]"

        logger.info(f"[{self.name}] Batch reviewing {len(ideas)} ideas in single LLM call")
        # H5b: use the same system prompt (reviewer persona + injected scoring
        # rubric) as the single-review path, instead of a weaker inline prompt.
        response = self._call_llm(batch_prompt)

        # Parse batch response
        reviews = self._parse_batch_review(response, ideas)

        # If parsing failed, fall back to individual review
        if len(reviews) < len(ideas):
            logger.warning(
                f"[{self.name}] Batch review returned {len(reviews)}/{len(ideas)} results, "
                f"falling back to individual review"
            )
            return self.review_batch(ideas)

        return reviews

    def _parse_batch_review(
        self,
        response: str,
        ideas: list[IdeaProposal],
    ) -> list[ReviewResult]:
        """Parse batch review LLM response into ReviewResult objects."""
        try:
            json_match = re.search(r'\[[\s\S]*\]', response)
            if not json_match:
                raise ValueError("No JSON array found in batch review response")

            data_list = json.loads(json_match.group())
            if not isinstance(data_list, list):
                data_list = [data_list]

            reviews = [None] * len(ideas)
            for item in data_list:
                if not isinstance(item, dict):
                    continue
                idx = item.get("idea_index", 0)
                if not isinstance(idx, int) or idx < 0 or idx >= len(ideas):
                    continue
                idea = ideas[idx]
                reviews[idx] = ReviewResult(
                    idea_id=idea.id,
                    novelty_score=self._clamp_score(item.get("novelty_score", 3)),
                    feasibility_score=self._clamp_score(item.get("feasibility_score", 3)),
                    impact_score=self._clamp_score(item.get("impact_score", 3)),
                    experiment_score=self._clamp_score(item.get("experiment_score", 3)),
                    comments=item.get("comments", ""),
                    strengths=item.get("strengths", []),
                    weaknesses=item.get("weaknesses", []),
                    suggestions=item.get("suggestions", []),
                )

            # Fill any missing reviews with neutral defaults
            for i, review in enumerate(reviews):
                if review is None:
                    reviews[i] = ReviewResult(
                        idea_id=ideas[i].id,
                        novelty_score=3,
                        feasibility_score=3,
                        impact_score=3,
                        experiment_score=3,
                        comments="批量评审解析缺失，使用默认评分",
                        strengths=[],
                        weaknesses=["评审结果缺失"],
                        suggestions=["建议单独评审"],
                    )

            return reviews

        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"Failed to parse batch review response: {e}")
            return []
    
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
