"""Ideation Agent for generating research ideas."""

import json
import logging
import re
import uuid
from datetime import datetime
from typing import Any, Optional

from ideaspark.agents.base_agent import BaseAgent
from ideaspark.llm.base import BaseLLM, TaskType
from ideaspark.models import IdeaProposal, PainPoint, PainPointCategory
from ideaspark.tools.tech_transfer import TechTransferLibrary, TransferPattern

logger = logging.getLogger(__name__)


class IdeationAgent(BaseAgent):
    """Agent for generating innovative research ideas using technology transfer."""
    
    def __init__(
        self,
        llm: Optional[BaseLLM] = None,
        temperature: float = 0.8,
    ):
        """
        Initialize Ideation Agent.
        
        Args:
            llm: LLM client
            temperature: Higher temperature for more creative ideas
        """
        super().__init__(
            name="IdeationAgent",
            llm=llm,
            prompt_file="ideation.yaml",
            temperature=temperature,
            task_type=TaskType.CREATIVE,
        )
        self.tech_library = TechTransferLibrary()
    
    def run(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """
        Generate a research idea.
        
        Args:
            input_data: Dict containing:
                - painpoint: PainPoint object or description string
                - domain_papers: List of retrieved paper summaries
                - transfer_pattern: Optional specific pattern to use
                
        Returns:
            Dict containing:
                - idea: IdeaProposal object
                - raw_response: Raw LLM response
        """
        # Extract inputs
        painpoint = input_data.get("painpoint")
        domain_papers = input_data.get("domain_papers", [])
        transfer_pattern = input_data.get("transfer_pattern")
        
        # Handle painpoint as string or PainPoint
        if isinstance(painpoint, PainPoint):
            painpoint_desc = painpoint.description
            painpoint_category = painpoint.category
            painpoint_keywords = painpoint.keywords
        else:
            painpoint_desc = str(painpoint)
            painpoint_category = PainPointCategory.MODEL
            painpoint_keywords = []
        
        # Select transfer pattern if not provided
        if transfer_pattern is None:
            # M4: rank patterns by semantic relevance to the pain point rather
            # than taking the first keyword match or a random pattern.
            ranked = self.tech_library.rank_for_painpoint(
                painpoint_text=painpoint_desc,
                keywords=painpoint_keywords,
                top_k=5,
            )
            if ranked:
                transfer_pattern = ranked[0]
            else:
                transfer_pattern = self.tech_library.get_random_pattern()
        
        # Format domain papers
        papers_text = self._format_papers(domain_papers)
        
        # Format transfer methods
        transfer_text = self.tech_library.format_for_prompt([transfer_pattern])
        
        # Build prompt
        user_prompt = self._format_user_prompt(
            painpoint=painpoint_desc,
            domain_papers=papers_text,
            source_domain=transfer_pattern.source_domain,
            transferable_methods=transfer_text,
        )
        
        # Call LLM with tools (agentic search)
        logger.info(f"[{self.name}] Generating idea for painpoint: {painpoint_desc[:50]}...")
        response = self._call_llm_with_tools(user_prompt)
        
        # Parse response
        idea = self._parse_response(
            response,
            painpoint_desc,
            painpoint_category,
            transfer_pattern,
        )
        
        return {
            "idea": idea,
            "raw_response": response,
            "transfer_pattern": transfer_pattern,
        }
    
    def _format_papers(self, papers: list[dict]) -> str:
        """Format retrieved papers for prompt with enriched metadata (Task 3)."""
        if not papers:
            return "暂无相关论文检索结果"
        
        lines = []
        for i, paper in enumerate(papers[:20], 1):  # Show up to 20 papers (was 8), with dedup upstream this is safe
            if isinstance(paper, dict):
                metadata = paper.get("metadata", {})
                title = metadata.get("title", paper.get("title", "Unknown"))
                doc = paper.get("document", "")
                year = metadata.get("year", "")
                venue = metadata.get("venue", "")
                citations = metadata.get("citation_count", "")
                
                # Header with metadata
                header_parts = [f"{i}. **{title}**"]
                meta_parts = []
                if venue:
                    meta_parts.append(venue)
                if year:
                    meta_parts.append(str(year))
                if citations:
                    meta_parts.append(f"cited: {citations}")
                if meta_parts:
                    header_parts.append(f"   [{', '.join(meta_parts)}]")
                lines.append("\n".join(header_parts))
                
                # Extended content (500 chars instead of 200)
                if doc:
                    lines.append(f"   {doc[:500]}")
            else:
                lines.append(f"{i}. {str(paper)[:300]}")
        
        return "\n".join(lines)
    
    def _parse_response(
        self,
        response: str,
        painpoint: str,
        category: PainPointCategory,
        pattern: TransferPattern,
    ) -> IdeaProposal:
        """Parse LLM response into IdeaProposal."""
        try:
            # Extract JSON from response
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                data = json.loads(json_match.group())
            else:
                raise ValueError("No JSON found in response")
            
            return IdeaProposal(
                id=f"idea_{uuid.uuid4().hex[:8]}",
                title=data.get("title", "Untitled Idea"),
                painpoint=painpoint,
                painpoint_category=category,
                transferred_method=pattern.method_name,
                source_domain=pattern.source_domain,
                hypothesis=data.get("hypothesis", ""),
                expected_gain=data.get("expected_gain", ""),
                key_components=data.get("key_components", []),
                technical_approach=data.get("technical_approach", ""),
                timestamp=datetime.now(),
            )

        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"Failed to parse LLM response: {e}")
            
            # Create fallback idea
            return IdeaProposal(
                id=f"idea_{uuid.uuid4().hex[:8]}",
                title=f"{pattern.method_name} Enhancement",
                painpoint=painpoint,
                painpoint_category=category,
                transferred_method=pattern.method_name,
                source_domain=pattern.source_domain,
                hypothesis=pattern.key_insight,
                expected_gain="待进一步分析",
                key_components=[],
                timestamp=datetime.now(),
            )
    
    def generate_multiple_ideas(
        self,
        painpoint: PainPoint,
        domain_papers: list[dict],
        count: int = 3,
    ) -> list[IdeaProposal]:
        """
        Generate multiple ideas for a single painpoint.
        
        Args:
            painpoint: The pain point to address
            domain_papers: Retrieved papers
            count: Number of ideas to generate
            
        Returns:
            List of IdeaProposal objects
        """
        ideas = []
        used_patterns = []
        
        for _ in range(count):
            # Get a pattern not yet used
            pattern = self.tech_library.get_random_pattern(exclude=used_patterns)
            used_patterns.append(pattern.method_name)
            
            result = self.run({
                "painpoint": painpoint,
                "domain_papers": domain_papers,
                "transfer_pattern": pattern,
            })
            
            ideas.append(result["idea"])
        
        return ideas

    def generate_ideas_batch(
        self,
        painpoint: PainPoint,
        domain_papers: list[dict],
        count: int = 2,
    ) -> list[IdeaProposal]:
        """
        Generate multiple ideas in a single LLM call (batch mode).
        
        Instead of calling the LLM once per idea (serial), this method
        asks the model to generate multiple ideas in one response,
        significantly reducing total latency.
        
        Args:
            painpoint: The pain point to address
            domain_papers: Retrieved papers
            count: Number of ideas to generate in one batch
            
        Returns:
            List of IdeaProposal objects
        """
        # Select multiple distinct transfer patterns
        used_patterns = []
        patterns = []
        for _ in range(count):
            pattern = self.tech_library.get_random_pattern(exclude=used_patterns)
            used_patterns.append(pattern.method_name)
            patterns.append(pattern)

        # Format domain papers
        papers_text = self._format_papers(domain_papers)

        # Format all transfer methods
        transfer_parts = []
        for i, pattern in enumerate(patterns, 1):
            transfer_text = self.tech_library.format_for_prompt([pattern])
            transfer_parts.append(f"### 迁移方法 {i}: {pattern.method_name} (来自 {pattern.source_domain})\n{transfer_text}")
        all_transfers = "\n\n".join(transfer_parts)

        # Build batch prompt
        user_prompt = (
            f"## 任务：一次性生成 {count} 个不同的研究想法\n\n"
            f"### 研究痛点\n{painpoint.description if isinstance(painpoint, PainPoint) else str(painpoint)}\n\n"
            f"### 参考文献\n{papers_text}\n\n"
            f"### 可用迁移方法\n{all_transfers}\n\n"
            f"请为每个迁移方法各生成一个研究想法，以JSON数组格式输出 {count} 个想法：\n"
            "[\n"
        )
        for i in range(count):
            user_prompt += (
                f'  {{\n'
                f'    "title": "想法{i+1}标题",\n'
                f'    "hypothesis": "研究假设",\n'
                f'    "expected_gain": "预期收益",\n'
                f'    "key_components": ["组件1", "组件2"],\n'
                f'    "technical_approach": "技术方案详细描述（200-300字）",\n'
                f'    "transfer_method_index": {i}\n'
                f'  }}{"," if i < count - 1 else ""}\n'
            )
        user_prompt += "]"

        logger.info(f"[{self.name}] Batch generating {count} ideas in single LLM call")
        response = self._call_llm_with_tools(user_prompt)

        # Parse batch response
        ideas = self._parse_batch_response(response, painpoint, patterns)

        # If parsing failed or returned fewer ideas, fall back to individual generation
        if len(ideas) < count:
            logger.warning(
                f"[{self.name}] Batch generation returned {len(ideas)}/{count} ideas, "
                f"fall back to individual generation for remaining"
            )
            while len(ideas) < count:
                idx = len(ideas)
                if idx < len(patterns):
                    result = self.run({
                        "painpoint": painpoint,
                        "domain_papers": domain_papers,
                        "transfer_pattern": patterns[idx],
                    })
                    ideas.append(result["idea"])
                else:
                    break

        return ideas

    def _parse_batch_response(
        self,
        response: str,
        painpoint: PainPoint | str,
        patterns: list[TransferPattern],
    ) -> list[IdeaProposal]:
        """Parse batch LLM response into multiple IdeaProposal objects."""
        painpoint_desc = painpoint.description if isinstance(painpoint, PainPoint) else str(painpoint)
        painpoint_category = painpoint.category if isinstance(painpoint, PainPoint) else PainPointCategory.MODEL

        try:
            json_match = re.search(r'\[[\s\S]*\]', response)
            if json_match:
                data_list = json.loads(json_match.group())
            else:
                # Try single object fallback
                json_match = re.search(r'\{[\s\S]*\}', response)
                if json_match:
                    data_list = [json.loads(json_match.group())]
                else:
                    raise ValueError("No JSON found in batch response")

            if not isinstance(data_list, list):
                data_list = [data_list]

            ideas = []
            for i, data in enumerate(data_list):
                if not isinstance(data, dict):
                    continue
                pattern = patterns[i] if i < len(patterns) else patterns[0]
                ideas.append(IdeaProposal(
                    id=f"idea_{uuid.uuid4().hex[:8]}",
                    title=data.get("title", f"Batch Idea {i+1}"),
                    painpoint=painpoint_desc,
                    painpoint_category=painpoint_category,
                    transferred_method=pattern.method_name,
                    source_domain=pattern.source_domain,
                    hypothesis=data.get("hypothesis", ""),
                    expected_gain=data.get("expected_gain", ""),
                    key_components=data.get("key_components", []),
                    technical_approach=data.get("technical_approach", ""),
                    timestamp=datetime.now(),
                ))

            return ideas

        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"Failed to parse batch response: {e}")
            return []

    def refine(
        self,
        idea: IdeaProposal,
        review_feedback: dict[str, Any],
        domain_papers: list[dict] | None = None,
    ) -> dict[str, Any]:
        """
        Refine an existing idea based on review feedback.
        
        Takes the original idea and the reviewer's weaknesses/suggestions
        to produce an improved version that addresses the criticism.
        
        Args:
            idea: The original IdeaProposal to refine
            review_feedback: Dict with keys 'weaknesses', 'suggestions', 'comments'
            domain_papers: Optional papers for additional context
            
        Returns:
            Dict containing:
                - idea: Refined IdeaProposal object
                - raw_response: Raw LLM response
        """
        # Format weaknesses and suggestions
        weaknesses = review_feedback.get("weaknesses", [])
        suggestions = review_feedback.get("suggestions", [])
        comments = review_feedback.get("comments", "")
        scores = review_feedback.get("scores", {})
        
        feedback_text = "### \u8bc4\u5ba1\u53cd\u9988\n"
        if scores:
            feedback_text += f"\u7efc\u5408\u8bc4\u5206: {scores.get('overall', 'N/A')}/5\n"
            feedback_text += f"\u65b0\u9896\u6027: {scores.get('novelty', 'N/A')}/5, "
            feedback_text += f"\u53ef\u884c\u6027: {scores.get('feasibility', 'N/A')}/5, "
            feedback_text += f"\u5f71\u54cd\u529b: {scores.get('impact', 'N/A')}/5\n\n"
        if weaknesses:
            feedback_text += "#### \u4e0d\u8db3\u4e4b\u5904\uff08\u5fc5\u987b\u6539\u8fdb\uff09\n"
            feedback_text += "\n".join(f"- {w}" for w in weaknesses) + "\n\n"
        if suggestions:
            feedback_text += "#### \u6539\u8fdb\u5efa\u8bae\n"
            feedback_text += "\n".join(f"- {s}" for s in suggestions) + "\n\n"
        if comments:
            feedback_text += f"#### \u8bc4\u5ba1\u610f\u89c1\n{comments}\n"
        
        # Format papers context if available
        papers_text = self._format_papers(domain_papers) if domain_papers else ""
        
        refine_prompt = (
            f"## \u4efb\u52a1\uff1a\u57fa\u4e8e\u8bc4\u5ba1\u53cd\u9988\u7cbe\u70bc\u7814\u7a76\u60f3\u6cd5\n\n"
            f"### \u539f\u59cb\u60f3\u6cd5\n"
            f"**\u6807\u9898**: {idea.title}\n"
            f"**\u75db\u70b9**: {idea.painpoint}\n"
            f"**\u8fc1\u79fb\u65b9\u6cd5**: {idea.transferred_method}\uff08\u6765\u81ea {idea.source_domain}\uff09\n"
            f"**\u5047\u8bbe**: {idea.hypothesis}\n"
            f"**\u9884\u671f\u6536\u76ca**: {idea.expected_gain}\n"
            f"**\u5173\u952e\u7ec4\u4ef6**: {', '.join(idea.key_components)}\n\n"
            f"{feedback_text}\n"
        )
        if papers_text:
            refine_prompt += f"### \u53c2\u8003\u6587\u732e\n{papers_text}\n\n"
        
        refine_prompt += (
            "### \u8981\u6c42\n"
            "1. \u5fc5\u987b\u9488\u5bf9\u6bcf\u4e00\u6761**\u4e0d\u8db3\u4e4b\u5904**\u505a\u51fa\u5b9e\u8d28\u6027\u6539\u8fdb\n"
            "2. \u4fdd\u7559\u539f\u59cb\u60f3\u6cd5\u7684\u6838\u5fc3\u521b\u65b0\u70b9\uff0c\u5728\u6b64\u57fa\u7840\u4e0a\u589e\u5f3a\n"
            "3. \u5982\u679c\u53ef\u884c\u6027\u88ab\u8d28\u7591\uff0c\u9700\u8981\u63d0\u4f9b\u5177\u4f53\u7684\u6280\u672f\u8def\u5f84\u8bf4\u660e\n"
            "4. \u5982\u679c\u65b0\u9896\u6027\u88ab\u8d28\u7591\uff0c\u9700\u8981\u5f3a\u5316\u5dee\u5f02\u5316\u8981\u7d20\n\n"
            "\u8bf7\u4ee5JSON\u683c\u5f0f\u8f93\u51fa\u6539\u8fdb\u540e\u7684\u60f3\u6cd5\uff1a\n"
            '{\n'
            '  "title": "\u6539\u8fdb\u540e\u7684\u6807\u9898",\n'
            '  "hypothesis": "\u6539\u8fdb\u540e\u7684\u7814\u7a76\u5047\u8bbe",\n'
            '  "expected_gain": "\u6539\u8fdb\u540e\u7684\u9884\u671f\u6536\u76ca",\n'
            '  "key_components": ["\u7ec4\u4ef61", "\u7ec4\u4ef62", ...],\n'
            '  "technical_approach": "\u6539\u8fdb\u540e\u7684\u6280\u672f\u65b9\u6848\u8be6\u7ec6\u63cf\u8ff0\uff08200-300\u5b57\uff09",\n'
            '  "refinement_summary": "\u672c\u6b21\u6539\u8fdb\u7684\u8981\u70b9\u6982\u8ff0"\n'
            '}'
        )
        
        logger.info(f"[{self.name}] Refining idea: {idea.title}")
        # Use _call_llm (no tools) by default for targeted refine
        # Refine should work with existing context, not trigger new searches
        response = self._call_llm(refine_prompt)
        
        # Parse response into refined idea
        refined_idea = self._parse_refine_response(response, idea)
        
        return {
            "idea": refined_idea,
            "raw_response": response,
        }
    
    def _parse_refine_response(
        self,
        response: str,
        original_idea: IdeaProposal,
    ) -> IdeaProposal:
        """Parse refine LLM response, falling back to original idea fields."""
        try:
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                data = json.loads(json_match.group())
            else:
                raise ValueError("No JSON found in refine response")
            
            return IdeaProposal(
                id=f"idea_{uuid.uuid4().hex[:8]}",
                title=data.get("title", original_idea.title),
                painpoint=original_idea.painpoint,
                painpoint_category=original_idea.painpoint_category,
                transferred_method=original_idea.transferred_method,
                source_domain=original_idea.source_domain,
                hypothesis=data.get("hypothesis", original_idea.hypothesis),
                expected_gain=data.get("expected_gain", original_idea.expected_gain),
                key_components=data.get("key_components", original_idea.key_components),
                technical_approach=data.get("technical_approach", original_idea.technical_approach),
                timestamp=datetime.now(),
            )
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"Failed to parse refine response: {e}, keeping original idea")
            return original_idea

    def validate_domain_constraints(
        self, idea: IdeaProposal, domain_constraints: str = ""
    ) -> dict[str, Any]:
        """
        Validate an idea against domain-specific constraints.
        
        Args:
            idea: The idea to validate
            domain_constraints: Domain constraint description from DisciplineConfig
            
        Returns:
            Dict with 'valid' (bool) and 'warnings' (list of str)
        """
        warnings = []
        
        # Check if the transfer method has potential domain adaptation issues
        method_lower = idea.transferred_method.lower()
        
        # Warn about methods from very different domains
        if "nlp" in method_lower or "text" in method_lower:
            if idea.source_domain and "language" in idea.source_domain.lower():
                warnings.append(
                    f"Method '{idea.transferred_method}' originates from NLP. "
                    f"Ensure domain-specific inductive biases are preserved during transfer."
                )
        
        # Check hypothesis mentions domain considerations
        if domain_constraints and idea.hypothesis:
            hypothesis_lower = idea.hypothesis.lower()
            # Extract key terms from domain constraints
            constraint_keywords = [
                w.strip().lower() for w in domain_constraints.replace("；", ";").split(";")
                if len(w.strip()) > 2
            ]
            # Warn if hypothesis doesn't reference any domain constraint
            if constraint_keywords and not any(
                kw in hypothesis_lower for kw in constraint_keywords[:5]
            ):
                warnings.append(
                    "Hypothesis does not explicitly address domain-specific characteristics. "
                    "Consider incorporating domain constraints into the research hypothesis."
                )
        
        return {
            "valid": len(warnings) == 0,
            "warnings": warnings,
        }
