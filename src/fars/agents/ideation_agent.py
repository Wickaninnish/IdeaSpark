"""Ideation Agent for generating research ideas."""

import json
import logging
import re
import uuid
from datetime import datetime
from typing import Any, Optional

from fars.agents.base_agent import BaseAgent
from fars.llm.base import BaseLLM
from fars.models import IdeaProposal, PainPoint, PainPointCategory
from fars.tools.tech_transfer import TechTransferLibrary, TransferPattern

logger = logging.getLogger(__name__)


class IdeationAgent(BaseAgent):
    """Agent for generating innovative research ideas using technology transfer."""
    
    # Remote sensing domain constraints for validation
    RS_CONSTRAINTS = {
        "valid_backbones": [
            "ResNet", "VGG", "Swin Transformer", "ConvNeXt",
            "EfficientNet", "HRNet", "ViT", "PVT",
        ],
        "valid_tasks": [
            "semantic segmentation", "instance segmentation",
            "building extraction", "change detection",
        ],
        "resolution_range": (0.1, 5.0),  # meters
        "max_image_size": 2048,  # typical max patch size
    }
    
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
            if painpoint_keywords:
                patterns = self.tech_library.get_for_painpoint(painpoint_keywords)
                if patterns:
                    transfer_pattern = patterns[0]
            
            if transfer_pattern is None:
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
        
        # Call LLM
        logger.info(f"[{self.name}] Generating idea for painpoint: {painpoint_desc[:50]}...")
        response = self._call_llm(user_prompt)
        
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
        """Format retrieved papers for prompt."""
        if not papers:
            return "暂无相关论文检索结果�?
        
        lines = []
        for i, paper in enumerate(papers[:5], 1):
            if isinstance(paper, dict):
                title = paper.get("metadata", {}).get("title", paper.get("title", "Unknown"))
                doc = paper.get("document", "")
                lines.append(f"{i}. **{title}**")
                if doc:
                    lines.append(f"   {doc[:200]}...")
            else:
                lines.append(f"{i}. {str(paper)[:200]}")
        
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
                timestamp=datetime.now(),
            )
            
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"Failed to parse LLM response: {e}")
            
            # Create fallback idea
            return IdeaProposal(
                id=f"idea_{uuid.uuid4().hex[:8]}",
                title=f"{pattern.method_name} for Building Extraction",
                painpoint=painpoint,
                painpoint_category=category,
                transferred_method=pattern.method_name,
                source_domain=pattern.source_domain,
                hypothesis=pattern.key_insight,
                expected_gain="待进一步分�?,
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

    def validate_rs_constraints(self, idea: IdeaProposal) -> dict[str, Any]:
        """
        Validate an idea against remote sensing domain constraints.
        
        Args:
            idea: The idea to validate
            
        Returns:
            Dict with 'valid' (bool) and 'warnings' (list of str)
        """
        warnings = []
        
        # Check if the method makes sense for RS domain
        method_lower = idea.transferred_method.lower()
        
        # Warn about methods that may not work well with RS data
        if "nlp" in method_lower or "text" in method_lower:
            warnings.append(
                f"Method '{idea.transferred_method}' originates from NLP. "
                f"Ensure spatial inductive biases are preserved during transfer."
            )
        
        if "3d" in method_lower and "2d" not in method_lower:
            warnings.append(
                "3D methods may need adaptation for 2D overhead imagery. "
                "Consider view-angle and resolution characteristics."
            )
        
        # Check hypothesis mentions RS-specific considerations
        hypothesis_lower = idea.hypothesis.lower()
        rs_keywords = ["resolution", "remote sensing", "aerial", "satellite", "spatial"]
        if not any(kw in hypothesis_lower for kw in rs_keywords):
            warnings.append(
                "Hypothesis does not explicitly address remote sensing characteristics. "
                "Consider mentioning spatial resolution, spectral properties, or viewing angle."
            )
        
        return {
            "valid": len(warnings) == 0,
            "warnings": warnings,
        }
