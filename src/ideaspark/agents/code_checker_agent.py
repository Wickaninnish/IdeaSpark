"""Code Checker Agent for evaluating implementation feasibility."""

import json
import logging
import re
from typing import Any, Optional

from ideaspark.agents.base_agent import BaseAgent
from ideaspark.llm.base import BaseLLM, TaskType
from ideaspark.models import CodeFeasibility, IdeaProposal

logger = logging.getLogger(__name__)


class CodeCheckerAgent(BaseAgent):
    """Agent for checking code implementation feasibility of research ideas."""
    
    def __init__(
        self,
        llm: Optional[BaseLLM] = None,
        temperature: float = 0.3,
    ):
        """
        Initialize Code Checker Agent.
        
        Args:
            llm: LLM client
            temperature: Lower temperature for accurate assessments
        """
        super().__init__(
            name="CodeCheckerAgent",
            llm=llm,
            prompt_file="code_checker.yaml",
            temperature=temperature,
            task_type=TaskType.CODING,
        )
    
    def run(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """
        Check code feasibility of an idea.
        
        Args:
            input_data: Dict containing:
                - idea: IdeaProposal object
                - technical_approach: Optional detailed approach
                
        Returns:
            Dict containing:
                - feasibility: CodeFeasibility object
                - raw_response: Raw LLM response
        """
        idea = input_data.get("idea")
        technical_approach = input_data.get("technical_approach", "")
        
        if not isinstance(idea, IdeaProposal):
            raise ValueError("Input must contain an IdeaProposal")
        
        # Use hypothesis as technical approach if not provided
        if not technical_approach:
            technical_approach = idea.hypothesis
        
        # Build prompt
        user_prompt = self._format_user_prompt(
            title=idea.title,
            key_components="\n".join(f"- {c}" for c in idea.key_components),
            technical_approach=technical_approach,
            transferred_method=idea.transferred_method,
            source_domain=idea.source_domain,
        )
        
        # Call LLM with tools (can search GitHub for implementations)
        logger.info(f"[{self.name}] Checking feasibility: {idea.title}")
        response = self._call_llm_with_tools(user_prompt)
        
        # Parse response
        feasibility = self._parse_response(response, idea.id)
        
        return {
            "feasibility": feasibility,
            "raw_response": response,
        }
    
    def _parse_response(self, response: str, idea_id: str) -> CodeFeasibility:
        """Parse LLM response into CodeFeasibility."""
        try:
            # Extract JSON from response
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                data = json.loads(json_match.group())
            else:
                raise ValueError("No JSON found in response")

            resource_requirements = data.get("resource_requirements", {})
            data_availability = data.get("data_availability", {})

            return CodeFeasibility(
                idea_id=idea_id,
                is_feasible=bool(data.get("is_feasible", True)),
                available_modules=data.get("available_modules", []),
                implementation_sketch=data.get("implementation_sketch", ""),
                dependencies=data.get("dependencies", []),
                estimated_complexity=data.get("estimated_complexity", "Medium"),
                notes=data.get("notes", ""),
                resource_requirements=resource_requirements,
                data_availability=data_availability,
            )

        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"Failed to parse feasibility response: {e}")

            # Return optimistic default on parse failure
            return CodeFeasibility(
                idea_id=idea_id,
                is_feasible=True,
                available_modules=[],
                implementation_sketch="需要进一步分析实现细节",
                dependencies=["torch>=2.0", "torchvision"],
                estimated_complexity="Medium",
                notes="响应解析失败，使用默认评估",
                resource_requirements={},
                data_availability={},
            )
    
    def check_batch(
        self,
        ideas: list[IdeaProposal],
    ) -> list[CodeFeasibility]:
        """
        Check feasibility of multiple ideas.
        
        Args:
            ideas: List of ideas to check
            
        Returns:
            List of CodeFeasibility objects
        """
        results = []
        
        for idea in ideas:
            result = self.run({"idea": idea})
            results.append(result["feasibility"])
        
        return results
    
    def get_implementation_plan(
        self,
        idea: IdeaProposal,
        feasibility: CodeFeasibility,
    ) -> str:
        """
        Generate a detailed implementation plan.
        
        Args:
            idea: The research idea
            feasibility: The feasibility assessment
            
        Returns:
            Markdown string with implementation plan
        """
        lines = [
            f"# Implementation Plan: {idea.title}",
            "",
            "## Available Modules",
        ]
        
        for module in feasibility.available_modules:
            lines.append(f"- `{module}`")
        
        lines.extend([
            "",
            "## Dependencies",
            "```",
        ])
        
        for dep in feasibility.dependencies:
            lines.append(dep)
        
        lines.extend([
            "```",
            "",
            "## Implementation Sketch",
            feasibility.implementation_sketch,
            "",
            f"## Estimated Complexity: {feasibility.estimated_complexity}",
        ])
        
        if feasibility.notes:
            lines.extend([
                "",
                "## Notes",
                feasibility.notes,
            ])
        
        return "\n".join(lines)
