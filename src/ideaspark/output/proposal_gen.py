"""Research proposal generator for IdeaSpark."""

import logging
from datetime import datetime
from typing import Optional

from ideaspark.models import CodeFeasibility, IdeaProposal, Paper, ReviewResult

logger = logging.getLogger(__name__)


class ProposalGenerator:
    """Generator for research proposal documents in Markdown format."""

    def __init__(self):
        """Initialize proposal generator."""
        pass

    def generate(
        self,
        idea: IdeaProposal,
        review: Optional[ReviewResult] = None,
        feasibility: Optional[CodeFeasibility] = None,
        retrieved_papers: Optional[list[Paper]] = None,
    ) -> str:
        """
        Generate a research proposal document.

        Args:
            idea: The research idea proposal
            review: Optional review result
            feasibility: Optional code feasibility assessment
            retrieved_papers: Optional list of retrieved papers

        Returns:
            Markdown formatted research proposal string
        """
        sections = [
            self._generate_header(idea),
            self._generate_abstract(idea),
            self._generate_background(idea),
            self._generate_methodology(idea),
            self._generate_expected_gain(idea),
            self._generate_key_components(idea),
            self._generate_feasibility(feasibility),
            self._generate_review_summary(review),
            self._generate_references(retrieved_papers),
        ]

        # Filter out empty sections
        content = "\n\n".join(s for s in sections if s.strip())
        return content

    def _generate_header(self, idea: IdeaProposal) -> str:
        """Generate proposal header."""
        return (
            f"# Research Proposal: {idea.title}\n\n"
            f"**Proposal ID:** {idea.id}  \n"
            f"**Date:** {datetime.now().strftime('%Y-%m-%d')}  \n"
            f"**Category:** {idea.painpoint_category.value}  \n"
            f"**Transferred Method:** {idea.transferred_method}  \n"
            f"**Source Domain:** {idea.source_domain}"
        )

    def _generate_abstract(self, idea: IdeaProposal) -> str:
        """Generate abstract section."""
        return (
            f"## Abstract\n\n"
            f"This proposal presents a novel approach that transfers "
            f"**{idea.transferred_method}** from the domain of "
            f"**{idea.source_domain}** to address the research pain point: "
            f"{idea.painpoint}. "
            f"The core hypothesis is that {idea.hypothesis.lower()} "
            f"This approach is expected to achieve: {idea.expected_gain.lower()}."
        )

    def _generate_background(self, idea: IdeaProposal) -> str:
        """Generate research background section."""
        return (
            f"## Research Background\n\n"
            f"### Pain Point\n\n"
            f"{idea.painpoint}\n\n"
            f"### Category\n\n"
            f"This pain point belongs to the **{idea.painpoint_category.value}** category, "
            f"indicating the primary challenge lies in {self._category_description(idea.painpoint_category.value)}."
        )

    def _category_description(self, category: str) -> str:
        """Return descriptive text for pain point category."""
        descriptions = {
            "data": "data availability, quality, or annotation challenges",
            "model": "model architecture, representation, or learning capacity limitations",
            "task": "task definition, evaluation, or application scenario constraints",
        }
        return descriptions.get(category, "domain-specific research challenges")

    def _generate_methodology(self, idea: IdeaProposal) -> str:
        """Generate methodology section."""
        return (
            f"## Methodology\n\n"
            f"### Core Hypothesis\n\n"
            f"{idea.hypothesis}\n\n"
            f"### Cross-Domain Transfer Strategy\n\n"
            f"We propose to transfer **{idea.transferred_method}** from "
            f"**{idea.source_domain}** to the target domain. "
            f"The key insight is that the structural or functional properties "
            f"of this method can be adapted to address the identified pain point "
            f"in a novel and effective manner."
        )

    def _generate_expected_gain(self, idea: IdeaProposal) -> str:
        """Generate expected gain section."""
        return f"## Expected Gains\n\n{idea.expected_gain}"

    def _generate_key_components(self, idea: IdeaProposal) -> str:
        """Generate key components section."""
        if not idea.key_components:
            return ""

        items = "\n".join(f"- {c}" for c in idea.key_components)
        return f"## Key Components\n\n{items}"

    def _generate_feasibility(self, feasibility: Optional[CodeFeasibility]) -> str:
        """Generate feasibility analysis section."""
        if feasibility is None:
            return ""

        section = "## Feasibility Analysis\n\n"
        section += f"**Feasible:** {'Yes' if feasibility.is_feasible else 'No'}  \n"
        section += f"**Estimated Complexity:** {feasibility.estimated_complexity}  \n"

        if feasibility.available_modules:
            section += "\n### Available Modules\n\n"
            section += "\n".join(f"- {m}" for m in feasibility.available_modules)
            section += "\n"

        if feasibility.dependencies:
            section += "\n### Dependencies\n\n"
            section += "\n".join(f"- {d}" for d in feasibility.dependencies)
            section += "\n"

        if feasibility.implementation_sketch:
            section += f"\n### Implementation Sketch\n\n{feasibility.implementation_sketch}\n"

        if feasibility.notes:
            section += f"\n### Notes\n\n{feasibility.notes}\n"

        return section

    def _generate_review_summary(self, review: Optional[ReviewResult]) -> str:
        """Generate review summary section."""
        if review is None:
            return ""

        section = "## Review Summary\n\n"
        section += f"**Overall Score:** {review.overall_score:.2f} / 5.0  \n"
        section += f"**Decision:** {review.decision.value}  \n\n"
        section += "### Score Breakdown\n\n"
        section += f"| Criterion | Score |\n|---|---|\n"
        section += f"| Novelty | {review.novelty_score} / 5 |\n"
        section += f"| Feasibility | {review.feasibility_score} / 5 |\n"
        section += f"| Impact | {review.impact_score} / 5 |\n"
        section += f"| Experiment | {review.experiment_score} / 5 |\n"

        if review.strengths:
            section += "\n### Strengths\n\n"
            section += "\n".join(f"- {s}" for s in review.strengths)
            section += "\n"

        if review.weaknesses:
            section += "\n### Weaknesses\n\n"
            section += "\n".join(f"- {w}" for w in review.weaknesses)
            section += "\n"

        if review.suggestions:
            section += "\n### Suggestions\n\n"
            section += "\n".join(f"- {s}" for s in review.suggestions)
            section += "\n"

        if review.comments:
            section += f"\n### Comments\n\n{review.comments}\n"

        return section

    def _generate_references(self, papers: Optional[list[Paper]]) -> str:
        """Generate references section."""
        if not papers:
            return ""

        section = "## References\n\n"
        for paper in papers:
            authors_str = ", ".join(paper.authors[:3])
            if len(paper.authors) > 3:
                authors_str += " et al."
            section += f"- {authors_str} ({paper.year}). *{paper.title}*. {paper.venue}.\n"

        return section
