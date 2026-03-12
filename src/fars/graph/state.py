"""LangGraph state definition for FARS workflow."""

import operator
from typing import Annotated, Optional, TypedDict

from fars.models import CodeFeasibility, IdeaProposal, PainPoint, ReviewResult


class ResearchState(TypedDict, total=False):
    """State shared across all nodes in the research workflow."""
    
    # Configuration
    research_domain: str
    max_iterations: int
    score_threshold: float
    
    # Iteration tracking
    iteration: int
    
    # Pain point selection
    painpoint: Optional[PainPoint]
    painpoints_tried: Annotated[list[str], operator.add]  # IDs of tried painpoints
    
    # Knowledge retrieval
    retrieved_papers: list[dict]
    
    # Ideation
    idea_proposals: Annotated[list[IdeaProposal], operator.add]  # All generated ideas
    current_idea: Optional[IdeaProposal]
    
    # Review
    review_result: Optional[ReviewResult]
    
    # Code feasibility
    code_feasibility: Optional[CodeFeasibility]
    
    # Novelty check
    novelty_result: Optional[dict]
    
    # Decision making
    should_continue: bool
    final_idea: Optional[IdeaProposal]
    final_review: Optional[ReviewResult]
    final_feasibility: Optional[CodeFeasibility]
    
    # Output generation
    proposal_markdown: str
    code_scaffold: str
    experiment_config: dict
    
    # === Knowledge retrieval enhancement ===
    pdf_sources: list[str]                     # User-provided PDF paths
    parsed_pdf_content: list[dict]             # PyMuPDF parsed results
    enhanced_papers: list[dict]                # Tavily + PDF merged results
    
    # === Experiment planning phase ===
    experiment_plan: Optional[dict]            # Experiment protocol
    experiment_plan_markdown: str              # Detailed Markdown experiment plan
    experiment_type: str                       # "code_required" | "theoretical"
    experiment_scaffold: Optional[dict]        # Code scaffold for experiment
    experiment_result_template: str            # Path to auto-generated result template
    remote_sensing_constraints: dict           # Remote sensing domain constraints
    
    # === Human-in-the-loop phase ===
    waiting_for_user: bool                     # Whether waiting for user
    user_experiment_completed: bool            # Whether user completed experiment
    user_results_path: str                     # Path to results JSON
    user_visualization_desc: str               # Visualization description
    
    # === Result parsing phase ===
    parsed_results: Optional[dict]             # Parsed experiment results
    visualization_elements: list[dict]         # Visualization elements
    
    # === Paper writing phase ===
    paper_sections: dict                       # Section contents {name: latex}
    paper_draft: str                           # LaTeX draft
    paper_final: str                           # Final paper
    paper_cn: str                              # Chinese translation of final paper
    writing_iteration: int                     # Writing iteration count
    
    # === Paper reflection iteration (论文反思迭�? ===
    reflection_iteration: int                  # Current reflection iteration (max 2)
    paper_evaluation: Optional[dict]           # Paper quality evaluation result
    needs_additional_experiments: bool         # Whether additional experiments needed
    additional_experiment_plan: Optional[dict] # Plan for additional experiments
    reflection_feedback: str                   # Feedback on what's missing
    
    # Metadata
    error_message: Optional[str]
    logs: Annotated[list[str], operator.add]


def create_initial_state(
    research_domain: str = "遥感建筑物提�?,
    max_iterations: int = 10,
    score_threshold: float = 4.0,
) -> ResearchState:
    """
    Create initial state for the workflow.
    
    Args:
        research_domain: The research domain to focus on
        max_iterations: Maximum iterations before stopping
        score_threshold: Minimum score to accept an idea
        
    Returns:
        Initial ResearchState
    """
    return ResearchState(
        research_domain=research_domain,
        max_iterations=max_iterations,
        score_threshold=score_threshold,
        iteration=0,
        painpoint=None,
        painpoints_tried=[],
        retrieved_papers=[],
        idea_proposals=[],
        current_idea=None,
        review_result=None,
        code_feasibility=None,
        novelty_result=None,
        should_continue=True,
        final_idea=None,
        final_review=None,
        final_feasibility=None,
        proposal_markdown="",
        code_scaffold="",
        experiment_config={},
        # Knowledge retrieval enhancement
        pdf_sources=[],
        parsed_pdf_content=[],
        enhanced_papers=[],
        # Experiment planning
        experiment_plan=None,
        experiment_plan_markdown="",
        experiment_type="code_required",
        experiment_scaffold=None,
        experiment_result_template="",
        remote_sensing_constraints={},
        # Human-in-the-loop
        waiting_for_user=False,
        user_experiment_completed=False,
        user_results_path="",
        user_visualization_desc="",
        # Result parsing
        parsed_results=None,
        visualization_elements=[],
        # Paper writing
        paper_sections={},
        paper_draft="",
        paper_final="",
        paper_cn="",
        writing_iteration=0,
        # Paper reflection iteration
        reflection_iteration=0,
        paper_evaluation=None,
        needs_additional_experiments=False,
        additional_experiment_plan=None,
        reflection_feedback="",
        # Metadata
        error_message=None,
        logs=[],
    )
