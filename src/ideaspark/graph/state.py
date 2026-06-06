"""LangGraph state definition for IdeaSpark workflow."""

import operator
from typing import Annotated, Optional, TypedDict

from ideaspark.models import CodeFeasibility, IdeaProposal, PainPoint, ReviewResult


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
    retrieval_action: str                      # CRAG action: "CORRECT" / "INCORRECT" / "AMBIGUOUS" / "SKIPPED"
    retrieval_scores: list[float]              # Per-paper relevance scores from CRAG evaluator
    
    # Ideation
    idea_proposals: Annotated[list[IdeaProposal], operator.add]  # All generated ideas
    current_idea: Optional[IdeaProposal]
    candidate_ideas: list[dict]            # Multi-candidate ideas per iteration
    candidate_reviews: list[dict]          # Quick reviews for candidate ranking
    
    # Review
    review_result: Optional[ReviewResult]
    refine_count: int                      # Number of refine iterations for current idea
    
    # Code feasibility
    code_feasibility: Optional[CodeFeasibility]
    
    # Novelty check
    novelty_result: Optional[dict]
    
    # Decision making
    should_continue: bool
    final_idea: Optional[IdeaProposal]
    final_review: Optional[ReviewResult]
    final_feasibility: Optional[CodeFeasibility]
    final_novelty_result: Optional[dict]  # Added for completeness
    evaluation_metrics: dict  # Added for intelligent decision system
    decision_reason: list[str]  # Added for decision transparency
    iteration_history: list[dict]  # History of all iterations: [{idea_title, score, reason, painpoint_id}]
    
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
    domain_constraints: dict                   # Domain-specific constraints from DisciplineConfig
    
    # === Human-in-the-loop phase ===
    waiting_for_user: bool                     # Whether waiting for user
    user_experiment_completed: bool            # Whether user completed experiment
    user_results_path: str                     # Path to results JSON
    user_visualization_desc: str               # Visualization description
    
    # === Experiment execution phase ===
    experiment_execution_logs: str             # Experiment execution logs
    experiment_execution_errors: str           # Experiment execution errors
    experiment_directory: str                  # Experiment directory path
    
    # === Result parsing phase ===
    parsed_results: Optional[dict]             # Parsed experiment results
    visualization_elements: list[dict]         # Visualization elements
    validation_passed: bool                    # Whether results validation passed
    validation_errors: list[str]               # Validation errors
    validation_warnings: list[str]             # Validation warnings
    
    # === Version control ===
    version_id: str                            # Unique version identifier
    version_history: list[dict]                # Version history
    
    # === Agentic Search ===
    search_history: Annotated[list[dict], operator.add]  # [{agent, tool, query, results_count, timestamp}]
    
    # === Dynamic Search Scheduling (Layer architecture) ===
    search_budget: int                             # Remaining search budget (API calls)
    search_strategy: str                           # Current strategy: "memory_first" | "academic_heavy" | "broad"
    trend_context: Optional[str]                   # Trend summary from TrendAgent
    
    # === Research Verification Runtime ===
    claims: list[dict]                             # 提取的断言 (Claim.to_dict())
    claim_verdicts: list[dict]                     # 断言验证结果 (ClaimVerdict.to_dict())
    verification_result: Optional[dict]            # 完整验证结果 (VerificationResult.to_dict())
    verification_round: int                        # 当前验证轮次
    verification_history: list[dict]               # 验证历史 [{round, overall_confidence, action, ...}]
    refinement_targets: list[str]                  # 定向修复目标
    verification_search_budget: int                # 验证阶段剩余搜索预算
    verification_decision_action: str              # 验证决策动作: "accept"/"targeted_refinement"/"continue_search"/"reject"
    
    # Metadata
    error_message: Optional[str]
    logs: Annotated[list[str], operator.add]


def create_initial_state(
    research_domain: str,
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
    import uuid
    from datetime import datetime
    
    version_id = f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}_{str(uuid.uuid4())[:8]}"
    
    return ResearchState(
        research_domain=research_domain,
        max_iterations=max_iterations,
        score_threshold=score_threshold,
        iteration=0,
        painpoint=None,
        painpoints_tried=[],
        retrieved_papers=[],
        retrieval_action="SKIPPED",
        retrieval_scores=[],
        idea_proposals=[],
        current_idea=None,
        candidate_ideas=[],
        candidate_reviews=[],
        review_result=None,
        refine_count=0,
        code_feasibility=None,
        novelty_result=None,
        should_continue=True,
        final_idea=None,
        final_review=None,
        final_feasibility=None,
        final_novelty_result=None,
        evaluation_metrics={},
        decision_reason=[],
        iteration_history=[],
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
        domain_constraints={},
        # Human-in-the-loop
        waiting_for_user=False,
        user_experiment_completed=False,
        user_results_path="",
        user_visualization_desc="",
        # Experiment execution
        experiment_execution_logs=None,
        experiment_execution_errors=None,
        experiment_directory=None,
        # Result parsing
        parsed_results=None,
        visualization_elements=[],
        validation_passed=False,
        validation_errors=[],
        validation_warnings=[],
        # Version control
        version_id=version_id,
        version_history=[{
            "version_id": version_id,
            "timestamp": datetime.now().isoformat(),
            "description": "Initial version",
            "state_snapshot": {}
        }],
        # Metadata
        error_message=None,
        logs=[],
        # Dynamic search scheduling
        search_budget=20,
        search_strategy="memory_first",
        trend_context=None,
        # Verification Runtime
        claims=[],
        claim_verdicts=[],
        verification_result=None,
        verification_round=0,
        verification_history=[],
        refinement_targets=[],
        verification_search_budget=30,
        verification_decision_action="",
    )


def update_version_history(state: ResearchState, description: str) -> ResearchState:
    """
    Update version history with current state snapshot.
    
    Args:
        state: Current research state
        description: Description of the version
        
    Returns:
        Updated research state with new version history
    """
    import uuid
    from datetime import datetime
    
    # Create new version ID
    new_version_id = f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}_{str(uuid.uuid4())[:8]}"
    
    # Create state snapshot (only include relevant fields)
    state_snapshot = {
        "final_idea": state.get("final_idea").to_dict() if hasattr(state.get("final_idea"), "to_dict") else state.get("final_idea"),
        "experiment_plan": state.get("experiment_plan"),
        "parsed_results": state.get("parsed_results"),
    }
    
    # Create new version entry
    new_version = {
        "version_id": new_version_id,
        "timestamp": datetime.now().isoformat(),
        "description": description,
        "state_snapshot": state_snapshot
    }
    
    # Update version history
    version_history = state.get("version_history", [])
    version_history.append(new_version)
    
    # Update state
    updated_state = state.copy()
    updated_state["version_id"] = new_version_id
    updated_state["version_history"] = version_history
    
    return updated_state


def validate_state(state: ResearchState) -> bool:
    """
    Validate state integrity and consistency.
    
    Args:
        state: Research state to validate
        
    Returns:
        True if state is valid, False otherwise
    """
    # Check required fields
    required_fields = ["research_domain", "max_iterations", "score_threshold"]
    for field in required_fields:
        if field not in state:
            return False
    
    # Check version history
    if "version_history" in state:
        version_history = state["version_history"]
        if not isinstance(version_history, list):
            return False
        for version in version_history:
            if not isinstance(version, dict):
                return False
            if "version_id" not in version or "timestamp" not in version:
                return False
    
    # Check logs
    if "logs" in state and not isinstance(state["logs"], list):
        return False
    
    return True
