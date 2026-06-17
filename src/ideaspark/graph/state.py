"""LangGraph state definition for IdeaSpark workflow.

D2 — State partitioned into sub-domains while keeping a single
ResearchState TypedDict for LangGraph compatibility. Field names,
reducer annotations, and checkpoint serialization keys are unchanged.
"""

import operator
from typing import Annotated, Optional, TypedDict

from ideaspark.models import IdeaProposal, PainPoint


# ------------------------------------------------------------------
# Sub-domain TypedDicts — "who owns the field's lifecycle"
# ------------------------------------------------------------------

class CoreState(TypedDict, total=False):
    """Core business state: configuration, iteration, ideation, decision."""

    # Configuration
    research_domain: str
    max_iterations: int
    score_threshold: float
    retrieve_top_k: int                    # Number of papers to retrieve (overrides settings default)
    output_mode: str                       # Run depth: "fast_preview" | "validated_idea" | "proposal" | "full"

    # Iteration tracking
    iteration: int

    # Pain point selection
    painpoint: Optional[PainPoint]
    painpoints_tried: Annotated[list[str], operator.add]  # IDs of tried painpoints

    # Ideation
    idea_proposals: Annotated[list[IdeaProposal], operator.add]  # All generated ideas
    current_idea: Optional[IdeaProposal]
    candidate_ideas: list[dict]            # Multi-candidate ideas per iteration
    candidate_reviews: list[dict]          # Quick reviews for candidate ranking

    # Decision making
    final_idea: Optional[IdeaProposal]
    iteration_history: list[dict]  # History of all iterations: [{idea_title, score, reason, painpoint_id}]

    # Version control
    version_id: str                            # Unique version identifier
    version_history: Annotated[list[dict], operator.add]  # Version history (P2-8: reducer for fan-out)

    # Metadata
    error_message: Optional[str]
    logs: Annotated[list[str], operator.add]


class RetrievalState(TypedDict, total=False):
    """Retrieval domain: papers, search budget, funnel, agentic search."""

    # Knowledge retrieval
    retrieved_papers: list[dict]
    retrieval_action: str                      # CRAG action: "CORRECT" / "INCORRECT" / "AMBIGUOUS" / "SKIPPED"
    retrieval_scores: list[float]              # Per-paper relevance scores from CRAG evaluator

    # Knowledge retrieval enhancement
    pdf_sources: list[str]                     # User-provided PDF paths
    parsed_pdf_content: list[dict]             # PyMuPDF parsed results
    enhanced_papers: list[dict]                # Tavily + PDF merged results

    # Agentic Search
    search_history: Annotated[list[dict], operator.add]  # [{agent, tool, query, results_count, timestamp}]

    # Dynamic Search Scheduling (Layer architecture)
    search_budget: int                             # Remaining search budget (API calls)
    search_strategy: str                           # Current strategy: "memory_first" | "academic_heavy" | "broad"
    trend_context: Optional[str]                   # Trend summary from TrendAgent

    # Funnel Retrieval Architecture
    funnel_expanded_queries: list[dict]             # Stage1: [{view_name, query_text}]
    funnel_recall_papers: list[dict]                # Stage2+3: deduped broad recall papers (50-300)
    funnel_threat_papers: list[dict]                # Stage6: top threat papers (3-10)
    funnel_threat_scores: list[float]               # Per-paper overall threat scores
    funnel_stage_stats: dict                        # {stage, count, elapsed_ms} diagnostic stats


class VerificationState(TypedDict, total=False):
    """Verification domain: claims, verdicts, screening, audit."""

    # Research Verification Runtime
    claims: list[dict]                             # 提取的断言 (Claim.to_dict())
    claim_verdicts: list[dict]                     # 断言验证结果 (ClaimVerdict.to_dict())
    verification_result: Optional[dict]            # 完整验证结果 (VerificationResult.to_dict())
    verification_round: int                        # 当前验证轮次
    verification_history: list[dict]               # 验证历史 [{round, overall_confidence, action, ...}]
    refinement_targets: list[str]                  # 定向修复目标
    verification_search_budget: int                # 验证阶段剩余搜索预算
    verification_decision_action: str              # 验证决策动作: "accept"/"targeted_refinement"/"continue_search"/"reject"

    # Level 0 Screening
    screening_result: Optional[dict]                # L0 筛查结果 (ScreeningResult.to_dict())

    # Level 1 Fast Verify
    fast_verify_result: Optional[dict]              # L1 快速验证结果 (FastVerifyResult.to_dict())

    # Level 3 Final Audit
    audit_result: Optional[dict]                    # L3 终审结果 (AuditResult.to_dict())

    # H2: fail-closed signalling when verification crashes / is incomplete
    verification_status: str                        # "" | "failed" — set when verify_claims/decision errors
    degraded: bool                                  # True when finalized without full verification (give_up path)

    # P1-6: 增量重验证 — 记录需要重新验证的 claim IDs
    dirty_claim_ids: list[str]                      # 需要重验的 claim ID 列表


class OutputState(TypedDict, total=False):
    """Output domain: proposal, scaffold, experiment plan, config."""

    # Output generation
    proposal_markdown: str
    code_scaffold: str
    experiment_config: dict

    # Experiment planning phase
    experiment_plan: Optional[dict]            # Experiment protocol
    experiment_plan_markdown: str              # Detailed Markdown experiment plan
    experiment_type: str                       # "code_required" | "theoretical"
    experiment_scaffold: Optional[dict]        # Code scaffold for experiment
    experiment_result_template: str            # Path to auto-generated result template
    domain_constraints: dict                   # Domain-specific constraints from DisciplineConfig
    code_feasibility: Optional[dict]           # H4: CodeCheckerAgent feasibility result (shared plan→proposal/scaffold)


# ------------------------------------------------------------------
# Composite state — fully compatible with LangGraph
# ------------------------------------------------------------------

class ResearchState(CoreState, RetrievalState, VerificationState, OutputState):
    """State shared across all nodes in the research workflow.

    Partitioned into sub-domains for developer boundary awareness.
    At runtime this is still a single dict; new fields must belong
    to one of the four sub-domains.
    """
    pass


def create_initial_state(
    research_domain: str,
    max_iterations: int = 10,
    score_threshold: float = 4.0,
    retrieve_top_k: int = 0,
    output_mode: str = "validated_idea",
) -> ResearchState:
    """
    Create initial state for the workflow.

    Args:
        research_domain: The research domain to focus on
        max_iterations: Maximum iterations before stopping
        score_threshold: Minimum score threshold for accepting ideas
        retrieve_top_k: Number of papers to retrieve (0 = use settings default)
        output_mode: Run depth controlling where the workflow stops.
            "fast_preview"   — stop after L1 fast verify (idea + threats)
            "validated_idea" — full verification + finalize, then stop (default)
            "proposal"       — also generate the research proposal
            "full"           — proposal + experiment plan + code scaffold

    Returns:
        Initial ResearchState
    """
    import uuid
    from datetime import datetime

    version_id = f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}_{str(uuid.uuid4())[:8]}"

    # Resolve retrieve_top_k: if 0, use settings default
    if retrieve_top_k <= 0:
        from ideaspark.config.settings import get_settings
        retrieve_top_k = get_settings().retrieve_top_k

    # Normalize output_mode to a known value
    valid_modes = {"fast_preview", "validated_idea", "proposal", "full"}
    if output_mode not in valid_modes:
        output_mode = "validated_idea"

    from ideaspark.config.settings import get_settings as _get_settings
    _settings = _get_settings()

    return ResearchState(
        research_domain=research_domain,
        max_iterations=max_iterations,
        score_threshold=score_threshold,
        retrieve_top_k=retrieve_top_k,
        output_mode=output_mode,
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
        final_idea=None,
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
        code_feasibility=None,
        verification_status="",
        degraded=False,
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
        search_budget=_settings.ideation_search_budget,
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
        # Level 0 Screening
        screening_result=None,
        # Level 1 Fast Verify
        fast_verify_result=None,
        # Level 3 Final Audit
        audit_result=None,
        # P1-6: 增量重验证
        dirty_claim_ids=[],
        # Funnel Retrieval Architecture
        funnel_expanded_queries=[],
        funnel_recall_papers=[],
        funnel_threat_papers=[],
        funnel_threat_scores=[],
        funnel_stage_stats={},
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
