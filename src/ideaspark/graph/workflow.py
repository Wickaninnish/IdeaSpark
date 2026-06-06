"""LangGraph workflow definition for IdeaSpark."""

import logging
from typing import Literal

from langgraph.graph import END, StateGraph

from ideaspark.config.settings import get_settings
from ideaspark.graph.edges import (
    route_experiment_type,
    route_user_completed,
    route_verification_decision,
    should_continue_iteration,
    should_refine_or_proceed,
    should_use_verification,
)
from ideaspark.graph.nodes import (
    check_code_feasibility,
    check_novelty,
    decide_next_action,
    extract_claims,
    finalize_idea,
    generate_idea,
    generate_proposal,
    generate_scaffold,
    parse_results,
    plan_experiment,
    refine_idea,
    retrieve_papers,
    review_idea,
    run_experiment,
    select_painpoint,
    targeted_refine,
    validate_results,
    verification_decision,
    verify_claims,
    wait_for_user,
)
from ideaspark.graph.state import ResearchState, create_initial_state

logger = logging.getLogger(__name__)


def create_workflow() -> StateGraph:
    """
    Create the IdeaSpark research workflow graph with optimized operation flow.
    
    Supports two evaluation modes controlled by verification_enabled feature flag:
    
    NEW (verification_enabled=True):
        select_painpoint → retrieve_papers → generate_idea
        → extract_claims → verify_claims → verification_decision
          ├─ "accept" → finalize_idea → ...
          ├─ "refine" → targeted_refine → extract_claims (loop)
          ├─ "search" → verify_claims (re-verify with remaining budget)
          └─ "reject" → select_painpoint (restart)
    
    LEGACY (verification_enabled=False):
        select_painpoint → retrieve_papers → generate_idea → check_novelty
        → review_idea → refine/feasibility → decide_next_action → ...
    
    Returns:
        StateGraph (not yet compiled)
    """
    settings = get_settings()
    workflow = StateGraph(ResearchState)
    
    # === Common nodes (always registered) ===
    workflow.add_node("select_painpoint", select_painpoint)
    workflow.add_node("retrieve_papers", retrieve_papers)
    workflow.add_node("generate_idea", generate_idea)
    workflow.add_node("finalize_idea", finalize_idea)
    
    # === 实验准备阶段节点 ===
    workflow.add_node("plan_experiment", plan_experiment)
    workflow.add_node("generate_proposal", generate_proposal)
    workflow.add_node("generate_scaffold", generate_scaffold)
    
    # === 实验执行阶段节点 ===
    workflow.add_node("run_experiment", run_experiment)
    workflow.add_node("wait_for_user", wait_for_user)
    workflow.add_node("validate_results", validate_results)
    
    # === 结果解析阶段节点 ===
    workflow.add_node("parse_results", parse_results)
    
    # === Entry point ===
    workflow.set_entry_point("select_painpoint")
    
    # === Common edges (before evaluation branching) ===
    workflow.add_edge("select_painpoint", "retrieve_papers")
    workflow.add_edge("retrieve_papers", "generate_idea")
    
    if settings.verification_enabled:
        # ===== NEW VERIFICATION SYSTEM =====
        
        # Verification nodes
        workflow.add_node("extract_claims", extract_claims)
        workflow.add_node("verify_claims", verify_claims)
        workflow.add_node("verification_decision", verification_decision)
        workflow.add_node("targeted_refine", targeted_refine)
        
        # After idea generation → enter verification pipeline
        workflow.add_edge("generate_idea", "extract_claims")
        workflow.add_edge("extract_claims", "verify_claims")
        workflow.add_edge("verify_claims", "verification_decision")
        
        # Verification decision routing
        workflow.add_conditional_edges(
            "verification_decision",
            route_verification_decision,
            {
                "accept": "finalize_idea",
                "refine": "targeted_refine",
                "search": "verify_claims",
                "reject": "select_painpoint",
            },
        )
        
        # After targeted refinement → re-extract claims for re-verification
        workflow.add_edge("targeted_refine", "extract_claims")
        
    else:
        # ===== LEGACY LLM SCORING SYSTEM =====
        
        # Legacy evaluation nodes
        workflow.add_node("check_novelty", check_novelty)
        workflow.add_node("review_idea", review_idea)
        workflow.add_node("refine_idea", refine_idea)
        workflow.add_node("check_code_feasibility", check_code_feasibility)
        workflow.add_node("decide_next_action", decide_next_action)
        
        # Legacy flow
        workflow.add_edge("generate_idea", "check_novelty")
        workflow.add_edge("check_novelty", "review_idea")
        
        workflow.add_conditional_edges(
            "review_idea",
            should_refine_or_proceed,
            {
                "refine": "refine_idea",
                "feasibility": "check_code_feasibility",
            },
        )
        
        workflow.add_edge("refine_idea", "check_novelty")
        workflow.add_edge("check_code_feasibility", "decide_next_action")
        
        workflow.add_conditional_edges(
            "decide_next_action",
            should_continue_iteration,
            {
                "continue": "select_painpoint",
                "finish": "finalize_idea",
            },
        )
    
    # === 实验准备阶段边 (common) ===
    workflow.add_edge("finalize_idea", "plan_experiment")
    workflow.add_edge("plan_experiment", "generate_proposal")
    workflow.add_edge("generate_proposal", "generate_scaffold")
    
    # 实验类型路由：需要代码 -> 实验执行，纯理论 -> 直接结束
    workflow.add_conditional_edges(
        "generate_scaffold",
        route_experiment_type,
        {
            "code": "run_experiment",
            "theory": END,
        },
    )
    
    # === 实验执行阶段边 ===
    workflow.add_edge("run_experiment", "wait_for_user")
    
    # 等待用户完成实验
    workflow.add_conditional_edges(
        "wait_for_user",
        route_user_completed,
        {
            "done": "validate_results",
            "wait": "wait_for_user",
        },
    )
    
    # 结果验证 -> 结果解析 -> 结束
    workflow.add_edge("validate_results", "parse_results")
    workflow.add_edge("parse_results", END)
    
    return workflow


def compile_workflow():
    """
    Create and compile the workflow.
    
    Returns:
        Compiled workflow ready for invocation
    """
    workflow = create_workflow()
    return workflow.compile()


class ResearchWorkflow:
    """High-level wrapper for the research workflow."""
    
    def __init__(self):
        """Initialize the workflow."""
        self.app = compile_workflow()
    
    def run(
        self,
        research_domain: str,
        max_iterations: int = 10,
        score_threshold: float = 4.0,
    ) -> ResearchState:
        """
        Run the complete research workflow.
        
        Args:
            research_domain: Domain to focus research on
            max_iterations: Maximum iterations before stopping
            score_threshold: Minimum score to accept an idea
            
        Returns:
            Final ResearchState with results
        """
        logger.info(f"Starting research workflow for: {research_domain}")
        
        # Create initial state
        initial_state = create_initial_state(
            research_domain=research_domain,
            max_iterations=max_iterations,
            score_threshold=score_threshold,
        )
        
        # Calculate recursion limit: verification loops can add cycles
        # Each verification iteration visits ~4 nodes, plus refinement adds more
        settings = get_settings()
        if settings.verification_enabled:
            # verification_max_rounds * 5 nodes per round + experiment phases
            recursion_limit = settings.verification_max_rounds * max_iterations * 6 + 60
        else:
            # Legacy: each ideation iteration visits 7 nodes + refine loops
            recursion_limit = max_iterations * 14 + 60
        
        # Run workflow
        final_state = self.app.invoke(
            initial_state,
            config={"recursion_limit": recursion_limit},
        )
        
        logger.info("Research workflow completed")
        return final_state
    
    def stream(
        self,
        research_domain: str,
        max_iterations: int = 10,
        score_threshold: float = 4.0,
    ):
        """
        Stream the workflow execution.
        
        Args:
            research_domain: Domain to focus research on
            max_iterations: Maximum iterations before stopping
            score_threshold: Minimum score to accept an idea
            
        Yields:
            State updates from each node
        """
        logger.info(f"Streaming research workflow for: {research_domain}")
        
        initial_state = create_initial_state(
            research_domain=research_domain,
            max_iterations=max_iterations,
            score_threshold=score_threshold,
        )
        
        settings = get_settings()
        if settings.verification_enabled:
            recursion_limit = settings.verification_max_rounds * max_iterations * 6 + 60
        else:
            recursion_limit = max_iterations * 14 + 60
        
        for event in self.app.stream(
            initial_state,
            config={"recursion_limit": recursion_limit},
        ):
            yield event
    
    def get_graph_image(self) -> bytes:
        """
        Get a PNG image of the workflow graph.
        
        Returns:
            PNG image bytes
        """
        return self.app.get_graph().draw_mermaid_png()
