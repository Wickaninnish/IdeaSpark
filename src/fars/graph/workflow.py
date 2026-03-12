"""LangGraph workflow definition for FARS."""

import logging
from typing import Literal

from langgraph.graph import END, StateGraph

from fars.graph.edges import should_continue_iteration
from fars.graph.nodes import (
    check_code_feasibility,
    check_novelty,
    decide_next_action,
    evaluate_paper,
    finalize_idea,
    generate_idea,
    generate_proposal,
    generate_scaffold,
    generate_sections,
    parse_results,
    plan_additional_experiments,
    plan_experiment,
    polish_paper,
    retrieve_papers,
    review_idea,
    select_painpoint,
    wait_for_user,
)
from fars.graph.state import ResearchState, create_initial_state

logger = logging.getLogger(__name__)


# --- Conditional edge functions for new nodes ---

def route_experiment_type(state: ResearchState) -> Literal["code", "theory"]:
    """Route based on experiment type."""
    if state.get("experiment_type") == "code_required":
        return "code"
    return "theory"


def route_user_completed(state: ResearchState) -> Literal["done", "wait"]:
    """Route based on whether user completed experiments."""
    if state.get("user_experiment_completed"):
        return "done"
    return "wait"


def route_writing_iteration(state: ResearchState) -> Literal["done", "revise"]:
    """Route based on writing iteration count."""
    if state.get("writing_iteration", 0) >= 2:
        return "done"
    return "revise"


def route_paper_evaluation(state: ResearchState) -> Literal["finalize", "add_experiments"]:
    """Route based on paper evaluation results."""
    if state.get("needs_additional_experiments", False):
        return "add_experiments"
    return "finalize"


def create_workflow() -> StateGraph:
    """
    Create the FARS research workflow graph.
    
    四阶段流�?
    - 阶段一（迭代构�?+ 确认想法�? select_painpoint -> ... -> decide_next_action -> finalize_idea
    - 阶段二（实验规划 + 脚手架）: plan_experiment -> generate_proposal -> generate_scaffold -> wait_for_user
    - 阶段三（用户实验�? 用户手工实验 -> upload-results -> resume
    - 阶段四（论文写作 + 反思迭代）: parse_results -> generate_sections -> polish_paper -> evaluate_paper
      - 如果论文评估发现实验不足 -> plan_additional_experiments -> wait_for_user（循环回阶段三）
      - 如果论文评估通过 -> END
    
    Returns:
        StateGraph (not yet compiled)
    """
    workflow = StateGraph(ResearchState)
    
    # === 阶段一节点：迭代构�?+ 确认想法 ===
    workflow.add_node("select_painpoint", select_painpoint)
    workflow.add_node("retrieve_papers", retrieve_papers)
    workflow.add_node("generate_idea", generate_idea)
    workflow.add_node("check_novelty", check_novelty)
    workflow.add_node("review_idea", review_idea)
    workflow.add_node("check_code_feasibility", check_code_feasibility)
    workflow.add_node("decide_next_action", decide_next_action)
    workflow.add_node("finalize_idea", finalize_idea)
    
    # === 阶段二节点：生成实验方案和脚手架 ===
    workflow.add_node("plan_experiment", plan_experiment)
    workflow.add_node("generate_proposal", generate_proposal)
    workflow.add_node("generate_scaffold", generate_scaffold)
    workflow.add_node("wait_for_user", wait_for_user)
    
    # === 阶段四节点：写论�?+ 反思迭�?===
    workflow.add_node("parse_results", parse_results)
    workflow.add_node("generate_sections", generate_sections)
    workflow.add_node("polish_paper", polish_paper)
    workflow.add_node("evaluate_paper", evaluate_paper)
    workflow.add_node("plan_additional_experiments", plan_additional_experiments)
    
    # === Entry point ===
    workflow.set_entry_point("select_painpoint")
    
    # === 阶段一边：迭代构思循�?===
    workflow.add_edge("select_painpoint", "retrieve_papers")
    workflow.add_edge("retrieve_papers", "generate_idea")
    workflow.add_edge("generate_idea", "check_novelty")
    workflow.add_edge("check_novelty", "review_idea")
    workflow.add_edge("review_idea", "check_code_feasibility")
    workflow.add_edge("check_code_feasibility", "decide_next_action")
    
    # 迭代决策：继续循�?or 进入 finalize_idea 确认想法
    workflow.add_conditional_edges(
        "decide_next_action",
        should_continue_iteration,
        {
            "continue": "select_painpoint",      # 继续迭代
            "finish": "finalize_idea",           # 确认最终想法（阶段一结束�?
        },
    )
    
    # === 阶段二边：生成实验方案和脚手�?===
    workflow.add_edge("finalize_idea", "plan_experiment")
    workflow.add_edge("plan_experiment", "generate_proposal")
    workflow.add_edge("generate_proposal", "generate_scaffold")
    
    # 实验类型路由：需要代�?�?wait_for_user，纯理论 �?直接写论�?
    workflow.add_conditional_edges(
        "generate_scaffold",
        route_experiment_type,
        {
            "code": "wait_for_user",
            "theory": "parse_results",
        },
    )
    
    # Wait for user routing
    workflow.add_conditional_edges(
        "wait_for_user",
        route_user_completed,
        {
            "done": "parse_results",
            "wait": "wait_for_user",
        },
    )
    
    # === 阶段四边：写论文 + 反思迭�?===
    workflow.add_edge("parse_results", "generate_sections")
    workflow.add_edge("generate_sections", "polish_paper")
    
    # Writing iteration routing (internal polish loop)
    workflow.add_conditional_edges(
        "polish_paper",
        route_writing_iteration,
        {
            "done": "evaluate_paper",
            "revise": "generate_sections",
        },
    )
    
    # Paper evaluation routing (reflection iteration)
    workflow.add_conditional_edges(
        "evaluate_paper",
        route_paper_evaluation,
        {
            "finalize": END,
            "add_experiments": "plan_additional_experiments",
        },
    )
    
    # Additional experiments loop back to wait_for_user
    workflow.add_edge("plan_additional_experiments", "wait_for_user")
    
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
        research_domain: str = "遥感建筑物提�?,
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
        
        # Calculate recursion limit: each ideation iteration visits 7 nodes,
        # plus ~20 nodes for phases 2-4 (planning, scaffold, parsing, writing).
        recursion_limit = max_iterations * 8 + 50
        
        # Run workflow
        final_state = self.app.invoke(
            initial_state,
            config={"recursion_limit": recursion_limit},
        )
        
        logger.info("Research workflow completed")
        return final_state
    
    def stream(
        self,
        research_domain: str = "遥感建筑物提�?,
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
        
        recursion_limit = max_iterations * 8 + 50
        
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
