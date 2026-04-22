"""LangGraph workflow definition for IdeaSpark."""

import logging
from typing import Literal

from langgraph.graph import END, StateGraph

from ideaspark.graph.edges import (
    should_continue_iteration,
    should_refine_or_proceed,
    route_experiment_type,
    route_user_completed,
)
from ideaspark.graph.nodes import (
    check_code_feasibility,
    check_novelty,
    decide_next_action,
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
    validate_results,
    wait_for_user,
)
from ideaspark.graph.state import ResearchState, create_initial_state

logger = logging.getLogger(__name__)


def create_workflow() -> StateGraph:
    """
    Create the IdeaSpark research workflow graph with optimized operation flow.
    
    优化后的四阶段流程：
    - 初始化阶段：系统初始化 + 配置管理
    - 智能构思阶段：痛点选择 -> 知识检索 -> 想法生成 -> 智能评估 -> 决策与迭代 -> 最终想法确认
    - 实验准备阶段：实验规划 -> 代码生成 -> 实验环境准备
    - 实验执行阶段：实验运行 -> 结果收集与验证 -> 结果解析
    
    Returns:
        StateGraph (not yet compiled)
    """
    workflow = StateGraph(ResearchState)
    
    # === 智能构思阶段节点 ===
    workflow.add_node("select_painpoint", select_painpoint)
    workflow.add_node("retrieve_papers", retrieve_papers)
    workflow.add_node("generate_idea", generate_idea)
    workflow.add_node("check_novelty", check_novelty)
    workflow.add_node("review_idea", review_idea)
    workflow.add_node("refine_idea", refine_idea)  # Task 2: Refine loop
    workflow.add_node("check_code_feasibility", check_code_feasibility)
    workflow.add_node("decide_next_action", decide_next_action)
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
    
    # === 智能构思阶段边 ===
    workflow.add_edge("select_painpoint", "retrieve_papers")
    workflow.add_edge("retrieve_papers", "generate_idea")
    workflow.add_edge("generate_idea", "check_novelty")
    workflow.add_edge("check_novelty", "review_idea")
    
    # Task 2: After review, either refine or proceed to feasibility
    workflow.add_conditional_edges(
        "review_idea",
        should_refine_or_proceed,
        {
            "refine": "refine_idea",           # Refine loop
            "feasibility": "check_code_feasibility",  # Proceed
        },
    )
    
    # Task 2: After refine, go back to review for re-evaluation
    workflow.add_edge("refine_idea", "check_novelty")
    
    workflow.add_edge("check_code_feasibility", "decide_next_action")
    
    # 智能决策：继续迭代 or 进入最终想法确认
    workflow.add_conditional_edges(
        "decide_next_action",
        should_continue_iteration,
        {
            "continue": "select_painpoint",      # 继续迭代
            "finish": "finalize_idea",           # 确认最终想法
        },
    )
    
    # === 实验准备阶段边 ===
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
        
        # Calculate recursion limit: each ideation iteration visits 7 nodes,
        # plus refine loop can add up to 2*3 more nodes per iteration,
        # plus ~20 nodes for phases 2-4 (planning, scaffold, parsing).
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
