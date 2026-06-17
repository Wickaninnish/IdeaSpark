"""LangGraph workflow definition for IdeaSpark."""

import logging
import sqlite3
import uuid
from typing import Literal

from langgraph.graph import END, StateGraph

from ideaspark.config.settings import get_settings
from ideaspark.graph.edges import (
    route_after_finalize,
    route_fast_verify,
    route_final_audit,
    route_screening,
    route_verification_decision,
)
from ideaspark.graph.nodes import (
    extract_claims,
    fast_verify,
    final_audit,
    finalize_idea,
    funnel_recall,
    generate_idea,
    generate_proposal,
    generate_scaffold,
    plan_experiment,
    retrieve_papers,
    reset_verification_runtime,
    screen_idea,
    select_painpoint,
    targeted_refine,
    verification_decision,
    verify_claims,
)
from ideaspark.graph.state import ResearchState, create_initial_state

logger = logging.getLogger(__name__)


def create_workflow() -> StateGraph:
    """
    Create the IdeaSpark research workflow graph.

    Main flow (verification runtime as sole evaluation path):
        select_painpoint → retrieve_papers → generate_idea
        → funnel_recall → screen_idea
        → extract_claims → fast_verify
          ├─ "preview_stop" (fast_preview mode) → finalize_idea → END
          └─ "proceed" → verify_claims → verification_decision
              ├─ "accept" → final_audit → finalize_idea → (gated by output_mode)
              ├─ "refine" → targeted_refine → extract_claims (loop)
              ├─ "search" → verify_claims (re-verify existing claims with remaining budget)
              └─ "reject" → select_painpoint (restart)

        finalize_idea → route_after_finalize (output_mode):
          ├─ fast_preview / validated_idea → END
          ├─ proposal → generate_proposal → END
          └─ full → plan_experiment → generate_scaffold → END  ∥  generate_proposal → END

    Returns:
        StateGraph (not yet compiled)
    """
    settings = get_settings()
    workflow = StateGraph(ResearchState)

    # === Core nodes ===
    workflow.add_node("select_painpoint", select_painpoint)
    workflow.add_node("retrieve_papers", retrieve_papers)
    workflow.add_node("generate_idea", generate_idea)
    workflow.add_node("finalize_idea", finalize_idea)

    # === Verification nodes ===
    workflow.add_node("funnel_recall", funnel_recall)
    workflow.add_node("screen_idea", screen_idea)
    workflow.add_node("extract_claims", extract_claims)
    workflow.add_node("fast_verify", fast_verify)
    workflow.add_node("verify_claims", verify_claims)
    workflow.add_node("verification_decision", verification_decision)
    workflow.add_node("targeted_refine", targeted_refine)
    workflow.add_node("final_audit", final_audit)

    # === Experiment planning nodes ===
    workflow.add_node("plan_experiment", plan_experiment)
    workflow.add_node("generate_proposal", generate_proposal)
    workflow.add_node("generate_scaffold", generate_scaffold)

    # === Entry point ===
    workflow.set_entry_point("select_painpoint")

    # === Edges ===
    workflow.add_edge("select_painpoint", "retrieve_papers")
    workflow.add_edge("retrieve_papers", "generate_idea")

    # Idea generation → funnel recall → L0 screening
    workflow.add_edge("generate_idea", "funnel_recall")
    workflow.add_edge("funnel_recall", "screen_idea")

    # L0 screening routing
    workflow.add_conditional_edges(
        "screen_idea",
        route_screening,
        {
            "pass": "extract_claims",
            "reject": "select_painpoint",
            "give_up": "finalize_idea",
        },
    )

    workflow.add_edge("extract_claims", "fast_verify")

    # L1 fast verify routing
    workflow.add_conditional_edges(
        "fast_verify",
        route_fast_verify,
        {
            "proceed": "verify_claims",
            "preview_stop": "finalize_idea",
            "reject": "select_painpoint",
            "give_up": "finalize_idea",
        },
    )

    workflow.add_edge("verify_claims", "verification_decision")

    # Verification decision routing
    workflow.add_conditional_edges(
        "verification_decision",
        route_verification_decision,
        {
            "accept": "final_audit",
            "refine": "targeted_refine",
            "search": "verify_claims",
            "reject": "select_painpoint",
        },
    )

    # L3 final audit routing
    workflow.add_conditional_edges(
        "final_audit",
        route_final_audit,
        {
            "pass": "finalize_idea",
            "reject": "select_painpoint",
            "give_up": "finalize_idea",
        },
    )

    # After targeted refinement → re-extract claims for re-verification
    workflow.add_edge("targeted_refine", "extract_claims")

    # === Output stage edges — gated by output_mode (run depth) ===
    # finalize_idea routes by depth:
    #   fast_preview / validated_idea → END (idea is the deliverable)
    #   proposal                      → generate_proposal → END
    #   full                          → plan_experiment ∥ generate_proposal
    workflow.add_conditional_edges(
        "finalize_idea",
        route_after_finalize,
        {
            "stop": END,
            "proposal": "generate_proposal",
            "plan": "plan_experiment",
        },
    )
    # Independent terminal paths (no join barrier): each reaches END on its own.
    workflow.add_edge("plan_experiment", "generate_scaffold")
    workflow.add_edge("generate_scaffold", END)
    workflow.add_edge("generate_proposal", END)

    return workflow


def create_output_workflow() -> StateGraph:
    """
    Create an output-only graph that re-enters at finalize_idea.

    This is used for "follow-up content generation": when an idea has already
    been validated/approved in a prior run, the user can generate the proposal /
    experiment plan / code scaffold without re-running ideation or verification.

    The graph is seeded with the approved idea (plus its verification result and
    retrieved papers) and reuses the exact same node functions and
    route_after_finalize routing as the main graph:

        finalize_idea → route_after_finalize (output_mode):
          ├─ fast_preview / validated_idea → END
          ├─ proposal → generate_proposal → END
          └─ full     → plan_experiment → generate_scaffold → END  ∥  generate_proposal → END

    Returns:
        StateGraph (not yet compiled)
    """
    workflow = StateGraph(ResearchState)

    # Reuse the same node functions as the main graph
    workflow.add_node("finalize_idea", finalize_idea)
    workflow.add_node("plan_experiment", plan_experiment)
    workflow.add_node("generate_proposal", generate_proposal)
    workflow.add_node("generate_scaffold", generate_scaffold)

    workflow.set_entry_point("finalize_idea")

    workflow.add_conditional_edges(
        "finalize_idea",
        route_after_finalize,
        {
            "stop": END,
            "proposal": "generate_proposal",
            "plan": "plan_experiment",
        },
    )
    workflow.add_edge("plan_experiment", "generate_scaffold")
    workflow.add_edge("generate_scaffold", END)
    workflow.add_edge("generate_proposal", END)

    return workflow


def _compile_with_checkpointer(workflow: StateGraph):
    """Compile a StateGraph with a SqliteSaver checkpointer when available.

    Shared by compile_workflow() and the output-only graph so both get the
    same crash-recovery behaviour and degrade identically if the checkpoint
    package is missing.
    """
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
        settings = get_settings()
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_db = str(settings.data_dir / "checkpoints.db")
        conn = sqlite3.connect(checkpoint_db, check_same_thread=False)
        saver = SqliteSaver(conn)
        saver.setup()  # creates checkpoint tables if absent
        return workflow.compile(checkpointer=saver)
    except ImportError:
        logger.error(
            "langgraph.checkpoint.sqlite not available — checkpoint/resume DISABLED. "
            "Install langgraph-checkpoint-sqlite to enable crash recovery. "
            "Compiling without checkpointer."
        )
        return workflow.compile()
    except Exception as e:
        logger.warning(f"Failed to initialize checkpointer: {e}, compiling without checkpointer")
        return workflow.compile()


def compile_workflow():
    """
    Create and compile the workflow with SqliteSaver checkpointer.

    P0-4b: 挂载 checkpointer，崩溃后可从最后 checkpoint 恢复。

    Returns:
        Compiled workflow ready for invocation
    """
    workflow = create_workflow()

    # P0-4b: 挂载 SqliteSaver checkpointer
    # H1: SqliteSaver.from_conn_string is a @contextmanager (must be used inside a
    # `with` block); calling it as `saver = from_conn_string(...)` yields a context
    # manager object, not a saver, so checkpointing silently never worked. Construct
    # the saver directly from a sqlite3 connection instead.
    return _compile_with_checkpointer(workflow)


class ResearchWorkflow:
    """High-level wrapper for the research workflow."""
    
    def __init__(self):
        """Initialize the workflow."""
        self.app = compile_workflow()
        # Output-only graph (re-enters at finalize_idea); compiled lazily on first
        # follow-up generation so normal runs don't pay the extra compile cost.
        self._output_app = None
        # H1: per-run checkpoint thread id; (re)generated at the start of each
        # run()/stream() so _degraded_finalize can recover the correct checkpoint.
        self._thread_id = uuid.uuid4().hex
    
    def run(
        self,
        research_domain: str,
        max_iterations: int = 10,
        score_threshold: float = 4.0,
        retrieve_top_k: int = 0,
        output_mode: str = "validated_idea",
    ) -> ResearchState:
        """
        Run the complete research workflow.

        Args:
            research_domain: Domain to focus research on
            max_iterations: Maximum iterations before stopping
            score_threshold: Minimum score to accept an idea
            retrieve_top_k: Number of papers to retrieve (0 = use settings default)
            output_mode: Run depth — "fast_preview" | "validated_idea" | "proposal" | "full"

        Returns:
            Final ResearchState with results
        """
        logger.info(f"Starting research workflow for: {research_domain} (mode={output_mode})")

        # Reset per-run verification runtime (API counter + Governor clock)
        reset_verification_runtime()

        # Create initial state
        initial_state = create_initial_state(
            research_domain=research_domain,
            max_iterations=max_iterations,
            score_threshold=score_threshold,
            retrieve_top_k=retrieve_top_k,
            output_mode=output_mode,
        )
        
        # Calculate recursion limit
        # P0-4a: 修正公式 — 按实际节点步数计算，不设 80 硬顶
        # 每个痛点循环约 8 节点 + 每轮验证循环约 5 节点
        settings = get_settings()
        recursion_limit = max_iterations * (8 + settings.verification_max_rounds * 5) + 20
        
        # Run workflow
        # P0-4b: 捕获 GraphRecursionError 后降级收尾
        # H1: thread a stable per-run thread_id so checkpoints are written under a
        # real id (and _degraded_finalize can read them back).
        self._thread_id = uuid.uuid4().hex
        try:
            final_state = self.app.invoke(
                initial_state,
                config={
                    "recursion_limit": recursion_limit,
                    "configurable": {"thread_id": self._thread_id},
                },
            )
        except Exception as exc:
            # GraphRecursionError 或其他异常：尝试从 checkpoint 取 best-so-far 降级收尾
            logger.error(f"Workflow execution failed: {exc}")
            final_state = self._degraded_finalize(initial_state, str(exc))
        
        logger.info("Research workflow completed")
        return final_state
    
    def stream(
        self,
        research_domain: str,
        max_iterations: int = 10,
        score_threshold: float = 4.0,
        retrieve_top_k: int = 0,
        output_mode: str = "validated_idea",
    ):
        """
        Stream the workflow execution.

        Args:
            research_domain: Domain to focus research on
            max_iterations: Maximum iterations before stopping
            score_threshold: Minimum score to accept an idea
            retrieve_top_k: Number of papers to retrieve (0 = use settings default)
            output_mode: Run depth — "fast_preview" | "validated_idea" | "proposal" | "full"

        Yields:
            State updates from each node
        """
        logger.info(f"Streaming research workflow for: {research_domain} (mode={output_mode})")

        # Reset per-run verification runtime (API counter + Governor clock)
        reset_verification_runtime()

        initial_state = create_initial_state(
            research_domain=research_domain,
            max_iterations=max_iterations,
            score_threshold=score_threshold,
            retrieve_top_k=retrieve_top_k,
            output_mode=output_mode,
        )
        
        settings = get_settings()
        recursion_limit = max_iterations * (8 + settings.verification_max_rounds * 5) + 20

        # H1: stable per-run thread_id for checkpointing (see run()).
        self._thread_id = uuid.uuid4().hex
        for event in self.app.stream(
            initial_state,
            config={
                "recursion_limit": recursion_limit,
                "configurable": {"thread_id": self._thread_id},
            },
        ):
            yield event
    
    def stream_output_only(
        self,
        seed_state: dict,
        output_mode: str = "full",
    ):
        """
        Stream an output-only run that re-enters at finalize_idea.

        Used for follow-up content generation on an already-validated idea:
        generates proposal / experiment plan / code scaffold without repeating
        ideation or verification.

        Args:
            seed_state: Fields carried over from the prior run. Must contain a
                usable idea under "final_idea" (or "current_idea"). Typically also
                includes verification_result, retrieved_papers, claim_verdicts,
                code_feasibility, domain_constraints and research_domain so the
                output nodes have full context.
            output_mode: Run depth for the follow-up (defaults to "full" so all
                downstream artifacts are produced).

        Yields:
            State updates from each output node (same {node_name: update} format).
        """
        from ideaspark.application.state_codec import restore_idea_proposal

        logger.info(f"Streaming output-only workflow (mode={output_mode})")

        # Reset per-run verification runtime for clean budget/clock accounting.
        reset_verification_runtime()

        # Compile the output-only graph on first use.
        if self._output_app is None:
            self._output_app = _compile_with_checkpointer(create_output_workflow())

        # Build a full initial state, then overlay the seed fields so every state
        # key the output nodes may read exists with a sane default.
        research_domain = seed_state.get("research_domain", "") or ""
        initial_state = create_initial_state(
            research_domain=research_domain,
            output_mode=output_mode,
        )

        # Overlay seed fields (skip None so we don't clobber initialized defaults).
        for key, value in seed_state.items():
            if value is not None:
                initial_state[key] = value

        # Restore typed idea objects from their serialized dict form.
        idea = seed_state.get("final_idea") or seed_state.get("current_idea")
        idea = restore_idea_proposal(idea)
        initial_state["final_idea"] = idea
        initial_state["current_idea"] = idea

        # finalize_idea routing reads output_mode; ensure it reflects the follow-up depth.
        initial_state["output_mode"] = output_mode

        self._thread_id = uuid.uuid4().hex
        for event in self._output_app.stream(
            initial_state,
            config={
                "recursion_limit": 50,
                "configurable": {"thread_id": self._thread_id},
            },
        ):
            yield event

    def get_graph_image(self) -> bytes:
        """
        Get a PNG image of the workflow graph.
        
        Returns:
            PNG image bytes
        """
        return self.app.get_graph().draw_mermaid_png()
    
    def _degraded_finalize(self, initial_state: dict, error_msg: str) -> ResearchState:
        """P0-4b: 异常降级收尾 — 从 checkpoint 取 best-so-far 状态，
        按 conditional_accept 流程直接走 finalize → proposal，保证'有产出地失败'。"""
        from ideaspark.graph.state import ResearchState
        
        logger.warning(f"Degraded finalize triggered: {error_msg}")
        
        # 尝试从 app 获取最后状态
        # H1: use the SAME thread_id the failed run wrote checkpoints under;
        # the previous hardcoded "default" never matched a real run.
        try:
            config = {"configurable": {"thread_id": self._thread_id}}
            checkpoint_state = self.app.get_state(config)
            if checkpoint_state and checkpoint_state.values:
                state = dict(checkpoint_state.values)
                logger.info("Recovered state from checkpoint for degraded finalize")
                # 如果有 current_idea 但没有 final_idea，强制接受
                if state.get("current_idea") and not state.get("final_idea"):
                    state["final_idea"] = state["current_idea"]
                    state["verification_decision_action"] = "conditional_accept"
                state["error_message"] = f"Workflow interrupted: {error_msg}. Results may be incomplete."
                return ResearchState(**{k: v for k, v in state.items() if v is not None})
        except Exception as e:
            logger.warning(f"Failed to recover from checkpoint: {e}")
        
        # 无法恢复 checkpoint，返回带错误信息的初始状态
        result = dict(initial_state)
        result["error_message"] = f"Workflow failed: {error_msg}"
        return ResearchState(**{k: v for k, v in result.items() if v is not None})
