"""LangGraph nodes for FARS workflow."""

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from langgraph.errors import NodeInterrupt

from fars.agents.code_checker_agent import CodeCheckerAgent
from fars.agents.ideation_agent import IdeationAgent
from fars.agents.planning_agent import PlanningAgent
from fars.agents.reviewer_agent import ReviewerAgent
from fars.agents.writing_agent import WritingAgent
from fars.graph.state import ResearchState
from fars.knowledge.painpoint_dict import PainPointDict
from fars.knowledge.vectorstore import VectorStore
from fars.tools.novelty_checker import NoveltyChecker
from fars.tools.result_parser import ResultParser


def _ensure_idea_proposal(idea: Any) -> Any:
    """Reconstruct IdeaProposal from dict if needed (e.g. after checkpoint reload)."""
    if idea is None or not isinstance(idea, dict):
        return idea
    # Only reconstruct if it looks like a serialized IdeaProposal
    if "title" not in idea:
        return idea
    from fars.models import IdeaProposal, PainPointCategory
    try:
        category_val = idea.get("painpoint_category", "model")
        try:
            category = PainPointCategory(category_val)
        except ValueError:
            category = PainPointCategory.MODEL
        return IdeaProposal(
            id=idea.get("id", "unknown"),
            title=idea.get("title", ""),
            painpoint=idea.get("painpoint", ""),
            painpoint_category=category,
            transferred_method=idea.get("transferred_method", ""),
            source_domain=idea.get("source_domain", ""),
            hypothesis=idea.get("hypothesis", ""),
            expected_gain=idea.get("expected_gain", ""),
            key_components=idea.get("key_components", []),
        )
    except Exception:
        return idea

logger = logging.getLogger(__name__)


# Global instances (initialized lazily)
_painpoint_dict: PainPointDict | None = None
_vector_store: VectorStore | None = None
_ideation_agent: IdeationAgent | None = None
_reviewer_agent: ReviewerAgent | None = None
_code_checker_agent: CodeCheckerAgent | None = None
_novelty_checker: NoveltyChecker | None = None
_planning_agent: PlanningAgent | None = None
_writing_agent: WritingAgent | None = None
_result_parser: ResultParser | None = None


def get_painpoint_dict() -> PainPointDict:
    global _painpoint_dict
    if _painpoint_dict is None:
        _painpoint_dict = PainPointDict()
    return _painpoint_dict


def get_vector_store() -> VectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
    return _vector_store


def get_ideation_agent() -> IdeationAgent:
    global _ideation_agent
    if _ideation_agent is None:
        _ideation_agent = IdeationAgent()
    return _ideation_agent


def get_reviewer_agent() -> ReviewerAgent:
    global _reviewer_agent
    if _reviewer_agent is None:
        _reviewer_agent = ReviewerAgent()
    return _reviewer_agent


def get_code_checker_agent() -> CodeCheckerAgent:
    global _code_checker_agent
    if _code_checker_agent is None:
        _code_checker_agent = CodeCheckerAgent()
    return _code_checker_agent


def get_novelty_checker() -> NoveltyChecker:
    global _novelty_checker
    if _novelty_checker is None:
        _novelty_checker = NoveltyChecker()
    return _novelty_checker


def get_planning_agent() -> PlanningAgent:
    global _planning_agent
    if _planning_agent is None:
        _planning_agent = PlanningAgent()
    return _planning_agent


def get_writing_agent() -> WritingAgent:
    global _writing_agent
    if _writing_agent is None:
        _writing_agent = WritingAgent()
    return _writing_agent


def get_result_parser() -> ResultParser:
    global _result_parser
    if _result_parser is None:
        _result_parser = ResultParser()
    return _result_parser


def select_painpoint(state: ResearchState) -> dict[str, Any]:
    """
    Select a pain point to address.
    
    Selects from pain points not yet tried, weighted by severity.
    """
    logger.info("Selecting pain point...")
    
    painpoint_dict = get_painpoint_dict()
    tried_ids = state.get("painpoints_tried", [])
    
    # Get available painpoints
    all_painpoints = painpoint_dict.get_all()
    available = [pp for pp in all_painpoints if pp.id not in tried_ids]
    
    if not available:
        # Reset if we've tried all
        logger.info("All painpoints tried, resetting...")
        available = all_painpoints
    
    # Select weighted by severity
    import random
    weights = [pp.severity for pp in available]
    total = sum(weights)
    weights = [w / total for w in weights]
    
    selected = random.choices(available, weights=weights, k=1)[0]
    
    log_msg = f"[{datetime.now().isoformat()}] Selected painpoint: {selected.description[:50]}..."
    logger.info(log_msg)
    
    return {
        "painpoint": selected,
        "painpoints_tried": [selected.id],
        "logs": [log_msg],
    }


def retrieve_papers(state: ResearchState) -> dict[str, Any]:
    """
    Retrieve relevant papers from vector store.
    """
    logger.info("Retrieving relevant papers...")
    
    painpoint = state.get("painpoint")
    if not painpoint:
        return {"retrieved_papers": [], "logs": ["No painpoint selected"]}
    
    vector_store = get_vector_store()
    
    # Build query from painpoint
    query = f"{painpoint.description} building extraction"
    
    # Retrieve papers
    papers = vector_store.hybrid_search(query, top_k=5)
    
    log_msg = f"[{datetime.now().isoformat()}] Retrieved {len(papers)} papers"
    logger.info(log_msg)
    
    return {
        "retrieved_papers": papers,
        "logs": [log_msg],
    }


def generate_idea(state: ResearchState) -> dict[str, Any]:
    """
    Generate a research idea using the Ideation Agent.
    """
    logger.info("Generating research idea...")
    
    painpoint = state.get("painpoint")
    papers = state.get("retrieved_papers", [])
    
    if not painpoint:
        return {
            "error_message": "No painpoint available for idea generation",
            "logs": ["Error: No painpoint for idea generation"],
        }
    
    ideation_agent = get_ideation_agent()
    
    result = ideation_agent.run({
        "painpoint": painpoint,
        "domain_papers": papers,
    })
    
    idea = result["idea"]
    
    log_msg = f"[{datetime.now().isoformat()}] Generated idea: {idea.title}"
    logger.info(log_msg)
    
    return {
        "current_idea": idea,
        "idea_proposals": [idea],
        "logs": [log_msg],
    }


def check_novelty(state: ResearchState) -> dict[str, Any]:
    """
    Check novelty of the current idea.
    """
    logger.info("Checking idea novelty...")
    
    idea = state.get("current_idea")
    if not idea:
        return {
            "novelty_result": None,
            "logs": ["Error: No idea to check novelty"],
        }
    
    novelty_checker = get_novelty_checker()
    result = novelty_checker.check_novelty(idea)
    
    log_msg = f"[{datetime.now().isoformat()}] Novelty check: score={result['novelty_score']:.2f}, novel={result['is_novel']}"
    logger.info(log_msg)
    
    return {
        "novelty_result": result,
        "logs": [log_msg],
    }


def review_idea(state: ResearchState) -> dict[str, Any]:
    """
    Review the current idea using the Reviewer Agent.
    """
    logger.info("Reviewing idea...")
    
    idea = state.get("current_idea")
    novelty_result = state.get("novelty_result", {})
    
    if not idea:
        return {
            "review_result": None,
            "logs": ["Error: No idea to review"],
        }
    
    reviewer_agent = get_reviewer_agent()
    
    # Use similar papers from novelty check as related work
    related_work = novelty_result.get("local_similar_papers", [])
    
    result = reviewer_agent.run({
        "idea": idea,
        "related_work": related_work,
    })
    
    review = result["review"]
    
    log_msg = (
        f"[{datetime.now().isoformat()}] Review complete: "
        f"score={review.overall_score:.2f}, decision={review.decision.value}"
    )
    logger.info(log_msg)
    
    return {
        "review_result": review,
        "logs": [log_msg],
    }


def check_code_feasibility(state: ResearchState) -> dict[str, Any]:
    """
    Check code feasibility using the Code Checker Agent.
    """
    logger.info("Checking code feasibility...")
    
    idea = state.get("current_idea")
    if not idea:
        return {
            "code_feasibility": None,
            "logs": ["Error: No idea to check feasibility"],
        }
    
    code_checker = get_code_checker_agent()
    
    result = code_checker.run({"idea": idea})
    feasibility = result["feasibility"]
    
    log_msg = (
        f"[{datetime.now().isoformat()}] Feasibility check: "
        f"feasible={feasibility.is_feasible}, complexity={feasibility.estimated_complexity}"
    )
    logger.info(log_msg)
    
    return {
        "code_feasibility": feasibility,
        "logs": [log_msg],
    }


def decide_next_action(state: ResearchState) -> dict[str, Any]:
    """
    Decide whether to continue iterating or finish.
    """
    logger.info("Deciding next action...")
    
    iteration = state.get("iteration", 0) + 1
    max_iterations = state.get("max_iterations", 10)
    score_threshold = state.get("score_threshold", 4.0)
    
    review = state.get("review_result")
    feasibility = state.get("code_feasibility")
    idea = state.get("current_idea")
    
    # Check if we should accept this idea
    should_accept = False
    if review and feasibility:
        should_accept = (
            review.overall_score >= score_threshold
            and feasibility.is_feasible
        )
    
    # Check if we've exceeded max iterations
    force_stop = iteration >= max_iterations
    
    if should_accept or force_stop:
        should_continue = False
        log_msg = f"[{datetime.now().isoformat()}] Stopping: accept={should_accept}, force_stop={force_stop}"
        
        # Set final results
        final_update = {
            "should_continue": False,
            "final_idea": idea,
            "final_review": review,
            "final_feasibility": feasibility,
            "iteration": iteration,
            "logs": [log_msg],
        }
    else:
        log_msg = f"[{datetime.now().isoformat()}] Continuing: iteration={iteration}, score={review.overall_score if review else 'N/A'}"
        final_update = {
            "should_continue": True,
            "iteration": iteration,
            "logs": [log_msg],
        }
    
    logger.info(log_msg)
    return final_update


def generate_proposal(state: ResearchState) -> dict[str, Any]:
    """
    Generate research proposal document.
    """
    from fars.output.proposal_gen import ProposalGenerator
    
    logger.info("Generating research proposal...")
    
    idea = state.get("final_idea")
    review = state.get("final_review")
    feasibility = state.get("final_feasibility")
    papers = state.get("retrieved_papers", [])
    
    if not idea:
        return {
            "proposal_markdown": "# Error\nNo final idea available.",
            "logs": ["Error: No final idea for proposal generation"],
        }
    
    generator = ProposalGenerator()
    proposal = generator.generate(
        idea=idea,
        review=review,
        feasibility=feasibility,
        retrieved_papers=papers,
    )
    
    log_msg = f"[{datetime.now().isoformat()}] Generated proposal: {len(proposal)} chars"
    logger.info(log_msg)
    
    return {
        "proposal_markdown": proposal,
        "logs": [log_msg],
    }


def generate_code_scaffold(state: ResearchState) -> dict[str, Any]:
    """
    Generate code scaffold for the idea.
    """
    from fars.output.code_scaffold import CodeScaffoldGenerator
    
    logger.info("Generating code scaffold...")
    
    idea = state.get("final_idea")
    feasibility = state.get("final_feasibility")
    
    if not idea:
        return {
            "code_scaffold": "# Error: No final idea available",
            "logs": ["Error: No final idea for code scaffold"],
        }
    
    generator = CodeScaffoldGenerator()
    scaffold = generator.generate(idea=idea, feasibility=feasibility)
    
    # Generate experiment config
    from fars.models import ExperimentConfig
    
    config = ExperimentConfig(
        experiment_id=f"{datetime.now().strftime('%Y%m%d')}_{idea.id}",
        idea=idea,
        review=state.get("final_review"),
        code_feasibility=feasibility,
        architecture=f"{idea.transferred_method} + U-Net",
        backbone="ResNet50",
        pretrained="ImageNet",
    )
    
    log_msg = f"[{datetime.now().isoformat()}] Generated code scaffold: {len(scaffold)} chars"
    logger.info(log_msg)
    
    return {
        "code_scaffold": scaffold,
        "experiment_config": config.to_dict(),
        "logs": [log_msg],
    }


# ============================================================
# New nodes for extended pipeline
# ============================================================


def finalize_idea(state: ResearchState) -> dict[str, Any]:
    """
    Confirm the final idea after iteration loop completes.
    
    Sets final_idea if not already set by decide_next_action.
    """
    logger.info("Finalizing idea...")
    
    idea = state.get("final_idea") or state.get("current_idea")
    review = state.get("final_review") or state.get("review_result")
    feasibility = state.get("final_feasibility") or state.get("code_feasibility")
    
    if not idea:
        return {
            "error_message": "No idea available to finalize",
            "logs": [f"[{datetime.now().isoformat()}] Error: No idea to finalize"],
        }
    
    log_msg = f"[{datetime.now().isoformat()}] Finalized idea: {idea.title}"
    logger.info(log_msg)
    
    return {
        "final_idea": idea,
        "final_review": review,
        "final_feasibility": feasibility,
        "logs": [log_msg],
    }


def plan_experiment(state: ResearchState) -> dict[str, Any]:
    """
    Generate experiment plan using Planning Agent.
    
    Enhanced to:
    - Pass richer context (review + feasibility) to agent
    - Save Markdown plan to state
    - Auto-generate result template based on plan
    """
    logger.info("Planning experiment...")
    
    idea = state.get("final_idea")
    review = state.get("final_review")
    feasibility = state.get("final_feasibility")
    constraints = state.get("remote_sensing_constraints", {})
    
    if not idea:
        return {
            "error_message": "No final idea for experiment planning",
            "logs": [f"[{datetime.now().isoformat()}] Error: No idea for planning"],
        }
    
    planning_agent = get_planning_agent()
    
    result = planning_agent.run({
        "idea": idea,
        "review": review,
        "feasibility": feasibility,
        "constraints": constraints,
    })
    
    plan = result["plan"]
    experiment_type = result["experiment_type"]
    
    # Generate result template based on the plan (with idea for richer context)
    result_template = planning_agent.generate_result_template(plan, idea=idea)
    
    log_msg = (
        f"[{datetime.now().isoformat()}] Generated experiment plan: "
        f"{plan.plan_id}, type={experiment_type}, "
        f"baselines={plan.baselines}, metrics={[m.get('name') if isinstance(m, dict) else m for m in plan.metrics]}"
    )
    logger.info(log_msg)
    
    return {
        "experiment_plan": plan.to_dict(),
        "experiment_plan_markdown": plan.markdown_plan,
        "experiment_type": experiment_type,
        "experiment_result_template": result_template,
        "logs": [log_msg],
    }


def generate_scaffold(state: ResearchState) -> dict[str, Any]:
    """
    Generate experiment code scaffold based on the experiment plan.
    """
    from fars.output.code_scaffold import CodeScaffoldGenerator
    
    logger.info("Generating experiment scaffold...")
    
    idea = state.get("final_idea")
    feasibility = state.get("final_feasibility")
    plan = state.get("experiment_plan", {})
    
    if not idea:
        return {
            "experiment_scaffold": None,
            "logs": [f"[{datetime.now().isoformat()}] Error: No idea for scaffold"],
        }
    
    generator = CodeScaffoldGenerator()
    scaffold_code = generator.generate(idea=idea, feasibility=feasibility)
    
    # Build scaffold info dict
    scaffold_info = {
        "code": scaffold_code,
        "plan_id": plan.get("plan_id", "unknown") if isinstance(plan, dict) else "unknown",
        "datasets": plan.get("datasets", []) if isinstance(plan, dict) else [],
        "baselines": plan.get("baselines", []) if isinstance(plan, dict) else [],
    }
    
    log_msg = f"[{datetime.now().isoformat()}] Generated experiment scaffold: {len(scaffold_code)} chars"
    logger.info(log_msg)
    
    return {
        "experiment_scaffold": scaffold_info,
        "code_scaffold": scaffold_code,
        "logs": [log_msg],
    }


def wait_for_user(state: ResearchState) -> dict[str, Any]:
    """
    Pause workflow and wait for user to complete experiments.
    
    Uses LangGraph's NodeInterrupt to pause execution.
    The user should upload results and call `fars resume`.
    """
    logger.info("Waiting for user to complete experiments...")
    
    if state.get("user_experiment_completed"):
        log_msg = f"[{datetime.now().isoformat()}] User experiment already completed"
        logger.info(log_msg)
        return {
            "waiting_for_user": False,
            "logs": [log_msg],
        }
    
    # Save checkpoint before pausing
    from fars.pipeline.checkpoint_manager import CheckpointManager
    
    checkpoint_mgr = CheckpointManager()
    checkpoint_id = f"wait_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    checkpoint_mgr.save(dict(state), checkpoint_id)
    
    log_msg = (
        f"[{datetime.now().isoformat()}] Workflow paused. "
        f"Checkpoint saved: {checkpoint_id}. "
        f"Please complete experiments and run: fars upload-results <path> && fars resume"
    )
    logger.info(log_msg)
    
    raise NodeInterrupt(
        f"Workflow paused - waiting for user experiments.\n"
        f"Checkpoint: {checkpoint_id}\n"
        f"Upload results with: fars upload-results ./results.json\n"
        f"Resume with: fars resume"
    )


def parse_results(state: ResearchState) -> dict[str, Any]:
    """
    Parse user-uploaded experiment results.
    """
    logger.info("Parsing experiment results...")
    
    results_path = state.get("user_results_path", "")
    
    if not results_path:
        return {
            "parsed_results": None,
            "logs": [f"[{datetime.now().isoformat()}] Error: No results path provided"],
        }
    
    parser = get_result_parser()
    
    try:
        result = parser.parse_json(Path(results_path))
    except (FileNotFoundError, ValueError) as e:
        return {
            "parsed_results": None,
            "error_message": f"Failed to parse results: {e}",
            "logs": [f"[{datetime.now().isoformat()}] Error parsing results: {e}"],
        }
    
    # Extract visualization elements
    viz_elements = []
    for fig_name, fig_desc in result.visualization_descriptions.items():
        viz_elements.append({
            "name": fig_name,
            "description": fig_desc,
        })
    
    log_msg = (
        f"[{datetime.now().isoformat()}] Parsed results: "
        f"successful={result.is_successful}, "
        f"methods={len(result.metrics)}"
    )
    logger.info(log_msg)
    
    return {
        "parsed_results": result.to_dict(),
        "visualization_elements": viz_elements,
        "logs": [log_msg],
    }


def generate_sections(state: ResearchState) -> dict[str, Any]:
    """
    Generate paper sections using Writing Agent.
    """
    logger.info("Generating paper sections...")
    
    idea = _ensure_idea_proposal(state.get("final_idea"))
    plan = state.get("experiment_plan")
    results = state.get("parsed_results")
    papers = state.get("retrieved_papers", [])
    writing_iteration = state.get("writing_iteration", 0)
    
    if not idea:
        return {
            "paper_sections": {},
            "logs": [f"[{datetime.now().isoformat()}] Error: No idea for paper writing"],
        }
    
    writing_agent = get_writing_agent()
    
    # Build ExperimentResult if we have parsed results
    experiment_result = None
    if results:
        from fars.models import ExperimentResult
        experiment_result = ExperimentResult(
            result_id=results.get("result_id", "unknown"),
            plan_id=results.get("plan_id", "unknown"),
            metrics=results.get("metrics", {}),
            ablation_results=results.get("ablation_results", {}),
            best_epoch=results.get("best_epoch", 0),
            is_successful=results.get("is_successful", True),
            visualization_descriptions=results.get("visualization_descriptions", {}),
            figures=results.get("figures", {}),
            failure_analysis=results.get("failure_analysis"),
        )
    
    # Build ExperimentPlan if we have plan
    experiment_plan = None
    if plan and isinstance(plan, dict):
        from fars.models import ExperimentPlan
        experiment_plan = ExperimentPlan(
            plan_id=plan.get("plan_id", "unknown"),
            idea_id=plan.get("idea_id", "unknown"),
            objective=plan.get("objective", ""),
            datasets=plan.get("datasets", []),
            proposed_method=plan.get("proposed_method", ""),
            baselines=plan.get("baselines", []),
            metrics=plan.get("metrics", []),
            implementation_steps=plan.get("implementation_steps", []),
            expected_results=plan.get("expected_results", ""),
        )
    
    # Determine action based on iteration
    if writing_iteration > 0:
        # Polish existing sections
        result = writing_agent.run({
            "action": "polish",
            "sections": state.get("paper_sections", {}),
            "idea": idea,
        })
    else:
        # Generate new sections
        result = writing_agent.run({
            "action": "generate_sections",
            "idea": idea,
            "plan": experiment_plan,
            "results": experiment_result,
            "papers": papers,
        })
    
    sections = result.get("sections", {})
    
    log_msg = (
        f"[{datetime.now().isoformat()}] Generated {len(sections)} paper sections "
        f"(iteration={writing_iteration + 1})"
    )
    logger.info(log_msg)
    
    return {
        "paper_sections": sections,
        "writing_iteration": writing_iteration + 1,
        "logs": [log_msg],
    }


def polish_paper(state: ResearchState) -> dict[str, Any]:
    """
    Integrate and polish the paper into final LaTeX output.
    """
    logger.info("Polishing and integrating paper...")
    
    idea = _ensure_idea_proposal(state.get("final_idea"))
    sections = state.get("paper_sections", {})
    writing_iteration = state.get("writing_iteration", 0)
    
    if not sections:
        return {
            "paper_draft": "",
            "paper_final": "",
            "logs": [f"[{datetime.now().isoformat()}] Error: No sections to polish"],
        }
    
    writing_agent = get_writing_agent()
    
    # Extract figures from parsed results
    parsed_results = state.get("parsed_results")
    figures = None
    if parsed_results and isinstance(parsed_results, dict):
        figures = parsed_results.get("figures", {})
    
    # Integrate sections into full paper
    result = writing_agent.run({
        "action": "integrate",
        "sections": sections,
        "idea": idea,
        "figures": figures,
    })
    
    full_latex = result.get("full_latex", "")
    
    log_msg = (
        f"[{datetime.now().isoformat()}] Paper integrated: "
        f"{len(full_latex)} chars, iteration={writing_iteration}"
    )
    logger.info(log_msg)
    
    return {
        "paper_draft": full_latex,
        "paper_final": full_latex if writing_iteration >= 2 else "",
        "writing_iteration": writing_iteration,
        "logs": [log_msg],
    }


def translate_paper(state: ResearchState) -> dict[str, Any]:
    """
    Translate paper sections to Chinese and integrate into a complete Chinese LaTeX document.
    """
    logger.info("Translating paper to Chinese...")
    
    idea = _ensure_idea_proposal(state.get("final_idea"))
    sections = state.get("paper_sections", {})
    
    if not sections:
        return {
            "paper_cn": "",
            "logs": [f"[{datetime.now().isoformat()}] Error: No sections to translate"],
        }
    
    writing_agent = get_writing_agent()
    
    # Extract figures from parsed results
    parsed_results = state.get("parsed_results")
    figures = None
    if parsed_results and isinstance(parsed_results, dict):
        figures = parsed_results.get("figures", {})
    
    # Translate each section to Chinese
    cn_sections = writing_agent.translate_to_chinese(sections)
    
    # Integrate into a complete Chinese LaTeX document
    full_cn_latex = writing_agent.integrate_chinese_paper(cn_sections, idea, figures=figures)
    
    log_msg = (
        f"[{datetime.now().isoformat()}] Paper translated to Chinese: "
        f"{len(cn_sections)} sections, {len(full_cn_latex)} chars"
    )
    logger.info(log_msg)
    
    return {
        "paper_cn": full_cn_latex,
        "logs": [log_msg],
    }


def evaluate_paper(state: ResearchState) -> dict[str, Any]:
    """
    Evaluate paper quality and determine if additional experiments are needed.
    
    Checks for:
    - Sufficient baseline comparisons
    - Complete ablation studies
    - Statistical significance of results
    - Missing experimental conditions
    """
    logger.info("Evaluating paper quality...")
    
    sections = state.get("paper_sections", {})
    parsed_results = state.get("parsed_results", {})
    plan = state.get("experiment_plan", {})
    idea = state.get("final_idea")
    reflection_iteration = state.get("reflection_iteration", 0)
    
    # Max 2 reflection iterations to prevent infinite loops
    if reflection_iteration >= 2:
        log_msg = f"[{datetime.now().isoformat()}] Max reflection iterations reached, finalizing paper"
        logger.info(log_msg)
        return {
            "needs_additional_experiments": False,
            "paper_evaluation": {"status": "finalized", "reason": "max_iterations"},
            "reflection_iteration": reflection_iteration,
            "logs": [log_msg],
        }
    
    # Use LLM to evaluate paper quality
    writing_agent = get_writing_agent()
    
    evaluation = writing_agent.evaluate_paper_quality(
        sections=sections,
        results=parsed_results,
        plan=plan if isinstance(plan, dict) else {},
        idea=idea,
    )
    
    needs_more = evaluation.get("needs_additional_experiments", False)
    feedback = evaluation.get("feedback", "")
    
    log_msg = (
        f"[{datetime.now().isoformat()}] Paper evaluation: "
        f"needs_more={needs_more}, iteration={reflection_iteration + 1}"
    )
    if needs_more:
        log_msg += f", feedback={feedback[:100]}..."
    logger.info(log_msg)
    
    return {
        "paper_evaluation": evaluation,
        "needs_additional_experiments": needs_more,
        "reflection_feedback": feedback,
        "reflection_iteration": reflection_iteration + 1,
        "logs": [log_msg],
    }


def plan_additional_experiments(state: ResearchState) -> dict[str, Any]:
    """
    Plan additional experiments based on paper evaluation feedback.
    
    Generates supplementary experiment plan to address:
    - Missing baselines
    - Incomplete ablation studies
    - Additional dataset evaluations
    """
    logger.info("Planning additional experiments...")
    
    idea = state.get("final_idea")
    feedback = state.get("reflection_feedback", "")
    existing_plan = state.get("experiment_plan", {})
    existing_results = state.get("parsed_results", {})
    
    if not feedback:
        return {
            "additional_experiment_plan": None,
            "logs": [f"[{datetime.now().isoformat()}] No feedback for additional experiments"],
        }
    
    planning_agent = get_planning_agent()
    
    # Generate supplementary experiment plan
    additional_plan = planning_agent.plan_additional_experiments(
        idea=idea,
        feedback=feedback,
        existing_plan=existing_plan if isinstance(existing_plan, dict) else {},
        existing_results=existing_results if isinstance(existing_results, dict) else {},
    )
    
    # Update result template with additional experiments
    if additional_plan:
        result_template = planning_agent.generate_result_template(
            additional_plan, 
            idea=idea,
            is_supplementary=True,
        )
    else:
        result_template = ""
    
    log_msg = (
        f"[{datetime.now().isoformat()}] Generated additional experiment plan: "
        f"{additional_plan.get('plan_id', 'unknown') if additional_plan else 'none'}"
    )
    logger.info(log_msg)
    
    return {
        "additional_experiment_plan": additional_plan,
        "experiment_result_template": result_template,
        "waiting_for_user": True,
        "user_experiment_completed": False,
        "logs": [log_msg],
    }
