"""LangGraph nodes for IdeaSpark workflow."""

import json
import logging
import threading
import time
from datetime import datetime
from functools import wraps
from typing import Any


from ideaspark.agents.code_checker_agent import CodeCheckerAgent
from ideaspark.agents.ideation_agent import IdeationAgent
from ideaspark.agents.planning_agent import PlanningAgent
from ideaspark.agents.reviewer_agent import ReviewerAgent
from ideaspark.application.state_codec import restore_idea_proposal
from ideaspark.config.settings import get_settings
from ideaspark.graph.state import ResearchState
from ideaspark.knowledge.painpoint_dict import PainPointDict
from ideaspark.knowledge.vectorstore import VectorStore


# Alias for backward compatibility within this module
_ensure_idea_proposal = restore_idea_proposal

logger = logging.getLogger(__name__)


# ============================================================
# P0: Timing & Observability — node-level elapsed_ms tracing
# ============================================================

def _append_timing_trace(event: dict) -> None:
    """Append a timing event to timing_trace.jsonl in the experiments dir.

    P2-10: 执行在后台线程中，不阻塞节点返回。
    """
    settings = get_settings()
    if not settings.timing_trace_enabled:
        return

    def _write():
        try:
            trace_dir = settings.experiments_dir
            trace_dir.mkdir(parents=True, exist_ok=True)
            trace_path = trace_dir / "timing_trace.jsonl"
            with open(trace_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        except Exception as e:
            logger.debug(f"Failed to write timing trace: {e}")

    threading.Thread(target=_write, daemon=True).start()


def _timed_node(func):
    """Decorator that wraps a LangGraph node to emit start/end/elapsed_ms logs and timing_trace."""
    @wraps(func)
    def wrapper(state: ResearchState) -> dict[str, Any]:
        settings = get_settings()
        node_name = func.__name__
        start_ts = time.perf_counter()
        start_iso = datetime.now().isoformat()
        logger.info(f"[TIMING] {node_name} start at {start_iso}")

        try:
            result = func(state)
            elapsed_ms = round((time.perf_counter() - start_ts) * 1000, 1)
            end_iso = datetime.now().isoformat()
            logger.info(f"[TIMING] {node_name} end at {end_iso}, elapsed={elapsed_ms}ms")

            if settings.timing_trace_enabled:
                _append_timing_trace({
                    "node": node_name,
                    "start": start_iso,
                    "end": end_iso,
                    "elapsed_ms": elapsed_ms,
                    "status": "ok",
                })

            # Inject elapsed_ms into logs if result has logs
            if isinstance(result, dict) and "logs" in result:
                result["logs"] = [
                    f"[TIMING] {node_name}: {elapsed_ms}ms"
                ] + result["logs"]
            return result
        except Exception as e:
            elapsed_ms = round((time.perf_counter() - start_ts) * 1000, 1)
            end_iso = datetime.now().isoformat()
            logger.error(f"[TIMING] {node_name} FAILED after {elapsed_ms}ms: {e}")
            if settings.timing_trace_enabled:
                _append_timing_trace({
                    "node": node_name,
                    "start": start_iso,
                    "end": end_iso,
                    "elapsed_ms": elapsed_ms,
                    "status": "error",
                    "error": str(e),
                })
            raise

    return wrapper


# Global instances (initialized lazily)
_painpoint_dict: PainPointDict | None = None
_vector_store: VectorStore | None = None
_ideation_agent: IdeationAgent | None = None
_reviewer_agent: ReviewerAgent | None = None
_planning_agent: PlanningAgent | None = None
_code_checker_agent: CodeCheckerAgent | None = None


def get_painpoint_dict() -> PainPointDict:
    global _painpoint_dict
    if _painpoint_dict is None:
        try:
            from ideaspark.llm.deepseek import DeepSeekClient
            llm = DeepSeekClient()
        except Exception as e:
            logger.warning(f"LLM client init failed for PainPointDict, AI generation disabled: {e}")
            llm = None
        _painpoint_dict = PainPointDict(discipline_id="remote_sensing", llm=llm)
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


def get_planning_agent() -> PlanningAgent:
    global _planning_agent
    if _planning_agent is None:
        _planning_agent = PlanningAgent()
    return _planning_agent


def get_code_checker_agent() -> CodeCheckerAgent:
    global _code_checker_agent
    if _code_checker_agent is None:
        _code_checker_agent = CodeCheckerAgent()
    return _code_checker_agent


@_timed_node
def select_painpoint(state: ResearchState) -> dict[str, Any]:
    """选择研究痛点 - 基于语义相似度匹配"""
    try:
        import random
        import numpy as np

        research_domain = state.get("research_domain", "")
        painpoint_dict = get_painpoint_dict()
        tried_ids = state.get("painpoints_tried", [])

        # 双重知识源：尝试 AI 动态生成研究方向特定的痛点
        ai_painpoints = []
        if research_domain and not tried_ids:
            # 仅在首次选择时生成（避免重复调用 LLM）
            try:
                ai_painpoints = painpoint_dict.generate_for_direction(research_domain)
                if ai_painpoints:
                    logger.info(f"AI 生成了 {len(ai_painpoints)} 个研究方向特定痛点")
            except Exception as e:
                logger.warning(f"AI 痛点生成失败: {e}")

        # 获取未尝试过的痛点
        all_painpoints = painpoint_dict.get_all()
        available = [pp for pp in all_painpoints if pp.id not in tried_ids]

        # AI 生成成功后，优先从 AI 痛点中选择
        ai_ids = [pp.id for pp in ai_painpoints] if ai_painpoints else []
        if ai_ids:
            ai_available = [pp for pp in available if pp.id in ai_ids or pp.id.startswith("pp_ai_")]
            if ai_available:
                available = ai_available  # 优先使用 AI 痛点

        if not available:
            available = all_painpoints  # 全部尝试过则重置

        # 防御性检查：如果 available 仍为空，说明没有可用痛点
        if not available:
            log_msg = f"[{datetime.now().isoformat()}] 错误: 没有可用的痛点数据"
            logger.error(log_msg)
            return {
                "painpoint": None,
                "painpoints_tried": tried_ids,
                "logs": [log_msg],
                "error_message": "没有可用的痛点数据，请检查 painpoint_dict 配置",
            }

        if research_domain and len(available) > 1:
            # 语义相似度匹配
            from ideaspark.knowledge.vectorstore import get_embedding_model

            model = get_embedding_model()
            domain_emb = model.encode(research_domain, normalize_embeddings=True)

            # P0-3: 批量编码所有痛点文本，替代逐条 encode
            pp_texts = [f"{pp.description} {' '.join(pp.keywords)}" for pp in available]
            pp_embs = model.encode(pp_texts, normalize_embeddings=True, batch_size=64)
            scores = [max(0.01, float(np.dot(domain_emb, e))) * pp.severity
                      for e, pp in zip(pp_embs, available)]

            # 取 Top-3 后加权随机选择
            n_top = min(3, len(available))
            top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n_top]
            top_pps = [available[i] for i in top_indices]
            top_weights = [scores[i] for i in top_indices]

            selected = random.choices(top_pps, weights=top_weights, k=1)[0]

            log_msg = f"[{datetime.now().isoformat()}] 语义匹配痛点选择: domain='{research_domain}', top3={[(available[i].id, f'{scores[i]:.3f}') for i in top_indices]}, selected={selected.id}"
            logger.info(f"语义匹配痛点选择: domain='{research_domain}', top3={[(available[i].id, f'{scores[i]:.3f}') for i in top_indices]}, selected={selected.id}")
        else:
            # 无研究方向时保留加权随机
            weights = [pp.severity for pp in available]
            total = sum(weights)
            # 防御性检查：处理 total == 0 的情况（所有 severity 为 0）
            if total == 0:
                weights = [1.0 / len(available)] * len(available)  # 均匀权重
            else:
                weights = [w / total for w in weights]
            selected = random.choices(available, weights=weights, k=1)[0]
            log_msg = f"[{datetime.now().isoformat()}] 加权随机痛点选择: selected={selected.id}"
            logger.info(f"加权随机痛点选择: selected={selected.id}")

        # 更新已尝试列表
        tried = list(tried_ids) + [selected.id]

        # M6: 从学科配置填充 domain_constraints，供 plan_experiment 使用
        domain_constraints: dict[str, Any] = {}
        try:
            from ideaspark.config.disciplines import get_discipline
            discipline = get_discipline(painpoint_dict.discipline_id)
            if discipline.domain_constraints:
                domain_constraints["领域约束"] = discipline.domain_constraints
            if discipline.evaluation_focus:
                domain_constraints["评估重点"] = discipline.evaluation_focus
        except Exception as e:
            logger.warning(f"加载 domain_constraints 失败: {e}")

        # Increment iteration counter on each new painpoint selection
        current_iteration = state.get("iteration", 0) + 1

        # P0-2: 重置验证子域（每个新痛点/新想法独立计数）
        settings = get_settings()

        return {
            "painpoint": selected,
            "painpoints_tried": tried,
            "iteration": current_iteration,
            "domain_constraints": domain_constraints,
            # —— 重置检索预算（每个新痛点独立的构思阶段预算）——
            "search_budget": settings.ideation_search_budget,
            # —— 重置验证子域（每个新痛点/新想法独立计数）——
            "verification_round": 0,
            "verification_search_budget": settings.verification_search_budget,
            "verification_history": [],
            "claims": [],
            "claim_verdicts": [],
            "verification_result": None,
            "verification_decision_action": "",
            "screening_result": None,
            "fast_verify_result": None,
            "audit_result": None,
            "logs": [log_msg],
        }
    except Exception as e:
        logger.error(f"节点 [select_painpoint] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [select_painpoint] 执行错误: {str(e)}"
        return {
            "logs": [error_msg],
            "error_message": str(e),
        }



@_timed_node
def retrieve_papers(state: ResearchState) -> dict[str, Any]:
    """Dynamic retrieval: delegates to RetrievalFacade (D1 — sole retrieval entry).

    Reads: painpoint, research_domain, retrieve_top_k, search_budget
    Writes: retrieved_papers, retrieval_action, retrieval_scores, search_budget, search_strategy
    On degradation: guarantees retrieved_papers=[], retrieval_action="SKIPPED"
    """
    try:
        logger.info("Retrieving papers (via RetrievalFacade)...")

        painpoint = state.get("painpoint")
        if not painpoint:
            return {
                "retrieved_papers": [],
                "retrieval_action": "SKIPPED",
                "retrieval_scores": [],
                "logs": ["No painpoint selected"],
            }

        settings = get_settings()
        research_domain = state.get("research_domain", "")
        top_k = state.get("retrieve_top_k") or settings.retrieve_top_k
        search_budget = state.get("search_budget", 20)

        query = f"{painpoint.description} {research_domain}".strip()
        keywords = painpoint.keywords if hasattr(painpoint, "keywords") else []

        from ideaspark.retrieval.facade import RetrievalFacade
        facade = RetrievalFacade()
        result = facade.retrieve_for_ideation(
            query=query,
            top_k=top_k,
            use_funnel=settings.funnel_enabled,
            research_domain=research_domain,
            search_budget=search_budget,
            keywords=keywords,
        )

        return {
            "retrieved_papers": result["papers"],
            "retrieval_action": "CORRECT" if result["papers"] else "SKIPPED",
            "retrieval_scores": [],
            "search_budget": result["budget_remaining"],
            "search_strategy": result["strategy"],
            "logs": [
                f"[{datetime.now().isoformat()}] Retrieved {len(result['papers'])} papers "
                f"(strategy={result['strategy']}, budget_remaining={result['budget_remaining']})"
            ],
        }

    except Exception as e:
        logger.error(f"节点 [retrieve_papers] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [retrieve_papers] 执行错误: {str(e)}"
        return {
            "retrieved_papers": [],
            "retrieval_action": "SKIPPED",
            "retrieval_scores": [],
            "logs": [error_msg],
            "error_message": str(e),
        }


@_timed_node
def generate_idea(state: ResearchState) -> dict[str, Any]:
    """
    Generate multiple candidate research ideas and rank them.
    
    Enhanced with:
    - Multi-candidate generation (3 ideas per iteration)
    - History-aware prompt injection to avoid repeating failed ideas
    - Quick ranking via ReviewerAgent batch review
    """
    try:
        logger.info("Generating research ideas (multi-candidate mode)...")
        
        painpoint = state.get("painpoint")
        papers = state.get("retrieved_papers", [])
        
        if not painpoint:
            return {
                "error_message": "No painpoint available for idea generation",
                "logs": ["Error: No painpoint for idea generation"],
            }
        
        ideation_agent = get_ideation_agent()
        
        # 动态更新研究方向
        research_domain = state.get("research_domain", "")
        if research_domain:
            ideation_agent.update_research_domain(research_domain)
        
        # 双重知识源：尝试 AI 动态生成研究方向特定的技术迁移模式
        if research_domain:
            try:
                from ideaspark.tools.tech_transfer import TechTransferLibrary
                tech_library = ideation_agent.tech_library
                if not hasattr(tech_library, '_ai_patterns_by_domain'):
                    tech_library._ai_patterns_by_domain = {}
                if research_domain not in tech_library._ai_patterns_by_domain:
                    from ideaspark.llm.deepseek import DeepSeekClient
                    llm = DeepSeekClient()
                    ai_patterns = tech_library.generate_patterns_for_direction(research_domain, llm)
                    tech_library._ai_patterns_by_domain[research_domain] = True
                    if ai_patterns:
                        logger.info(f"AI 生成了 {len(ai_patterns)} 个技术迁移模式")
            except Exception as e:
                logger.warning(f"AI 技术迁移模式生成失败: {e}")
        
        # --- Task 7: Inject iteration history into prompt context ---
        iteration_history = state.get("iteration_history", [])
        if iteration_history:
            history_summary = "\n".join(
                f"- [{h.get('painpoint_id', '?')}] {h.get('idea_title', '?')} "
                f"(score={h.get('score', '?')}, reason={h.get('reason', '?')})"
                for h in iteration_history[-5:]  # Last 5 iterations
            )
            # Temporarily inject history into agent memory for context
            ideation_agent.clear_memory()
            from ideaspark.llm.base import Message
            ideation_agent.memory.append(Message(
                role="user",
                content=f"以下方向已尝试过且未达标，请避免重复：\n{history_summary}"
            ))
            ideation_agent.memory.append(Message(
                role="assistant",
                content="明白，我会避免这些已尝试的方向，探索全新的技术迁移思路。"
            ))
        
        # --- Task 1: Multi-candidate generation (batch mode) ---
        candidate_count = get_settings().candidate_count
        candidates = ideation_agent.generate_ideas_batch(
            painpoint=painpoint,
            domain_papers=papers,
            count=candidate_count,
        )
        
        if not candidates:
            return {
                "error_message": "Failed to generate any candidate ideas",
                "logs": [f"[{datetime.now().isoformat()}] Error: No candidates generated"],
            }
        
        # --- Task 1: Quick ranking via batch review (single LLM call) ---
        reviewer_agent = get_reviewer_agent()
        if research_domain:
            reviewer_agent.update_research_domain(research_domain)
        
        reviews = reviewer_agent.review_batch_once(candidates)
        
        # Select the best candidate
        best_idea, best_review = reviewer_agent.get_best_idea(candidates, reviews)
        
        # Store all candidates and reviews for transparency
        candidate_data = []
        candidate_review_data = []
        for idea, review in zip(candidates, reviews):
            candidate_data.append(idea.to_dict())
            candidate_review_data.append(review.to_dict())
        
        log_msg = (
            f"[{datetime.now().isoformat()}] Generated {len(candidates)} candidates, "
            f"best: {best_idea.title} (score={best_review.overall_score:.2f})"
        )
        logger.info(log_msg)

        # NOTE: Ideas are NO LONGER auto-ingested into research memory here.
        # Blindly ingesting every generated idea created an echo chamber — the
        # system grew more confident about its own unvetted output. Ideas now
        # enter memory only on positive user feedback (see FeedbackStore), so
        # memory reflects vetted ideas. Negative feedback records a failure case.

        # P0-1: 合并 Agent ReAct 搜到的论文到 retrieved_papers
        collected = ideation_agent.get_collected_papers()
        reviewer_collected = reviewer_agent.get_collected_papers()
        all_collected = collected + reviewer_collected
        
        return {
            "current_idea": best_idea,
            "idea_proposals": [best_idea],
            "candidate_ideas": candidate_data,
            "candidate_reviews": candidate_review_data,
            "retrieved_papers": list(state.get("retrieved_papers", [])) + all_collected,
            "logs": [log_msg],
        }
    except Exception as e:
        logger.error(f"节点 [generate_idea] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [generate_idea] 执行错误: {str(e)}"
        return {
            "logs": [error_msg],
            "error_message": str(e),
        }


# ============================================================
# New nodes for extended pipeline
# ============================================================


@_timed_node
def generate_proposal(state: ResearchState) -> dict[str, Any]:
    """Generate research proposal document."""
    try:
        from ideaspark.output.proposal_gen import ProposalGenerator
        
        logger.info("Generating research proposal...")
        
        idea = state.get("final_idea")
        verification_result = state.get("verification_result")
        papers = state.get("retrieved_papers", [])
        
        if not idea:
            return {
                "proposal_markdown": "# Error\nNo final idea available.",
                "logs": ["Error: No final idea for proposal generation"],
            }
        
        generator = ProposalGenerator()
        claim_verdicts = state.get("claim_verdicts", [])
        # H4: 复用 plan_experiment 存入的真实可行性评估
        from ideaspark.application.state_codec import restore_code_feasibility
        feasibility = restore_code_feasibility(state.get("code_feasibility"))
        proposal = generator.generate(
            idea=idea,
            review=None,
            feasibility=feasibility,
            retrieved_papers=papers,
            verification_result=verification_result,
            claim_verdicts=claim_verdicts,
        )
        
        log_msg = f"[{datetime.now().isoformat()}] Generated proposal: {len(proposal)} chars"
        logger.info(log_msg)
        
        return {
            "proposal_markdown": proposal,
            "logs": [log_msg],
        }
    except Exception as e:
        logger.error(f"节点 [generate_proposal] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [generate_proposal] 执行错误: {str(e)}"
        return {
            "logs": [error_msg],
            "error_message": str(e),
        }


# ============================================================
# New nodes for extended pipeline
# ============================================================


@_timed_node
def finalize_idea(state: ResearchState) -> dict[str, Any]:
    """
    Confirm the final idea after iteration loop completes.
    
    Sets final_idea if not already set by verification_decision.
    """
    try:
        logger.info("Finalizing idea...")

        # H2b: 降级安全 — 可能经由 "give_up" 路由到达此处（未完成验证）。
        # 回退到 current_idea，并用 restore 助手保证类型安全。
        idea = state.get("final_idea") or state.get("current_idea")
        idea = _ensure_idea_proposal(idea)
        verification_result = state.get("verification_result")
        # 未完成完整验证则标记 degraded，供 GUI/输出告警。
        degraded = verification_result is None

        if not idea:
            # H2b: 无任何想法可定稿 — 返回带显式 degraded 标记的最小输出，不崩溃。
            log_msg = f"[{datetime.now().isoformat()}] finalize_idea: 无想法可定稿，输出降级标记"
            logger.warning(log_msg)
            return {
                "final_idea": None,
                "degraded": True,
                "error_message": "No idea available to finalize",
                "logs": [log_msg],
            }

        idea_title = idea.title if hasattr(idea, "title") else "unknown"

        # Generate new version
        import uuid
        new_version_id = f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}_{str(uuid.uuid4())[:8]}"

        # Update version history (P2-8: reducer 模式，只返回新增条目)
        new_version = {
            "version_id": new_version_id,
            "timestamp": datetime.now().isoformat(),
            "description": f"Finalized idea: {idea_title}"
            + (" [DEGRADED — verification incomplete]" if degraded else ""),
            "state_snapshot": {
                "final_idea": idea.to_dict() if hasattr(idea, "to_dict") else idea,
                "verification_result": verification_result,
            }
        }

        log_msg = (
            f"[{datetime.now().isoformat()}] Finalized idea: {idea_title}"
            + (" (DEGRADED: verification incomplete)" if degraded else "")
        )
        logger.info(log_msg)

        return {
            "final_idea": idea,
            "degraded": degraded,
            "version_id": new_version_id,
            "version_history": [new_version],
            "logs": [log_msg],
        }
    except Exception as e:
        logger.error(f"节点 [finalize_idea] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [finalize_idea] 执行错误: {str(e)}"
        return {
            "logs": [error_msg],
            "error_message": str(e),
        }


@_timed_node
def plan_experiment(state: ResearchState) -> dict[str, Any]:
    """
    Generate experiment plan using Planning Agent.
    
    Enhanced to:
    - Pass verification result as context to agent
    - Save Markdown plan to state
    - Auto-generate result template based on plan
    """
    try:
        logger.info("Planning experiment...")
        
        idea = state.get("final_idea")
        verification_result = state.get("verification_result")
        constraints = state.get("domain_constraints", {})
        
        if not idea:
            return {
                "error_message": "No final idea for experiment planning",
                "logs": [f"[{datetime.now().isoformat()}] Error: No idea for planning"],
            }
        
        planning_agent = get_planning_agent()

        # 动态更新研究方向，确保 agent 使用正确的研究方向
        research_domain = state.get("research_domain", "")
        if research_domain:
            planning_agent.update_research_domain(research_domain)

        # H4: 运行 CodeCheckerAgent 评估实现可行性，结果存入 state 供 proposal/scaffold 复用。
        # 失败时降级为 None，不阻断规划。
        feasibility = None
        code_feasibility_dict = None
        try:
            checker_idea = _ensure_idea_proposal(idea)
            checker = get_code_checker_agent()
            check_result = checker.run({
                "idea": checker_idea,
                "technical_approach": getattr(checker_idea, "technical_approach", ""),
            })
            feasibility = check_result.get("feasibility")
            if feasibility is not None and hasattr(feasibility, "to_dict"):
                code_feasibility_dict = feasibility.to_dict()
        except Exception as e:
            logger.warning(f"CodeChecker 可行性评估失败，降级为 None: {e}")
            feasibility = None
            code_feasibility_dict = None

        result = planning_agent.run({
            "idea": idea,
            "review": None,
            "feasibility": feasibility,
            "verification_result": verification_result,
            "constraints": constraints,
        })
        
        plan = result["plan"]
        experiment_type = result["experiment_type"]
        
        # Task 6: Validate plan completeness; repair missing critical fields
        completeness = planning_agent.validate_plan_completeness(plan)
        if not completeness["is_complete"]:
            logger.warning(f"Experiment plan missing fields: {completeness['missing']}, attempting repair")
            plan = planning_agent.repair_plan(plan, completeness["missing"])
            recheck = planning_agent.validate_plan_completeness(plan)
            if not recheck["is_complete"]:
                logger.warning(f"Plan still missing after repair: {recheck['missing']}")
        
        # Generate result template based on the plan (with idea for richer context)
        result_template = planning_agent.generate_result_template(plan, idea=idea)
        
        # Generate new version
        import uuid
        new_version_id = f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}_{str(uuid.uuid4())[:8]}"
        
        # Update version history (P2-8: reducer 模式，只返回新增条目)
        new_version = {
            "version_id": new_version_id,
            "timestamp": datetime.now().isoformat(),
            "description": f"Generated experiment plan: {plan.plan_id}",
            "state_snapshot": {
                "experiment_plan": plan.to_dict(),
                "experiment_type": experiment_type
            }
        }
        
        log_msg = (
            f"[{datetime.now().isoformat()}] Generated experiment plan: "
            f"{plan.plan_id}, type={experiment_type}, "
            f"baselines={plan.baselines}, metrics={[m.get('name') if isinstance(m, dict) else m for m in plan.metrics]}"
        )
        logger.info(log_msg)
        
        # --- Auto-ingest: Store experiment plan to research memory ---
        # P2-10: 后台化，不阻塞节点返回
        try:
            settings = get_settings()
            if settings.memory_auto_ingest:
                def _ingest_plan():
                    try:
                        vs = get_vector_store()
                        idea_title = idea.title if hasattr(idea, "title") else "unknown"
                        vs.add_experiment_plan(plan.to_dict(), idea_title)
                    except Exception as e:
                        logger.debug(f"Memory auto-ingest (experiment plan) failed: {e}")
                threading.Thread(target=_ingest_plan, daemon=True).start()
        except Exception as e:
            logger.debug(f"Memory auto-ingest (experiment plan) dispatch failed: {e}")
        
        return {
            "experiment_plan": plan.to_dict(),
            "experiment_plan_markdown": plan.markdown_plan,
            "experiment_type": experiment_type,
            "experiment_result_template": result_template,
            "code_feasibility": code_feasibility_dict,
            "version_id": new_version_id,
            "version_history": [new_version],
            "logs": [log_msg],
        }
    except Exception as e:
        logger.error(f"节点 [plan_experiment] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [plan_experiment] 执行错误: {str(e)}"
        return {
            "logs": [error_msg],
            "error_message": str(e),
        }


@_timed_node
def generate_scaffold(state: ResearchState) -> dict[str, Any]:
    """
    Generate experiment code scaffold based on the experiment plan.
    Enhanced (Task 5): also generates training script, eval script, and requirements.txt.
    """
    try:
        from ideaspark.output.code_scaffold import CodeScaffoldGenerator
        
        logger.info("Generating experiment scaffold (enhanced)...")
        
        idea = state.get("final_idea")
        verification_result = state.get("verification_result")
        plan = state.get("experiment_plan", {})
        
        if not idea:
            return {
                "experiment_scaffold": None,
                "code_scaffold": "",
                "experiment_config": {},
                "logs": [f"[{datetime.now().isoformat()}] Error: No idea for scaffold"],
            }
        
        # Reconstruct IdeaProposal if needed
        idea = _ensure_idea_proposal(idea)

        # H4: 复用 plan_experiment 存入的真实可行性评估
        from ideaspark.application.state_codec import restore_code_feasibility
        feasibility = restore_code_feasibility(state.get("code_feasibility"))

        generator = CodeScaffoldGenerator()
        scaffold_code = generator.generate(idea=idea, feasibility=feasibility, experiment_plan=plan)

        # Task 5: Generate training script
        train_script = generator.generate_training_script(idea=idea, experiment_plan=plan)

        # Task 5: Generate eval script
        eval_script = generator.generate_eval_script(idea=idea)

        # Task 5: Generate requirements.txt
        requirements_txt = generator.generate_requirements(feasibility=feasibility)
        
        # Build scaffold info dict
        scaffold_info = {
            "code": scaffold_code,
            "train_script": train_script,
            "eval_script": eval_script,
            "requirements_txt": requirements_txt,
            "plan_id": plan.get("plan_id", "unknown") if isinstance(plan, dict) else "unknown",
            "datasets": plan.get("datasets", []) if isinstance(plan, dict) else [],
            "baselines": plan.get("baselines", []) if isinstance(plan, dict) else [],
        }
        
        # Generate experiment config
        from ideaspark.models import ExperimentConfig
        
        training_config = plan.get("training_config", {}) if isinstance(plan, dict) else {}
        
        config = ExperimentConfig(
            experiment_id=f"{datetime.now().strftime('%Y%m%d')}_{idea.id}",
            idea=idea,
            review=None,
            code_feasibility=feasibility,
            architecture=f"{idea.transferred_method}",
            backbone=training_config.get("backbone", ""),
            pretrained=training_config.get("pretrained", ""),
        )
        
        total_chars = len(scaffold_code) + len(train_script) + len(eval_script)
        log_msg = f"[{datetime.now().isoformat()}] Generated scaffold: model={len(scaffold_code)} + train={len(train_script)} + eval={len(eval_script)} chars"
        logger.info(log_msg)
        
        return {
            "experiment_scaffold": scaffold_info,
            "code_scaffold": scaffold_code,
            "experiment_config": config.to_dict(),
            "logs": [log_msg],
        }
    except Exception as e:
        logger.error(f"节点 [generate_scaffold] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [generate_scaffold] 执行错误: {str(e)}"
        return {
            "logs": [error_msg],
            "error_message": str(e),
        }


# ============================================================
# Verification Runtime Nodes (Feature-flagged)
# ============================================================

# Lazy-initialized verification module instances
_claim_extractor = None
_verification_agent = None
_evidence_aligner = None
_confidence_estimator = None
_verification_planner = None
_targeted_refiner = None


def _get_claim_extractor():
    global _claim_extractor
    if _claim_extractor is None:
        from ideaspark.verification.claim_extractor import ClaimExtractor
        _claim_extractor = ClaimExtractor()
    return _claim_extractor


def _get_verification_agent():
    global _verification_agent
    if _verification_agent is None:
        from ideaspark.verification.verification_agent import VerificationAgent
        _verification_agent = VerificationAgent()
    return _verification_agent


def _get_evidence_aligner():
    global _evidence_aligner
    if _evidence_aligner is None:
        from ideaspark.verification.evidence_aligner import EvidenceAligner
        _evidence_aligner = EvidenceAligner()
    return _evidence_aligner


def _get_confidence_estimator():
    global _confidence_estimator
    if _confidence_estimator is None:
        from ideaspark.verification.confidence_estimator import ConfidenceEstimator
        _confidence_estimator = ConfidenceEstimator()
    return _confidence_estimator


def _get_verification_planner():
    global _verification_planner
    if _verification_planner is None:
        from ideaspark.verification.verification_planner import VerificationPlanner
        _verification_planner = VerificationPlanner()
    return _verification_planner


def _get_targeted_refiner():
    global _targeted_refiner
    if _targeted_refiner is None:
        from ideaspark.verification.targeted_refiner import TargetedRefiner
        _targeted_refiner = TargetedRefiner()
    return _targeted_refiner


def reset_verification_runtime() -> None:
    """Reset per-run verification runtime state at the start of a workflow run.

    - Resets the ToolRegistry API-call counter so per-round budget accounting
      starts from a clean baseline (used by verify_claims).
    - Resets the RuntimeGovernor time-budget clock if the planner singleton has
      already been created, so a long-lived process (GUI) doesn't carry elapsed
      time across separate runs.
    """
    try:
        from ideaspark.tools.tool_registry import ToolRegistry
        ToolRegistry.get_instance().reset_api_call_count()
    except Exception as e:
        logger.debug(f"reset_api_call_count failed: {e}")

    if _verification_planner is not None:
        try:
            _verification_planner.governor.reset_clock()
        except Exception as e:
            logger.debug(f"governor.reset_clock failed: {e}")


@_timed_node
def extract_claims(state: ResearchState) -> dict[str, Any]:
    """Extract verifiable claims from the current idea proposal.
    
    This is the entry node of the verification sub-graph.
    Calls ClaimExtractor to decompose the idea into 5-8 testable assertions.
    """
    try:
        logger.info("Extracting verifiable claims from idea...")

        idea = state.get("current_idea")
        if not idea:
            return {
                "error_message": "No idea available for claim extraction",
                "logs": [f"[{datetime.now().isoformat()}] Error: No idea for claim extraction"],
            }

        # Reconstruct IdeaProposal if needed
        idea = _ensure_idea_proposal(idea)

        extractor = _get_claim_extractor()
        claims = extractor.extract_claims(idea)

        # Serialize claims for state storage
        claims_dicts = [c.to_dict() for c in claims]

        log_msg = (
            f"[{datetime.now().isoformat()}] Extracted {len(claims)} verifiable claims "
            f"from idea: {idea.title if hasattr(idea, 'title') else 'unknown'}"
        )
        logger.info(log_msg)

        return {
            "claims": claims_dicts,
            "logs": [log_msg],
        }
    except Exception as e:
        logger.error(f"节点 [extract_claims] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [extract_claims] 执行错误: {str(e)}"
        return {
            "logs": [error_msg],
            "error_message": str(e),
        }


@_timed_node
def verify_claims(state: ResearchState) -> dict[str, Any]:
    """Verify all extracted claims using adversarial search + evidence alignment.
    
    Orchestrates:
    1. VerificationAgent: adversarial search for each claim
    2. EvidenceAligner: align collected evidence
    3. ConfidenceEstimator: compute multi-dimensional confidence
    
    P1-6: Supports incremental re-verification — when dirty_claim_ids is non-empty,
    only verifies dirty/new claims and reuses old verdicts for unchanged claims.
    
    Produces a complete VerificationResult.
    """
    try:
        logger.info("Verifying claims (adversarial verification)...")

        idea = _ensure_idea_proposal(state.get("current_idea"))
        claims_dicts = state.get("claims", [])
        search_budget_total = get_settings().verification_search_budget
        search_budget_used = search_budget_total - state.get("verification_search_budget", search_budget_total)
        # Round is incremented here (the actual verification step), so it advances
        # whether we arrived via extract_claims (refine path) or directly (search path).
        verification_round = state.get("verification_round", 0) + 1
        dirty_claim_ids = state.get("dirty_claim_ids", [])
        old_verdicts_dicts = state.get("claim_verdicts", [])

        if not claims_dicts:
            return {
                "error_message": "No claims to verify",
                "logs": [f"[{datetime.now().isoformat()}] Error: No claims available"],
            }

        # Reconstruct Claim objects
        from ideaspark.models import Claim
        claims = [Claim.from_dict(c) for c in claims_dicts]

        # P0-5: 记录本轮验证前的 API 调用次数，验证后取差值做真实记账
        from ideaspark.tools.tool_registry import ToolRegistry
        registry = ToolRegistry.get_instance()
        calls_before = registry.get_api_call_count()

        # P1-6: 增量重验证 — 只验证 dirty/new claims
        if dirty_claim_ids and old_verdicts_dicts and verification_round > 1:
            dirty_set = set(dirty_claim_ids)
            claims_to_verify = [c for c in claims if c.id in dirty_set]
            # 复用旧 verdict：不在 dirty 集合中且 status=supported/confidence>=0.7
            from ideaspark.models import ClaimVerdict, VerificationStatus
            old_verdict_map = {}
            for vd in old_verdicts_dicts:
                if isinstance(vd, dict):
                    old_verdict_map[vd.get("claim_id", "")] = vd
            
            reusable_verdicts = []
            for c in claims:
                if c.id not in dirty_set and c.id in old_verdict_map:
                    old_v = old_verdict_map[c.id]
                    if old_v.get("status") == "supported" and old_v.get("confidence", 0) >= 0.7:
                        reusable_verdicts.append(ClaimVerdict.from_dict(old_v))
            
            if claims_to_verify:
                logger.info(
                    f"P1-6: Incremental verification — verifying {len(claims_to_verify)} dirty claims, "
                    f"reusing {len(reusable_verdicts)} old verdicts"
                )
                agent = _get_verification_agent()
                new_verdicts = agent.verify_all(claims_to_verify, idea)
                verdicts = reusable_verdicts + new_verdicts
                # 确保顺序与 claims 一致
                verdict_map = {v.claim_id: v for v in verdicts}
                verdicts = [verdict_map.get(c.id, ClaimVerdict(
                    claim_id=c.id,
                    status=VerificationStatus.INSUFFICIENT_EVIDENCE,
                    confidence=0.3,
                    weakness=["增量验证缺失"],
                )) for c in claims]
            else:
                logger.info("P1-6: No dirty claims to verify, reusing all old verdicts")
                verdicts = reusable_verdicts
        else:
            # Step 1: Full adversarial verification
            agent = _get_verification_agent()
            verdicts = agent.verify_all(claims, idea)

        # Step 2: Evidence alignment
        aligner = _get_evidence_aligner()
        alignment = aligner.align(claims, verdicts, idea)

        # Step 3: Confidence estimation
        estimator = _get_confidence_estimator()
        # P0-5: 用本轮 API 调用差值做真实记账，避免累计计数器导致预算虚高
        api_calls_this_round = max(0, registry.get_api_call_count() - calls_before)
        budget_this_round = max(len(claims), api_calls_this_round)
        total_budget_used = search_budget_used + budget_this_round

        result = estimator.estimate(
            idea=idea,
            claims=claims,
            verdicts=verdicts,
            alignment=alignment,
            verification_round=verification_round,
            search_budget_used=total_budget_used,
        )

        # Serialize for state
        verdicts_dicts = [v.to_dict() for v in verdicts]
        result_dict = result.to_dict()

        # Update verification history
        history = list(state.get("verification_history", []))
        history.append({
            "round": verification_round,
            "overall_confidence": result.overall_confidence,
            "total_evidence_count": result.total_evidence_count,
            "recommended_action": result.recommended_action.value,
        })

        # Update remaining search budget
        remaining_budget = max(0, state.get("verification_search_budget", search_budget_total) - budget_this_round)

        # P0-1: 合并 VerificationAgent ReAct 搜到的论文到 retrieved_papers
        collected_papers = agent.get_collected_papers()

        log_msg = (
            f"[{datetime.now().isoformat()}] Verification round {verification_round}: "
            f"confidence={result.overall_confidence:.2f}, "
            f"action={result.recommended_action.value}, "
            f"evidence_count={result.total_evidence_count}"
        )
        logger.info(log_msg)

        return {
            "claim_verdicts": verdicts_dicts,
            "verification_result": result_dict,
            "verification_round": verification_round,
            "verification_history": history,
            "verification_search_budget": remaining_budget,
            "retrieved_papers": list(state.get("retrieved_papers", [])) + collected_papers,
            "dirty_claim_ids": [],  # P1-6: 验证完成后清空 dirty 标记
            "logs": [log_msg],
        }
    except Exception as e:
        logger.error(f"节点 [verify_claims] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [verify_claims] 执行错误: {str(e)}"
        return {
            "logs": [error_msg],
            "error_message": str(e),
        }


@_timed_node
def verification_decision(state: ResearchState) -> dict[str, Any]:
    """Make a verification decision: accept, refine, continue, or reject.
    
    Uses VerificationPlanner to decide the next action based on:
    - Current verification result
    - Verification history (for plateau detection)
    - Remaining search budget
    """
    try:
        logger.info("Making verification decision...")

        result_dict = state.get("verification_result")
        history = state.get("verification_history", [])
        remaining_budget = state.get("verification_search_budget", 0)

        if not result_dict:
            # H2: 验证结果缺失 — 必须 fail-closed，由 edges 路由器拒绝该想法，
            # 绝不能静默放行进入接受路径。
            return {
                "verification_decision_action": "verification_failed",
                "verification_status": "failed",
                "error_message": "No verification result for decision",
                "logs": [f"[{datetime.now().isoformat()}] Error: No verification result (fail-closed)"],
            }

        # Reconstruct VerificationResult
        from ideaspark.models import VerificationResult
        result = VerificationResult.from_dict(result_dict)

        planner = _get_verification_planner()
        decision = planner.decide(
            current_result=result,
            history=history,
            search_budget_remaining=remaining_budget,
        )

        action = decision["action"]
        action_value = action.value if hasattr(action, "value") else str(action)

        log_msg = (
            f"[{datetime.now().isoformat()}] Verification decision: {action_value} "
            f"(reason: {decision['reason']})"
        )
        logger.info(log_msg)

        # P1-2: 向 iteration_history 写入数据
        iteration_history = list(state.get("iteration_history", []))
        idea = state.get("current_idea")
        iteration_history.append({
            "painpoint_id": state.get("painpoint").id if state.get("painpoint") else "?",
            "idea_title": idea.title if idea and hasattr(idea, "title") else "?",
            "score": result.overall_confidence if result else 0,
            "reason": decision.get("reason", action_value),
        })

        return {
            "verification_decision_action": action_value,
            "refinement_targets": decision.get("refinement_targets", []),
            "iteration_history": iteration_history,
            "logs": [log_msg],
        }
    except Exception as e:
        logger.error(f"节点 [verification_decision] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [verification_decision] 执行错误: {str(e)}"
        # H2: 决策崩溃同样必须 fail-closed，不得静默继续。
        return {
            "verification_decision_action": "verification_failed",
            "verification_status": "failed",
            "logs": [error_msg],
            "error_message": str(e),
        }


@_timed_node
def targeted_refine(state: ResearchState) -> dict[str, Any]:
    """Apply targeted refinement based on verification failures.
    
    Uses TargetedRefiner to generate specific improvement instructions,
    then calls IdeationAgent.refine() with those instructions.
    """
    try:
        logger.info("Applying targeted refinement...")

        idea = _ensure_idea_proposal(state.get("current_idea"))
        result_dict = state.get("verification_result")
        papers = state.get("retrieved_papers", [])

        if not idea or not result_dict:
            return {
                "error_message": "No idea or verification result for refinement",
                "logs": [f"[{datetime.now().isoformat()}] Error: Missing data for targeted refine"],
            }

        # Reconstruct VerificationResult
        from ideaspark.models import VerificationResult
        result = VerificationResult.from_dict(result_dict)

        # Generate refinement feedback
        refiner = _get_targeted_refiner()
        feedback = refiner.generate_refinement_feedback(result, idea)

        # Call IdeationAgent to refine
        ideation_agent = get_ideation_agent()
        research_domain = state.get("research_domain", "")
        if research_domain:
            ideation_agent.update_research_domain(research_domain)

        refined_result = ideation_agent.refine(
            idea=idea,
            review_feedback=feedback,
            domain_papers=papers,
        )

        refined_idea = refined_result["idea"]

        log_msg = (
            f"[{datetime.now().isoformat()}] Targeted refinement applied: "
            f"'{idea.title}' → '{refined_idea.title}' "
            f"(targets: {feedback.get('refinement_targets', [])})"
        )
        logger.info(log_msg)

        # P0-1: 合并 IdeationAgent ReAct 搜到的论文到 retrieved_papers
        collected_papers = ideation_agent.get_collected_papers()

        # P1-6: 提取 dirty claim IDs 供增量重验证使用
        dirty_ids = feedback.get("refinement_targets", [])
        # 从 verification_result 中提取失败的 claim IDs
        if not dirty_ids and result_dict:
            vr = result_dict if isinstance(result_dict, dict) else {}
            for cv in vr.get("claim_verdicts", []):
                if isinstance(cv, dict) and cv.get("status") in ("refuted", "partial_overlap"):
                    dirty_ids.append(cv.get("claim_id", ""))

        return {
            "current_idea": refined_idea,
            "idea_proposals": [refined_idea],
            "retrieved_papers": list(state.get("retrieved_papers", [])) + collected_papers,
            "dirty_claim_ids": dirty_ids,
            "logs": [log_msg],
        }
    except Exception as e:
        logger.error(f"节点 [targeted_refine] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [targeted_refine] 执行错误: {str(e)}"
        return {
            "logs": [error_msg],
            "error_message": str(e),
        }


# ============================================================
# Funnel Retrieval & Screening Nodes
# ============================================================

_lazy_screener = None
_lazy_fast_verifier = None
_lazy_final_auditor = None


def _get_screener():
    global _lazy_screener
    if _lazy_screener is None:
        from ideaspark.verification.screening import IdeaScreener
        _lazy_screener = IdeaScreener()
    return _lazy_screener


def _get_fast_verifier():
    global _lazy_fast_verifier
    if _lazy_fast_verifier is None:
        from ideaspark.verification.fast_verifier import FastVerifier
        _lazy_fast_verifier = FastVerifier()
    return _lazy_fast_verifier


def _get_final_auditor():
    global _lazy_final_auditor
    if _lazy_final_auditor is None:
        from ideaspark.verification.final_auditor import FinalAuditor
        _lazy_final_auditor = FinalAuditor()
    return _lazy_final_auditor


@_timed_node
def funnel_recall(state: ResearchState) -> dict[str, Any]:
    """Funnel Retrieval: broad recall + threat scoring pipeline.

    Expands the query into multiple perspectives, retrieves papers from
    each perspective, deduplicates, and scores threat level.
    """
    try:
        logger.info("Running funnel recall (broad retrieval + threat scoring)...")

        idea = _ensure_idea_proposal(state.get("current_idea"))
        papers = state.get("retrieved_papers", [])
        research_domain = state.get("research_domain", "")

        if not idea:
            return {
                "logs": [f"[{datetime.now().isoformat()}] Error: No idea for funnel recall"],
            }

        settings = get_settings()
        # Gate on funnel_enabled: when disabled, skip query expansion + full-corpus
        # embedding entirely and pass through with empty funnel fields.
        if not settings.funnel_enabled:
            return {
                "funnel_expanded_queries": [],
                "funnel_recall_papers": [],
                "funnel_threat_papers": [],
                "funnel_threat_scores": [],
                "logs": [f"[{datetime.now().isoformat()}] Funnel recall disabled, pass-through"],
            }

        vector_store = get_vector_store()
        top_k = settings.retrieve_top_k

        # Stage 1: Query expansion — generate multiple perspectives
        idea_text = f"{idea.title} {idea.hypothesis}"
        expanded_queries = [
            {"view_name": "core", "query_text": idea_text},
        ]
        if research_domain:
            expanded_queries.append({
                "view_name": "domain",
                "query_text": f"{research_domain} {idea.transferred_method}",
            })
        if idea.source_domain:
            expanded_queries.append({
                "view_name": "source",
                "query_text": f"{idea.source_domain} {idea.transferred_method}",
            })

        # Stage 2+3: Broad recall from each perspective
        all_papers = list(papers)
        seen_ids = {p.get("paper_id", "") for p in all_papers}

        for eq in expanded_queries:
            results = vector_store.retrieve(eq["query_text"], top_k=top_k)
            for r in results:
                pid = r.get("paper_id", "")
                if pid and pid not in seen_ids:
                    seen_ids.add(pid)
                    all_papers.append(r)

        # Stage 4-6: Threat scoring using embedding similarity
        threat_papers = []
        threat_scores = []
        if all_papers:
            from ideaspark.knowledge.vectorstore import get_embedding_model
            model = get_embedding_model()
            idea_emb = model.encode(idea_text, normalize_embeddings=True)

            # P0-3: 批量编码所有论文文本，替代逐条 encode
            import numpy as np
            valid_papers = []
            paper_texts = []
            for p in all_papers:
                p_text = p.get("document", "") or p.get("metadata", {}).get("title", "")
                if p_text:
                    valid_papers.append(p)
                    paper_texts.append(p_text)
            if paper_texts:
                paper_embs = model.encode(paper_texts, normalize_embeddings=True, batch_size=64)
                scored = [(p, float(np.dot(idea_emb, e))) for p, e in zip(valid_papers, paper_embs)]
            else:
                scored = []

            scored.sort(key=lambda x: x[1], reverse=True)
            top_n = min(settings.funnel_threat_top_n, len(scored))
            threat_papers = [s[0] for s in scored[:top_n]]
            threat_scores = [round(s[1], 4) for s in scored[:top_n]]

        log_msg = (
            f"[{datetime.now().isoformat()}] Funnel recall: "
            f"{len(expanded_queries)} queries, {len(all_papers)} papers, "
            f"{len(threat_papers)} threats"
        )
        logger.info(log_msg)

        return {
            "retrieved_papers": all_papers,
            "funnel_expanded_queries": expanded_queries,
            "funnel_recall_papers": all_papers,
            "funnel_threat_papers": threat_papers,
            "funnel_threat_scores": threat_scores,
            "logs": [log_msg],
        }
    except Exception as e:
        logger.error(f"节点 [funnel_recall] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [funnel_recall] 执行错误: {str(e)}"
        return {
            "logs": [error_msg],
            "error_message": str(e),
        }


@_timed_node
def screen_idea(state: ResearchState) -> dict[str, Any]:
    """Level 0 screening: cheap embedding-based novelty check.

    No LLM calls — only sentence-transformer similarity.
    Rejects ideas that overlap too much with existing papers.
    """
    try:
        logger.info("Running L0 screening...")

        idea = _ensure_idea_proposal(state.get("current_idea"))
        papers = state.get("retrieved_papers", [])

        if not idea:
            return {
                "screening_result": {"action": "pass", "overlap_score": 0.0, "most_similar_paper": None, "reason": "No idea to screen"},
                "logs": [f"[{datetime.now().isoformat()}] L0 screening: no idea, pass-through"],
            }

        settings = get_settings()
        if not getattr(settings, "verification_l0_enabled", False):
            return {
                "screening_result": {"action": "pass", "overlap_score": 0.0, "most_similar_paper": None, "reason": "L0 screening disabled"},
                "logs": [f"[{datetime.now().isoformat()}] L0 screening disabled, pass-through"],
            }

        screener = _get_screener()
        result = screener.screen(
            idea_title=idea.title,
            idea_hypothesis=idea.hypothesis,
            idea_transferred_method=idea.transferred_method,
            retrieved_papers=papers,
        )

        log_msg = (
            f"[{datetime.now().isoformat()}] L0 screening: {result.action} "
            f"(overlap={result.overlap_score:.4f})"
        )
        logger.info(log_msg)

        # P1-2: reject 时向 iteration_history 写入数据
        update = {
            "screening_result": result.to_dict(),
            "logs": [log_msg],
        }
        if result.action == "reject":
            iteration_history = list(state.get("iteration_history", []))
            iteration_history.append({
                "painpoint_id": state.get("painpoint").id if state.get("painpoint") else "?",
                "idea_title": idea.title if hasattr(idea, "title") else "?",
                "score": 0,
                "reason": f"L0 screening reject: overlap={result.overlap_score:.4f}",
            })
            update["iteration_history"] = iteration_history

        return update
    except Exception as e:
        logger.error(f"节点 [screen_idea] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [screen_idea] 执行错误: {str(e)}"
        return {
            "screening_result": {"action": "pass", "overlap_score": 0.0, "most_similar_paper": None, "reason": f"Screening error: {e}"},
            "logs": [error_msg],
        }


@_timed_node
def fast_verify(state: ResearchState) -> dict[str, Any]:
    """Level 1 fast verification: quick sanity check on top-3 claims using v4-flash.

    If L1 is disabled or claims are empty, passes through to Level 2.
    """
    try:
        settings = get_settings()
        l1_enabled = getattr(settings, "verification_l1_enabled", False)

        claims_dicts = state.get("claims", [])
        if not l1_enabled or not claims_dicts:
            return {
                "fast_verify_result": {
                    "action": "proceed", "quick_confidence": 0.5,
                    "red_flags": [], "checked_claims": 0,
                },
                "logs": [f"[{datetime.now().isoformat()}] L1 fast verify skipped"],
            }

        idea = _ensure_idea_proposal(state.get("current_idea"))
        if not idea:
            return {
                "fast_verify_result": {
                    "action": "proceed", "quick_confidence": 0.5,
                    "red_flags": [], "checked_claims": 0,
                },
                "logs": [f"[{datetime.now().isoformat()}] L1 fast verify: no idea"],
            }

        # Reconstruct Claim objects from dicts
        from ideaspark.models import Claim, ClaimType
        claims = []
        for cd in claims_dicts:
            try:
                claim_type = ClaimType(cd.get("claim_type", "method"))
            except ValueError:
                claim_type = ClaimType.METHOD
            claims.append(Claim(
                id=cd.get("id", ""),
                claim_type=claim_type,
                statement=cd.get("statement", ""),
                source_context=cd.get("source_context", ""),
                verification_priority=cd.get("verification_priority", 3),
            ))

        verifier = _get_fast_verifier()
        result = verifier.verify(
            idea_title=idea.title,
            idea_hypothesis=idea.hypothesis,
            claims=claims,
        )

        log_msg = (
            f"[{datetime.now().isoformat()}] L1 fast verify: {result.action} "
            f"(confidence={result.quick_confidence:.3f}, "
            f"checked={result.checked_claims}, red_flags={len(result.red_flags)})"
        )
        logger.info(log_msg)

        return {
            "fast_verify_result": result.to_dict(),
            "logs": [log_msg],
        }

    except Exception as e:
        logger.error(f"节点 [fast_verify] 执行失败: {e}", exc_info=True)
        return {
            "fast_verify_result": {
                "action": "proceed", "quick_confidence": 0.5,
                "red_flags": [], "checked_claims": 0,
            },
            "logs": [f"[{datetime.now().isoformat()}] L1 fast verify error: {e}"],
        }


@_timed_node
def final_audit(state: ResearchState) -> dict[str, Any]:
    """Level 3 final audit: one-shot R1 cross-validation of the fully verified idea.

    If L3 is disabled, passes through automatically.
    """
    try:
        settings = get_settings()
        l3_enabled = getattr(settings, "verification_l3_enabled", True)

        if not l3_enabled:
            return {
                "audit_result": {"verdict": "pass", "confidence": 0.5, "summary": "L3 audit disabled", "caveats": []},
                "logs": [f"[{datetime.now().isoformat()}] L3 final audit disabled, pass-through"],
            }

        # P2-11: 高置信度跳过 L3 — overall_confidence ≥ 0.85 且无 refuted claim 时直接 pass
        verification_result = state.get("verification_result")
        if verification_result and isinstance(verification_result, dict):
            overall_conf = verification_result.get("overall_confidence", 0)
            claim_verdicts = state.get("claim_verdicts", [])
            has_refuted = any(
                isinstance(v, dict) and v.get("status") == "refuted"
                for v in claim_verdicts
            )
            if overall_conf >= 0.85 and not has_refuted:
                logger.info(
                    f"P2-11: Skipping L3 audit — confidence={overall_conf:.2f} ≥ 0.85, no refuted claims"
                )
                return {
                    "audit_result": {
                        "verdict": "pass",
                        "confidence": overall_conf,
                        "summary": "高置信度跳过 L3 审计",
                        "caveats": [],
                    },
                    "logs": [f"[{datetime.now().isoformat()}] L3 audit skipped: confidence={overall_conf:.2f}"],
                }

        idea = _ensure_idea_proposal(state.get("current_idea"))
        claims = state.get("claims", [])
        claim_verdicts = state.get("claim_verdicts", [])
        verification_result = state.get("verification_result")
        threat_papers = state.get("funnel_threat_papers", [])

        if not idea:
            return {
                "audit_result": {"verdict": "pass", "confidence": 0.5, "summary": "No idea to audit", "caveats": []},
                "logs": [f"[{datetime.now().isoformat()}] L3 audit: no idea, pass-through"],
            }

        auditor = _get_final_auditor()
        result = auditor.audit(
            idea_title=idea.title,
            idea_hypothesis=idea.hypothesis,
            claims=claims,
            claim_verdicts=claim_verdicts,
            verification_result=verification_result,
            threat_papers=threat_papers,
        )

        # If verification was conditional_accept, add risk warning to audit result
        verification_action = state.get("verification_decision_action", "")
        if verification_action == "conditional_accept":
            if not hasattr(result, 'caveats'):
                result.caveats = []
            result.caveats.append(
                "⚠ 验证资源耗尽但证据不充分，此结论存在风险。"
                "建议人工复核关键论断的支撑证据。"
            )
            # Downgrade verdict to conditional_pass if it was pass
            if result.verdict == "pass":
                result.verdict = "conditional_pass"

        log_msg = (
            f"[{datetime.now().isoformat()}] L3 final audit: {result.verdict} "
            f"(confidence={result.confidence:.3f})"
            + (" [CONDITIONAL]" if verification_action == "conditional_accept" else "")
        )
        logger.info(log_msg)

        # P1-2: reject 时向 iteration_history 写入数据
        update = {
            "audit_result": result.to_dict(),
            "logs": [log_msg],
        }
        if result.verdict == "reject":
            iteration_history = list(state.get("iteration_history", []))
            iteration_history.append({
                "painpoint_id": state.get("painpoint").id if state.get("painpoint") else "?",
                "idea_title": idea.title if hasattr(idea, "title") else "?",
                "score": result.confidence if hasattr(result, "confidence") else 0,
                "reason": f"L3 audit reject: confidence={result.confidence:.3f}",
            })
            update["iteration_history"] = iteration_history

        return update
    except Exception as e:
        logger.error(f"节点 [final_audit] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [final_audit] 执行错误: {str(e)}"
        return {
            "audit_result": {"verdict": "conditional_pass", "confidence": 0.5, "summary": f"Audit error: {e}", "caveats": []},
            "logs": [error_msg],
        }
