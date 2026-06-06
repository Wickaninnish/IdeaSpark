"""LangGraph nodes for IdeaSpark workflow."""

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from langgraph.errors import NodeInterrupt

from ideaspark.agents.code_checker_agent import CodeCheckerAgent
from ideaspark.agents.ideation_agent import IdeationAgent
from ideaspark.agents.planning_agent import PlanningAgent
from ideaspark.agents.reviewer_agent import ReviewerAgent
from ideaspark.config.settings import get_settings
from ideaspark.graph.state import ResearchState
from ideaspark.knowledge.painpoint_dict import PainPointDict
from ideaspark.knowledge.retrieval_evaluator import RetrievalEvaluator
from ideaspark.knowledge.vectorstore import VectorStore
from ideaspark.knowledge.web_search import WebSearcher
from ideaspark.tools.novelty_checker import NoveltyChecker
from ideaspark.tools.result_parser import ResultParser


def _ensure_idea_proposal(idea: Any) -> Any:
    """Reconstruct IdeaProposal from dict if needed (e.g. after checkpoint reload)."""
    if idea is None or not isinstance(idea, dict):
        return idea
    # Only reconstruct if it looks like a serialized IdeaProposal
    if "title" not in idea:
        return idea
    from ideaspark.models import IdeaProposal, PainPointCategory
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
_result_parser: ResultParser | None = None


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


def get_result_parser() -> ResultParser:
    global _result_parser
    if _result_parser is None:
        _result_parser = ResultParser()
    return _result_parser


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

            scores = []
            for pp in available:
                pp_text = f"{pp.description} {' '.join(pp.keywords)}"
                pp_emb = model.encode(pp_text, normalize_embeddings=True)
                # 余弦相似度（已归一化，直接点积）
                sim = float(np.dot(domain_emb, pp_emb))
                # 综合分数 = 相似度 × 严重程度权重
                combined = max(0.01, sim) * pp.severity
                scores.append(combined)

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

        return {
            "painpoint": selected,
            "painpoints_tried": tried,
            "logs": [log_msg],
        }
    except Exception as e:
        logger.error(f"节点 [select_painpoint] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [select_painpoint] 执行错误: {str(e)}"
        return {
            "logs": [error_msg],
            "error_message": str(e),
        }


def retrieve_papers(state: ResearchState) -> dict[str, Any]:
    """
    Dynamic retrieval: Layer-aware paper retrieval with search budget management.
    
    Enhanced for Four-Layer Knowledge Architecture:
    - Step 1: Check Research Memory (Layer 1) - fast, free
    - Step 2: If memory insufficient, query academic sources (Layer 2)
    - Step 3: Manage search budget to avoid excessive API calls
    - Agents will supplement with their own searches during reasoning
    """
    try:
        logger.info("Retrieving papers (dynamic scheduling mode)...")
        
        painpoint = state.get("painpoint")
        if not painpoint:
            return {
                "retrieved_papers": [],
                "retrieval_action": "SKIPPED",
                "retrieval_scores": [],
                "logs": ["No painpoint selected"],
            }
        
        vector_store = get_vector_store()
        settings = get_settings()
        research_domain = state.get("research_domain", "")
        top_k = settings.retrieve_top_k
        search_budget = state.get("search_budget", 20)
        
        # Build primary query
        query = f"{painpoint.description} {research_domain}".strip()
        
        papers = []
        budget_used = 0
        
        # --- Step 1: Layer 1 - Research Memory (always free, always available) ---
        try:
            memory_results = vector_store.retrieve_memory(query, top_k=top_k)
            if memory_results:
                logger.info(f"Layer 1 (Memory): Found {len(memory_results)} relevant entries")
                # Convert memory results to paper-like format for downstream compatibility
                for mr in memory_results:
                    if mr.get("similarity", 0) >= settings.retriever_confidence_threshold:
                        papers.append({
                            "paper_id": mr.get("entry_id", ""),
                            "document": mr.get("document", ""),
                            "metadata": mr.get("metadata", {}),
                            "similarity": mr.get("similarity", 0),
                            "source": "research_memory",
                        })
        except Exception as e:
            logger.debug(f"Layer 1 (Memory) retrieval failed: {e}")
        
        # --- Step 2: Layer 2 - Local vector cache (free, fast) ---
        local_results = vector_store.retrieve(query, top_k=top_k)
        if local_results:
            seen_ids = {p.get("paper_id", "") for p in papers}
            for lr in local_results:
                pid = lr.get("paper_id", "")
                if pid and pid not in seen_ids:
                    seen_ids.add(pid)
                    papers.append(lr)
        
        # --- Step 3: Layer 2 - Online academic search (uses budget) ---
        # Only search online if local results insufficient
        if len(papers) < top_k and search_budget > 0:
            def _online_search(q: str):
                """Quick online search fallback when vector store is empty."""
                from ideaspark.tools.semantic_scholar import SemanticScholarClient
                try:
                    client = SemanticScholarClient()
                    found = client.search_papers(
                        query=q,
                        limit=min(top_k * 2, 20),
                        year=f"{settings.paper_year_start}-{settings.paper_year_end}",
                    )
                    client.close()
                    return found
                except Exception as e:
                    logger.warning(f"Online paper search failed: {e}")
                    return []
            
            online_papers = _online_search(query)
            if online_papers:
                vector_store.cache_search_results(online_papers)
                fresh_results = vector_store.retrieve(query, top_k=top_k)
                seen_ids = {p.get("paper_id", "") for p in papers}
                for fr in fresh_results:
                    pid = fr.get("paper_id", "")
                    if pid and pid not in seen_ids:
                        seen_ids.add(pid)
                        papers.append(fr)
            budget_used += 1
        
        # --- Step 4: Keyword expansion (if still insufficient) ---
        if painpoint.keywords and len(papers) < top_k:
            keyword_query = " ".join(painpoint.keywords[:5])
            if research_domain:
                keyword_query = f"{research_domain} {keyword_query}"
            extra_papers = vector_store.retrieve(keyword_query, top_k=max(3, top_k // 2))
            
            seen_ids = {p.get("paper_id", p.get("metadata", {}).get("title", "")) for p in papers}
            for p in extra_papers:
                pid = p.get("paper_id", p.get("metadata", {}).get("title", ""))
                if pid not in seen_ids:
                    seen_ids.add(pid)
                    papers.append(p)
        
        # Determine strategy for downstream agents
        strategy = "memory_first" if len(papers) >= top_k else "academic_heavy"
        
        log_msg = (
            f"[{datetime.now().isoformat()}] Retrieved {len(papers)} papers "
            f"(strategy={strategy}, budget_used={budget_used}, remaining={search_budget - budget_used})"
        )
        logger.info(log_msg)
        
        return {
            "retrieved_papers": papers,
            "retrieval_action": "CORRECT",
            "retrieval_scores": [],
            "search_budget": search_budget - budget_used,
            "search_strategy": strategy,
            "logs": [log_msg],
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
        
        # --- Task 1: Multi-candidate generation ---
        candidate_count = 3
        candidates = ideation_agent.generate_multiple_ideas(
            painpoint=painpoint,
            domain_papers=papers,
            count=candidate_count,
        )
        
        if not candidates:
            return {
                "error_message": "Failed to generate any candidate ideas",
                "logs": [f"[{datetime.now().isoformat()}] Error: No candidates generated"],
            }
        
        # --- Task 1: Quick ranking via batch review ---
        reviewer_agent = get_reviewer_agent()
        if research_domain:
            reviewer_agent.update_research_domain(research_domain)
        
        reviews = reviewer_agent.review_batch(candidates)
        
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
        
        # --- Auto-ingest: Store generated idea to research memory ---
        try:
            settings = get_settings()
            if settings.memory_auto_ingest:
                vs = get_vector_store()
                vs.add_idea(best_idea)
        except Exception as e:
            logger.debug(f"Memory auto-ingest (idea) failed: {e}")
        
        return {
            "current_idea": best_idea,
            "idea_proposals": [best_idea],
            "candidate_ideas": candidate_data,
            "candidate_reviews": candidate_review_data,
            "refine_count": 0,  # Reset refine counter for new idea
            "logs": [log_msg],
        }
    except Exception as e:
        logger.error(f"节点 [generate_idea] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [generate_idea] 执行错误: {str(e)}"
        return {
            "logs": [error_msg],
            "error_message": str(e),
        }


def check_novelty(state: ResearchState) -> dict[str, Any]:
    """
    Check novelty of the current idea.
    
    Also collects all papers fetched from external APIs during the novelty check
    and merges them into retrieved_papers for reference display.
    """
    try:
        logger.info("Checking idea novelty...")
        
        idea = state.get("current_idea")
        if not idea:
            return {
                "novelty_result": None,
                "logs": ["Error: No idea to check novelty"],
            }
        
        novelty_checker = get_novelty_checker()
        result = novelty_checker.check_novelty(idea)
        
        # Extract all fetched papers from novelty check and merge into retrieved_papers
        all_fetched_papers = result.pop("all_fetched_papers", [])
        existing_papers = state.get("retrieved_papers", [])
        
        # Deduplicate by paper_id or title
        seen_ids = set()
        for p in existing_papers:
            if isinstance(p, dict):
                pid = p.get("paper_id") or p.get("metadata", {}).get("paper_id") or p.get("title", "")
                seen_ids.add(pid)
        
        new_papers = []
        for p in all_fetched_papers:
            pid = p.get("paper_id") or p.get("title", "")
            if pid and pid not in seen_ids:
                seen_ids.add(pid)
                new_papers.append(p)
        
        merged_papers = existing_papers + new_papers
        
        # --- Auto-ingest: Cache novelty check papers as research memory ---
        try:
            settings = get_settings()
            if settings.memory_auto_ingest and all_fetched_papers:
                vs = get_vector_store()
                # Convert dicts to Paper objects for caching
                from ideaspark.models import Paper
                cache_papers = []
                for p in all_fetched_papers:
                    if isinstance(p, dict) and p.get("title"):
                        try:
                            cache_papers.append(Paper(
                                paper_id=p.get("paper_id", p.get("title", "")[:50]),
                                title=p.get("title", ""),
                                authors=p.get("authors", []),
                                abstract=p.get("abstract", ""),
                                venue=p.get("venue", ""),
                                year=p.get("year", 0),
                                citation_count=p.get("citation_count", 0),
                                url=p.get("url", ""),
                            ))
                        except Exception:
                            pass
                if cache_papers:
                    vs.cache_search_results(cache_papers)
        except Exception as e:
            logger.debug(f"Memory auto-ingest (novelty papers) failed: {e}")
        
        log_msg = f"[{datetime.now().isoformat()}] Novelty check: score={result['novelty_score']:.2f}, novel={result['is_novel']}, fetched {len(new_papers)} new reference papers"
        logger.info(log_msg)
        
        return {
            "novelty_result": result,
            "retrieved_papers": merged_papers,
            "logs": [log_msg],
        }
    except Exception as e:
        logger.error(f"节点 [check_novelty] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [check_novelty] 执行错误: {str(e)}"
        return {
            "logs": [error_msg],
            "error_message": str(e),
        }


def review_idea(state: ResearchState) -> dict[str, Any]:
    """
    Review the current idea using the Reviewer Agent.
    """
    try:
        logger.info("Reviewing idea...")
        
        idea = state.get("current_idea")
        novelty_result = state.get("novelty_result", {})
        
        if not idea:
            return {
                "review_result": None,
                "logs": ["Error: No idea to review"],
            }
        
        reviewer_agent = get_reviewer_agent()
        
        # 动态更新研究方向，确保 agent 使用正确的研究方向
        research_domain = state.get("research_domain", "")
        if research_domain:
            reviewer_agent.update_research_domain(research_domain)
        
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
        
        # --- Auto-ingest: Store review result to research memory ---
        try:
            settings = get_settings()
            if settings.memory_auto_ingest and idea:
                vs = get_vector_store()
                vs.add_review(review, idea)
        except Exception as e:
            logger.debug(f"Memory auto-ingest (review) failed: {e}")
        
        return {
            "review_result": review,
            "logs": [log_msg],
        }
    except Exception as e:
        logger.error(f"节点 [review_idea] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [review_idea] 执行错误: {str(e)}"
        return {
            "logs": [error_msg],
            "error_message": str(e),
        }


def check_code_feasibility(state: ResearchState) -> dict[str, Any]:
    """
    Check code feasibility using the Code Checker Agent.
    """
    try:
        logger.info("Checking code feasibility...")
        
        idea = state.get("current_idea")
        if not idea:
            return {
                "code_feasibility": None,
                "logs": ["Error: No idea to check feasibility"],
            }
        
        code_checker = get_code_checker_agent()
        
        # 动态更新研究方向，确保 agent 使用正确的研究方向
        research_domain = state.get("research_domain", "")
        if research_domain:
            code_checker.update_research_domain(research_domain)
        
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
    except Exception as e:
        logger.error(f"节点 [check_code_feasibility] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [check_code_feasibility] 执行错误: {str(e)}"
        return {
            "logs": [error_msg],
            "error_message": str(e),
        }


def decide_next_action(state: ResearchState) -> dict[str, Any]:
    """
    智能决策系统：基于多维度评估结果自动决策是否继续迭代
    
    Enhanced with:
    - Iteration history tracking (Task 7)
    - Score trend analysis: auto-switch painpoint if 3 consecutive drops
    """
    try:
        logger.info("智能决策系统：评估当前想法...")
        
        iteration = state.get("iteration", 0) + 1
        max_iterations = state.get("max_iterations", 10)
        score_threshold = state.get("score_threshold", 4.0)
        
        review = state.get("review_result")
        feasibility = state.get("code_feasibility")
        novelty_result = state.get("novelty_result")
        idea = state.get("current_idea")
        
        # 多维度评估
        evaluation_metrics = {}
        
        if review:
            evaluation_metrics["review_score"] = review.overall_score
            evaluation_metrics["review_decision"] = review.decision.value
        if feasibility:
            evaluation_metrics["feasibility"] = feasibility.is_feasible
            evaluation_metrics["complexity"] = feasibility.estimated_complexity
        if novelty_result:
            evaluation_metrics["novelty_score"] = novelty_result.get("novelty_score", 0)
            evaluation_metrics["is_novel"] = novelty_result.get("is_novel", False)
        
        # 智能决策逻辑
        should_accept = False
        decision_reason = []
        
        if review and feasibility and novelty_result:
            review_pass = review.overall_score >= score_threshold
            feasibility_pass = feasibility.is_feasible
            novelty_pass = novelty_result.get("is_novel", False)
            
            if review_pass and feasibility_pass and novelty_pass:
                should_accept = True
                decision_reason.append("学术评审通过")
                decision_reason.append("代码可行性高")
                decision_reason.append("想法具有新颖性")
            elif review_pass and feasibility_pass:
                should_accept = True
                decision_reason.append("学术评审通过")
                decision_reason.append("代码可行性高")
                decision_reason.append("新颖性一般，但整体可接受")
            elif review_pass and novelty_pass:
                should_accept = True
                decision_reason.append("学术评审通过")
                decision_reason.append("想法具有新颖性")
                decision_reason.append("可行性一般，但可尝试")
            else:
                decision_reason.append("评估未达到通过标准")
        
        # --- Task 7: Record iteration history ---
        iteration_history = list(state.get("iteration_history", []))
        current_score = review.overall_score if review else 0
        painpoint = state.get("painpoint")
        history_entry = {
            "idea_title": idea.title if idea else "unknown",
            "score": round(current_score, 2),
            "reason": ", ".join(decision_reason) if decision_reason else "N/A",
            "painpoint_id": painpoint.id if painpoint else "unknown",
            "iteration": iteration,
        }
        iteration_history.append(history_entry)
        
        # --- Task 7: Trend analysis - auto-switch painpoint on 3 consecutive drops ---
        force_switch_painpoint = False
        if len(iteration_history) >= 3:
            recent_scores = [h.get("score", 0) for h in iteration_history[-3:]]
            if all(recent_scores[i] > recent_scores[i+1] for i in range(len(recent_scores)-1)):
                force_switch_painpoint = True
                decision_reason.append("连续3次评分下降，建议切换痛点")
        
        # --- Auto-ingest: Record failure case when idea is not accepted ---
        if not should_accept and idea:
            try:
                settings = get_settings()
                if settings.memory_auto_ingest:
                    vs = get_vector_store()
                    reason_text = ", ".join(decision_reason) if decision_reason else "未达到通过标准"
                    vs.add_failure_case(
                        idea_id=idea.id if hasattr(idea, "id") else "unknown",
                        idea_title=idea.title if hasattr(idea, "title") else "unknown",
                        reason=reason_text,
                    )
            except Exception as e:
                logger.debug(f"Memory auto-ingest (failure case) failed: {e}")
        
        # 检查是否超过最大迭代次数
        force_stop = iteration >= max_iterations
        if force_stop:
            decision_reason.append("达到最大迭代次数")
        
        if should_accept or force_stop:
            log_msg = f"[{datetime.now().isoformat()}] 停止迭代: 接受={should_accept}, 强制停止={force_stop}, 原因: {', '.join(decision_reason)}"
            
            final_update = {
                "should_continue": False,
                "final_idea": idea,
                "final_review": review,
                "final_feasibility": feasibility,
                "final_novelty_result": novelty_result,
                "evaluation_metrics": evaluation_metrics,
                "decision_reason": decision_reason,
                "iteration": iteration,
                "iteration_history": iteration_history,
                "logs": [log_msg],
            }
        else:
            log_msg = f"[{datetime.now().isoformat()}] 继续迭代: 迭代次数={iteration}, 评估结果={evaluation_metrics}, 趋势切换={force_switch_painpoint}"
            final_update = {
                "should_continue": True,
                "evaluation_metrics": evaluation_metrics,
                "decision_reason": decision_reason,
                "iteration": iteration,
                "iteration_history": iteration_history,
                "logs": [log_msg],
            }
            # Task 7: If score trend declining, mark current painpoint as "tried" to force switch
            if force_switch_painpoint and painpoint:
                current_tried = list(state.get("painpoints_tried", []))
                if painpoint.id not in current_tried:
                    final_update["painpoints_tried"] = [painpoint.id]
                    logger.info(f"[Task7] 连续评分下降，强制切换痛点，标记 {painpoint.id} 为已尝试")
        
        logger.info(log_msg)
        return final_update
    except Exception as e:
        logger.error(f"节点 [decide_next_action] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [decide_next_action] 执行错误: {str(e)}"
        return {
            "logs": [error_msg],
            "error_message": str(e),
        }


def generate_proposal(state: ResearchState) -> dict[str, Any]:
    """
    Generate research proposal document.
    """
    try:
        from ideaspark.output.proposal_gen import ProposalGenerator
        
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
    except Exception as e:
        logger.error(f"节点 [generate_proposal] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [generate_proposal] 执行错误: {str(e)}"
        return {
            "logs": [error_msg],
            "error_message": str(e),
        }


def refine_idea(state: ResearchState) -> dict[str, Any]:
    """
    Refine the current idea based on review feedback (Task 2).
    
    Called when ReviewerAgent decision is 'Revise' and refine_count < 2.
    Passes weaknesses and suggestions back to IdeationAgent for targeted improvement.
    """
    try:
        logger.info("Refining idea based on review feedback...")
        
        idea = state.get("current_idea")
        review = state.get("review_result")
        papers = state.get("retrieved_papers", [])
        refine_count = state.get("refine_count", 0)
        
        if not idea or not review:
            return {
                "error_message": "No idea or review available for refinement",
                "logs": [f"[{datetime.now().isoformat()}] Error: Missing idea/review for refine"],
            }
        
        ideation_agent = get_ideation_agent()
        
        # Dynamic domain update
        research_domain = state.get("research_domain", "")
        if research_domain:
            ideation_agent.update_research_domain(research_domain)
        
        # Build review feedback dict
        review_feedback = {
            "weaknesses": review.weaknesses,
            "suggestions": review.suggestions,
            "comments": review.comments,
            "scores": {
                "overall": f"{review.overall_score:.2f}",
                "novelty": review.novelty_score,
                "feasibility": review.feasibility_score,
                "impact": review.impact_score,
            },
        }
        
        result = ideation_agent.refine(
            idea=idea,
            review_feedback=review_feedback,
            domain_papers=papers,
        )
        
        refined_idea = result["idea"]
        new_refine_count = refine_count + 1
        
        log_msg = (
            f"[{datetime.now().isoformat()}] Refined idea (refine #{new_refine_count}): "
            f"{refined_idea.title}"
        )
        logger.info(log_msg)
        
        return {
            "current_idea": refined_idea,
            "idea_proposals": [refined_idea],
            "refine_count": new_refine_count,
            "logs": [log_msg],
        }
    except Exception as e:
        logger.error(f"节点 [refine_idea] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [refine_idea] 执行错误: {str(e)}"
        return {
            "logs": [error_msg],
            "error_message": str(e),
        }





# ============================================================
# New nodes for extended pipeline
# ============================================================


def finalize_idea(state: ResearchState) -> dict[str, Any]:
    """
    Confirm the final idea after iteration loop completes.
    
    Sets final_idea if not already set by decide_next_action.
    """
    try:
        logger.info("Finalizing idea...")
        
        idea = state.get("final_idea") or state.get("current_idea")
        review = state.get("final_review") or state.get("review_result")
        feasibility = state.get("final_feasibility") or state.get("code_feasibility")
        
        if not idea:
            return {
                "error_message": "No idea available to finalize",
                "logs": [f"[{datetime.now().isoformat()}] Error: No idea to finalize"],
            }
        
        # Generate new version
        import uuid
        new_version_id = f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}_{str(uuid.uuid4())[:8]}"
        
        # Update version history
        version_history = state.get("version_history", [])
        new_version = {
            "version_id": new_version_id,
            "timestamp": datetime.now().isoformat(),
            "description": f"Finalized idea: {idea.title}",
            "state_snapshot": {
                "final_idea": idea.to_dict() if hasattr(idea, "to_dict") else idea,
                "final_review": review.to_dict() if hasattr(review, "to_dict") else review,
                "final_feasibility": feasibility.to_dict() if hasattr(feasibility, "to_dict") else feasibility
            }
        }
        version_history.append(new_version)
        
        log_msg = f"[{datetime.now().isoformat()}] Finalized idea: {idea.title}"
        logger.info(log_msg)
        
        return {
            "final_idea": idea,
            "final_review": review,
            "final_feasibility": feasibility,
            "version_id": new_version_id,
            "version_history": version_history,
            "logs": [log_msg],
        }
    except Exception as e:
        logger.error(f"节点 [finalize_idea] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [finalize_idea] 执行错误: {str(e)}"
        return {
            "logs": [error_msg],
            "error_message": str(e),
        }


def plan_experiment(state: ResearchState) -> dict[str, Any]:
    """
    Generate experiment plan using Planning Agent.
    
    Enhanced to:
    - Pass richer context (review + feasibility) to agent
    - Save Markdown plan to state
    - Auto-generate result template based on plan
    """
    try:
        logger.info("Planning experiment...")
        
        idea = state.get("final_idea")
        review = state.get("final_review")
        feasibility = state.get("final_feasibility")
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
        
        result = planning_agent.run({
            "idea": idea,
            "review": review,
            "feasibility": feasibility,
            "constraints": constraints,
        })
        
        plan = result["plan"]
        experiment_type = result["experiment_type"]
        
        # Task 6: Validate plan completeness
        completeness = planning_agent.validate_plan_completeness(plan)
        if not completeness["is_complete"]:
            logger.warning(f"Experiment plan missing fields: {completeness['missing']}")
        
        # Generate result template based on the plan (with idea for richer context)
        result_template = planning_agent.generate_result_template(plan, idea=idea)
        
        # Generate new version
        import uuid
        new_version_id = f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}_{str(uuid.uuid4())[:8]}"
        
        # Update version history
        version_history = state.get("version_history", [])
        new_version = {
            "version_id": new_version_id,
            "timestamp": datetime.now().isoformat(),
            "description": f"Generated experiment plan: {plan.plan_id}",
            "state_snapshot": {
                "experiment_plan": plan.to_dict(),
                "experiment_type": experiment_type
            }
        }
        version_history.append(new_version)
        
        log_msg = (
            f"[{datetime.now().isoformat()}] Generated experiment plan: "
            f"{plan.plan_id}, type={experiment_type}, "
            f"baselines={plan.baselines}, metrics={[m.get('name') if isinstance(m, dict) else m for m in plan.metrics]}"
        )
        logger.info(log_msg)
        
        # --- Auto-ingest: Store experiment plan to research memory ---
        try:
            settings = get_settings()
            if settings.memory_auto_ingest:
                vs = get_vector_store()
                idea_title = idea.title if hasattr(idea, "title") else "unknown"
                vs.add_experiment_plan(plan.to_dict(), idea_title)
        except Exception as e:
            logger.debug(f"Memory auto-ingest (experiment plan) failed: {e}")
        
        return {
            "experiment_plan": plan.to_dict(),
            "experiment_plan_markdown": plan.markdown_plan,
            "experiment_type": experiment_type,
            "experiment_result_template": result_template,
            "version_id": new_version_id,
            "version_history": version_history,
            "logs": [log_msg],
        }
    except Exception as e:
        logger.error(f"节点 [plan_experiment] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [plan_experiment] 执行错误: {str(e)}"
        return {
            "logs": [error_msg],
            "error_message": str(e),
        }


def generate_scaffold(state: ResearchState) -> dict[str, Any]:
    """
    Generate experiment code scaffold based on the experiment plan.
    Enhanced (Task 5): also generates training script, eval script, and requirements.txt.
    """
    try:
        from ideaspark.output.code_scaffold import CodeScaffoldGenerator
        
        logger.info("Generating experiment scaffold (enhanced)...")
        
        idea = state.get("final_idea")
        feasibility = state.get("final_feasibility")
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
            review=state.get("final_review"),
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


def wait_for_user(state: ResearchState) -> dict[str, Any]:
    """
    Pause workflow and wait for user to complete experiments.
    
    Uses LangGraph's NodeInterrupt to pause execution.
    The user should upload results and call `ideaspark resume`.
    """
    try:
        logger.info("Waiting for user to complete experiments...")
        
        if state.get("user_experiment_completed"):
            log_msg = f"[{datetime.now().isoformat()}] User experiment already completed"
            logger.info(log_msg)
            return {
                "waiting_for_user": False,
                "logs": [log_msg],
            }
        
        # Save checkpoint before pausing
        from ideaspark.pipeline.checkpoint_manager import CheckpointManager
        
        checkpoint_mgr = CheckpointManager()
        checkpoint_id = f"wait_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        checkpoint_mgr.save(dict(state), checkpoint_id)
        
        log_msg = (
            f"[{datetime.now().isoformat()}] Workflow paused. "
            f"Checkpoint saved: {checkpoint_id}. "
            f"Please complete experiments and run: ideaspark upload-results <path> && ideaspark resume"
        )
        logger.info(log_msg)
        
        raise NodeInterrupt(
            f"Workflow paused - waiting for user experiments.\n"
            f"Checkpoint: {checkpoint_id}\n"
            f"Upload results with: ideaspark upload-results ./results.json\n"
            f"Resume with: ideaspark resume"
        )
    except NodeInterrupt:
        raise
    except Exception as e:
        logger.error(f"节点 [wait_for_user] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [wait_for_user] 执行错误: {str(e)}"
        return {
            "logs": [error_msg],
            "error_message": str(e),
        }


def parse_results(state: ResearchState) -> dict[str, Any]:
    """
    Parse user-uploaded experiment results.
    """
    try:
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
        
        # Generate new version
        import uuid
        new_version_id = f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}_{str(uuid.uuid4())[:8]}"
        
        # Update version history
        version_history = state.get("version_history", [])
        new_version = {
            "version_id": new_version_id,
            "timestamp": datetime.now().isoformat(),
            "description": f"Parsed experiment results: {result.result_id}",
            "state_snapshot": {
                "parsed_results": result.to_dict(),
                "visualization_elements": viz_elements
            }
        }
        version_history.append(new_version)
        
        log_msg = (
            f"[{datetime.now().isoformat()}] Parsed results: "
            f"successful={result.is_successful}, "
            f"methods={len(result.metrics)}"
        )
        logger.info(log_msg)
        
        return {
            "parsed_results": result.to_dict(),
            "visualization_elements": viz_elements,
            "version_id": new_version_id,
            "version_history": version_history,
            "logs": [log_msg],
        }
    except Exception as e:
        logger.error(f"节点 [parse_results] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [parse_results] 执行错误: {str(e)}"
        return {
            "logs": [error_msg],
            "error_message": str(e),
        }


def run_experiment(state: ResearchState) -> dict[str, Any]:
    """
    实验环境准备：保存实验代码和配置到实验目录，等待用户手动执行。
    
    不再自动执行实验，而是准备好实验环境后等待用户上传结果。
    """
    try:
        logger.info("准备实验环境...")
        
        experiment_plan = state.get("experiment_plan")
        experiment_scaffold = state.get("experiment_scaffold")
        
        if not experiment_plan:
            return {
                "logs": [f"[{datetime.now().isoformat()}] Error: No experiment plan available"],
                "error_message": "No experiment plan available",
            }
        
        if not experiment_scaffold:
            return {
                "logs": [f"[{datetime.now().isoformat()}] Error: No experiment scaffold available"],
                "error_message": "No experiment scaffold available",
            }
        
        import json
        from pathlib import Path
        from ideaspark.config.settings import get_settings

        # 使用用户在“设置-路径设置”中配置的实验输出目录，避免硬编码相对路径
        experiment_dir = Path(get_settings().experiments_dir)
        experiment_dir.mkdir(parents=True, exist_ok=True)

        plan_id = experiment_plan.get("plan_id", "unknown")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_dir = experiment_dir / f"{plan_id}_{timestamp}"
        exp_dir.mkdir(parents=True, exist_ok=True)
        
        # Save scaffold code
        scaffold_path = exp_dir / "model_scaffold.py"
        with open(scaffold_path, "w", encoding="utf-8") as f:
            f.write(experiment_scaffold.get("code", ""))
        
        # Save training script (Task 5)
        train_script = experiment_scaffold.get("train_script", "")
        if train_script:
            train_path = exp_dir / "train.py"
            with open(train_path, "w", encoding="utf-8") as f:
                f.write(train_script)
        
        # Save evaluation script (Task 5)
        eval_script = experiment_scaffold.get("eval_script", "")
        if eval_script:
            eval_path = exp_dir / "evaluate.py"
            with open(eval_path, "w", encoding="utf-8") as f:
                f.write(eval_script)
        
        # Save requirements.txt (Task 5)
        requirements_txt = experiment_scaffold.get("requirements_txt", "")
        if requirements_txt:
            req_path = exp_dir / "requirements.txt"
            with open(req_path, "w", encoding="utf-8") as f:
                f.write(requirements_txt)
        
        # Save experiment plan
        plan_path = exp_dir / "experiment_plan.json"
        with open(plan_path, "w", encoding="utf-8") as f:
            json.dump(experiment_plan, f, ensure_ascii=False, indent=2)
        
        # Save experiment config
        config_path = exp_dir / "experiment_config.json"
        experiment_config = state.get("experiment_config", {})
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(experiment_config, f, ensure_ascii=False, indent=2)
        
        # Generate result template for user
        result_template = {
            "result_id": "",
            "plan_id": plan_id,
            "metrics": {
                "example_metric_1": 0.0,
                "example_metric_2": 0.0,
            },
            "ablation_results": {},
            "best_epoch": 0,
            "is_successful": True,
            "visualization_descriptions": {},
            "figures": {},
            "failure_analysis": None
        }
        template_path = exp_dir / "result_template.json"
        with open(template_path, "w", encoding="utf-8") as f:
            json.dump(result_template, f, ensure_ascii=False, indent=2)
        
        # Create README with instructions
        readme_content = f"""# 实验目录: {plan_id}

## 文件说明
- `model_scaffold.py`: 实验代码脚手架
- `experiment_plan.json`: 实验计划
- `experiment_config.json`: 实验配置
- `result_template.json`: 结果模板（请按此格式填写实验结果）

## 使用步骤
1. 基于 model_scaffold.py 实现并运行实验
2. 按照 result_template.json 的格式整理实验结果
3. 将结果保存为 experiment_results.json
4. 在系统界面上传结果文件
"""
        readme_path = exp_dir / "README.md"
        with open(readme_path, "w", encoding="utf-8") as f:
            f.write(readme_content)
        
        log_msg = f"[{datetime.now().isoformat()}] 实验环境已准备: {exp_dir}"
        logger.info(log_msg)
        
        return {
            "experiment_directory": str(exp_dir),
            "user_experiment_completed": False,
            "waiting_for_user": True,
            "logs": [log_msg],
        }
    except Exception as e:
        logger.error(f"节点 [run_experiment] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [run_experiment] 执行错误: {str(e)}"
        return {
            "logs": [error_msg],
            "error_message": str(e),
        }


def validate_results(state: ResearchState) -> dict[str, Any]:
    """
    结果验证机制：验证实验结果的合理性和完整性
    
    实现：
    - 检查结果格式和数据范围
    - 验证结果与预期的一致性
    - 识别异常值和不合理数据
    """
    try:
        logger.info("结果验证机制：验证实验结果...")
        
        results_path = state.get("user_results_path", "")
        
        if not results_path:
            return {
                "logs": [f"[{datetime.now().isoformat()}] Error: No results path provided"],
                "error_message": "No results path provided for validation",
            }
        
        # Read and validate results
        import json
        from pathlib import Path
        
        try:
            with open(results_path, "r", encoding="utf-8") as f:
                results = json.load(f)
        except Exception as e:
            return {
                "logs": [f"[{datetime.now().isoformat()}] Error reading results file: {e}"],
                "error_message": f"Failed to read results file: {e}",
            }
        
        # 验证结果结构
        validation_errors = []
        validation_warnings = []
        
        # 1. 验证必填字段
        required_fields = ["result_id", "plan_id", "metrics", "is_successful"]
        for field in required_fields:
            if field not in results:
                validation_errors.append(f"Missing required field: {field}")
        
        # 2. 验证数据类型
        if "metrics" in results and not isinstance(results["metrics"], dict):
            validation_errors.append("Metrics should be a dictionary")
        
        if "visualization_descriptions" in results and not isinstance(results["visualization_descriptions"], dict):
            validation_errors.append("Visualization descriptions should be a dictionary")
        
        if "ablation_results" in results and not isinstance(results["ablation_results"], dict):
            validation_errors.append("Ablation results should be a dictionary")
        
        # 3. 验证数据范围
        if "metrics" in results and isinstance(results["metrics"], dict):
            for metric_name, metric_value in results["metrics"].items():
                # 检查指标值是否在合理范围内
                if isinstance(metric_value, (int, float)):
                    if metric_name in ["IoU", "F1", "Precision", "Recall", "Accuracy"]:
                        if metric_value < 0 or metric_value > 1:
                            validation_warnings.append(f"Metric {metric_name} value {metric_value} is out of range [0, 1]")
                    elif metric_name in ["Loss", "Error"]:
                        if metric_value < 0:
                            validation_warnings.append(f"Metric {metric_name} value {metric_value} should be non-negative")
        
        # 4. 验证结果与预期的一致性
        experiment_plan = state.get("experiment_plan", {})
        if experiment_plan and isinstance(experiment_plan, dict):
            # 检查指标是否与实验计划一致
            expected_metrics = experiment_plan.get("metrics", [])
            if expected_metrics:
                expected_metric_names = [m.get("name", m) if isinstance(m, dict) else m for m in expected_metrics]
                actual_metric_names = list(results.get("metrics", {}).keys())
                
                missing_metrics = [m for m in expected_metric_names if m not in actual_metric_names]
                if missing_metrics:
                    validation_warnings.append(f"Missing expected metrics: {', '.join(missing_metrics)}")
        
        # 5. 验证消融实验结果
        if "ablation_results" in results and isinstance(results["ablation_results"], dict):
            if not results["ablation_results"]:
                validation_warnings.append("Ablation results dictionary is empty")
        
        # 6. 验证可视化描述
        if "visualization_descriptions" in results and isinstance(results["visualization_descriptions"], dict):
            required_figures = ["architecture", "performance", "ablation", "qualitative"]
            missing_figures = [fig for fig in required_figures if fig not in results["visualization_descriptions"]]
            if missing_figures:
                validation_warnings.append(f"Missing visualization descriptions for: {', '.join(missing_figures)}")
        
        # 7. 验证实验成功状态
        if "is_successful" in results:
            if not results["is_successful"] and "failure_analysis" not in results:
                validation_warnings.append("Experiment failed but no failure analysis provided")
        
        # 生成验证结果
        if validation_errors:
            error_message = "\n".join(validation_errors)
            log_msg = f"[{datetime.now().isoformat()}] Results validation failed: {error_message}"
            logger.error(log_msg)
            return {
                "logs": [log_msg],
                "error_message": error_message,
                "validation_errors": validation_errors,
                "validation_warnings": validation_warnings,
            }
        elif validation_warnings:
            warning_message = "\n".join(validation_warnings)
            log_msg = f"[{datetime.now().isoformat()}] Results validation completed with warnings: {warning_message}"
            logger.warning(log_msg)
            return {
                "logs": [log_msg],
                "validation_warnings": validation_warnings,
                "validation_passed": True,
            }
        else:
            log_msg = f"[{datetime.now().isoformat()}] Results validation completed successfully"
            logger.info(log_msg)
            return {
                "logs": [log_msg],
                "validation_passed": True,
            }
    except Exception as e:
        logger.error(f"节点 [validate_results] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [validate_results] 执行错误: {str(e)}"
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
            "verification_round": state.get("verification_round", 0) + 1,
            "logs": [log_msg],
        }
    except Exception as e:
        logger.error(f"节点 [extract_claims] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [extract_claims] 执行错误: {str(e)}"
        return {
            "logs": [error_msg],
            "error_message": str(e),
        }


def verify_claims(state: ResearchState) -> dict[str, Any]:
    """Verify all extracted claims using adversarial search + evidence alignment.
    
    Orchestrates:
    1. VerificationAgent: adversarial search for each claim
    2. EvidenceAligner: align collected evidence
    3. ConfidenceEstimator: compute multi-dimensional confidence
    
    Produces a complete VerificationResult.
    """
    try:
        logger.info("Verifying claims (adversarial verification)...")

        idea = _ensure_idea_proposal(state.get("current_idea"))
        claims_dicts = state.get("claims", [])
        search_budget_total = get_settings().verification_search_budget
        search_budget_used = search_budget_total - state.get("verification_search_budget", search_budget_total)
        verification_round = state.get("verification_round", 1)

        if not claims_dicts:
            return {
                "error_message": "No claims to verify",
                "logs": [f"[{datetime.now().isoformat()}] Error: No claims available"],
            }

        # Reconstruct Claim objects
        from ideaspark.models import Claim
        claims = [Claim.from_dict(c) for c in claims_dicts]

        # Step 1: Adversarial verification
        agent = _get_verification_agent()
        verdicts = agent.verify_all(claims, idea)

        # Step 2: Evidence alignment
        aligner = _get_evidence_aligner()
        alignment = aligner.align(claims, verdicts, idea)

        # Step 3: Confidence estimation
        estimator = _get_confidence_estimator()
        # Track search budget consumed (approximate: 1 per claim verified)
        budget_this_round = len(claims)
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
            "verification_history": history,
            "verification_search_budget": remaining_budget,
            "logs": [log_msg],
        }
    except Exception as e:
        logger.error(f"节点 [verify_claims] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [verify_claims] 执行错误: {str(e)}"
        return {
            "logs": [error_msg],
            "error_message": str(e),
        }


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
            return {
                "error_message": "No verification result for decision",
                "logs": [f"[{datetime.now().isoformat()}] Error: No verification result"],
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

        return {
            "verification_decision_action": action_value,
            "refinement_targets": decision.get("refinement_targets", []),
            "logs": [log_msg],
        }
    except Exception as e:
        logger.error(f"节点 [verification_decision] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [verification_decision] 执行错误: {str(e)}"
        return {
            "logs": [error_msg],
            "error_message": str(e),
        }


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

        return {
            "current_idea": refined_idea,
            "idea_proposals": [refined_idea],
            "logs": [log_msg],
        }
    except Exception as e:
        logger.error(f"节点 [targeted_refine] 执行失败: {e}", exc_info=True)
        error_msg = f"[{datetime.now().isoformat()}] [targeted_refine] 执行错误: {str(e)}"
        return {
            "logs": [error_msg],
            "error_message": str(e),
        }
