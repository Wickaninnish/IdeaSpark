"""Funnel Coordinator — orchestrates the 7-stage funnel retrieval pipeline.

Stages:
  1. Multi-Query Expansion (LLM fast model)
  2. Broad Recall (parallel academic + local + memory)
  3. Deduplication (DOI + fuzzy title)
  4. Multi-View Scoring (6 views, no LLM)
  5. Cheap LLM Threat Scoring (batched fast model)
  6. Top Threat Paper Selection

Each stage is independently wrapped in try/except for fail-open
behavior. Partial results are always returned.
"""

import logging
import time
from typing import Any

from ideaspark.config.settings import get_settings
from ideaspark.graph.state import ResearchState

logger = logging.getLogger(__name__)


class FunnelCoordinator:
    """Orchestrate the complete funnel retrieval pipeline.

    Single entry point: run(state) → result dict.
    Each stage is independently resilient to failure.
    """

    def run(self, state: ResearchState) -> dict[str, Any]:
        """Execute the funnel retrieval pipeline.

        Args:
            state: Current ResearchState with current_idea and painpoint.

        Returns:
            Dict with keys:
            - expanded_queries: list[dict] from Stage 1
            - recall_papers: list[dict] from Stage 4 (multi-view scored)
            - threat_papers: list[dict] from Stage 6 (top threats)
            - stage_stats: dict with per-stage timing and counts
        """
        settings = get_settings()
        stage_stats: dict[str, dict] = {}
        t_start = time.time()

        idea = state.get("current_idea")
        painpoint = state.get("painpoint")
        research_domain = state.get("research_domain", "")

        if not idea or not painpoint:
            return {
                "expanded_queries": [],
                "recall_papers": [],
                "threat_papers": [],
                "stage_stats": {"error": "no idea or painpoint"},
            }

        painpoint_text = getattr(painpoint, "description", str(painpoint))
        idea_obj = idea  # Already an IdeaProposal or dict

        # ================================================================
        # Stage 1: Multi-Query Expansion
        # ================================================================
        expanded_queries: list[dict] = []
        t0 = time.time()
        if settings.funnel_stage1_enabled:
            try:
                from ideaspark.retrieval.funnel.query_expander import QueryExpander

                expander = QueryExpander()
                expanded_queries = expander.expand(
                    idea=idea_obj,
                    painpoint_text=painpoint_text,
                    domain=research_domain,
                    count=settings.funnel_query_count,
                )
                stage_stats["stage1_expand"] = {
                    "count": len(expanded_queries),
                    "elapsed_ms": round((time.time() - t0) * 1000),
                }
                logger.info(
                    f"[Funnel] Stage 1: {len(expanded_queries)} query views "
                    f"({stage_stats['stage1_expand']['elapsed_ms']}ms)"
                )
            except Exception as e:
                logger.warning(f"[Funnel] Stage 1 failed: {e}")
                expanded_queries = [{
                    "view_name": "fallback",
                    "query_text": f"{painpoint_text} {research_domain}".strip(),
                }]
                stage_stats["stage1_expand"] = {
                    "count": 1, "elapsed_ms": 0, "error": str(e),
                }
        else:
            expanded_queries = [{
                "view_name": "original",
                "query_text": f"{painpoint_text} {research_domain}".strip(),
            }]
            stage_stats["stage1_expand"] = {"count": 1, "elapsed_ms": 0, "status": "disabled"}

        # ================================================================
        # Stage 2: Broad Recall
        # ================================================================
        recall_papers: list[dict] = []
        t0 = time.time()
        if settings.funnel_stage2_enabled and expanded_queries:
            try:
                from ideaspark.retrieval.funnel.broad_recall import BroadRecaller

                recaller = BroadRecaller()
                recall_papers = recaller.recall(
                    queries=expanded_queries,
                    per_query=settings.funnel_broad_per_query,
                    max_total=settings.funnel_broad_max_total,
                )
                stage_stats["stage2_recall"] = {
                    "count": len(recall_papers),
                    "elapsed_ms": round((time.time() - t0) * 1000),
                }
                logger.info(
                    f"[Funnel] Stage 2: {len(recall_papers)} papers recalled "
                    f"({stage_stats['stage2_recall']['elapsed_ms']}ms)"
                )
            except Exception as e:
                logger.warning(f"[Funnel] Stage 2 failed: {e}")
                stage_stats["stage2_recall"] = {
                    "count": 0, "elapsed_ms": 0, "error": str(e),
                }
        else:
            stage_stats["stage2_recall"] = {"count": 0, "elapsed_ms": 0, "status": "disabled"}

        if not recall_papers:
            stage_stats["total_elapsed_ms"] = round((time.time() - t_start) * 1000)
            return {
                "expanded_queries": expanded_queries,
                "recall_papers": [],
                "threat_papers": [],
                "stage_stats": stage_stats,
            }

        # ================================================================
        # Stage 3: Deduplication
        # ================================================================
        t0 = time.time()
        try:
            from ideaspark.retrieval.funnel.deduplicator import Deduplicator

            deduper = Deduplicator()
            recall_papers = deduper.deduplicate(recall_papers)
            stage_stats["stage3_dedup"] = {
                "count": len(recall_papers),
                "elapsed_ms": round((time.time() - t0) * 1000),
            }
        except Exception as e:
            logger.warning(f"[Funnel] Stage 3 failed: {e}")
            stage_stats["stage3_dedup"] = {
                "count": len(recall_papers), "elapsed_ms": 0, "error": str(e),
            }

        # ================================================================
        # Stage 4: Multi-View Scoring
        # ================================================================
        t0 = time.time()
        try:
            from ideaspark.retrieval.funnel.multi_view_scorer import MultiViewScorer

            scorer = MultiViewScorer()
            recall_papers = scorer.score(
                idea=idea_obj,
                papers=recall_papers,
                top_n=settings.funnel_multi_view_top_n,
            )
            stage_stats["stage4_multiview"] = {
                "count": len(recall_papers),
                "elapsed_ms": round((time.time() - t0) * 1000),
            }
            logger.info(
                f"[Funnel] Stage 4: {len(recall_papers)} papers scored "
                f"({stage_stats['stage4_multiview']['elapsed_ms']}ms)"
            )
        except Exception as e:
            logger.warning(f"[Funnel] Stage 4 failed: {e}")
            stage_stats["stage4_multiview"] = {
                "count": len(recall_papers), "elapsed_ms": 0, "error": str(e),
            }

        # ================================================================
        # Stage 5: Cheap LLM Threat Scoring
        # ================================================================
        t0 = time.time()
        if settings.funnel_stage5_enabled and recall_papers:
            try:
                from ideaspark.retrieval.funnel.threat_scorer import ThreatScorer

                threat_scorer = ThreatScorer()
                recall_papers = threat_scorer.score(
                    idea=idea_obj,
                    papers=recall_papers,
                    top_n=settings.funnel_threat_llm_top_n,
                )
                stage_stats["stage5_threat_llm"] = {
                    "count": len(recall_papers),
                    "elapsed_ms": round((time.time() - t0) * 1000),
                }
                logger.info(
                    f"[Funnel] Stage 5: LLM scored {len(recall_papers)} papers "
                    f"({stage_stats['stage5_threat_llm']['elapsed_ms']}ms)"
                )
            except Exception as e:
                logger.warning(f"[Funnel] Stage 5 failed: {e}")
                stage_stats["stage5_threat_llm"] = {
                    "count": 0, "elapsed_ms": 0, "error": str(e),
                }
        else:
            stage_stats["stage5_threat_llm"] = {"count": 0, "elapsed_ms": 0, "status": "disabled"}

        # ================================================================
        # Stage 6: Select Top Threat Papers
        # ================================================================
        threat_papers: list[dict] = []
        final_n = settings.funnel_final_threat_n

        # Sort by overall_threat (from LLM) or aggregated_threat (from multi-view)
        sort_key = (
            lambda p: float(p.get("overall_threat", p.get("aggregated_threat", 0.0)))
        )
        recall_papers.sort(key=sort_key, reverse=True)
        threat_papers = recall_papers[:final_n]

        # Add top-N rank index
        for i, tp in enumerate(threat_papers):
            tp["threat_rank"] = i + 1

        stage_stats["stage6_select"] = {
            "count": len(threat_papers),
            "elapsed_ms": 0,
        }

        # ================================================================
        # Final stats
        # ================================================================
        stage_stats["total_elapsed_ms"] = round((time.time() - t_start) * 1000)

        logger.info(
            f"[Funnel] Complete: {len(expanded_queries)} queries → "
            f"{len(recall_papers)} scored → {len(threat_papers)} threats "
            f"({stage_stats['total_elapsed_ms']}ms total)"
        )

        return {
            "expanded_queries": expanded_queries,
            "recall_papers": recall_papers,
            "threat_papers": threat_papers,
            "stage_stats": stage_stats,
        }
