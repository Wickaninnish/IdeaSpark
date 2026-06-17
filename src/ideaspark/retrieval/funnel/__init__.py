"""Funnel Retrieval Architecture for IdeaSpark.

7-stage funnel pipeline:
  Stage 1: Multi-Query Expansion
  Stage 2: Broad Recall (50-300 papers)
  Stage 3: Deduplication
  Stage 4: Multi-View Scoring (6 views, no LLM)
  Stage 5: Cheap LLM Threat Scoring (batched fast-model)
  Stage 6: Top Threat Paper Selection (3-10 papers)
  Stage 7: R1 Deep Audit (existing FinalAuditor enhanced)
"""

from ideaspark.retrieval.funnel.query_expander import QueryExpander
from ideaspark.retrieval.funnel.broad_recall import BroadRecaller
from ideaspark.retrieval.funnel.deduplicator import Deduplicator
from ideaspark.retrieval.funnel.multi_view_scorer import MultiViewScorer
from ideaspark.retrieval.funnel.threat_scorer import ThreatScorer
from ideaspark.retrieval.funnel.funnel_coordinator import FunnelCoordinator

__all__ = [
    "QueryExpander",
    "BroadRecaller",
    "Deduplicator",
    "MultiViewScorer",
    "ThreatScorer",
    "FunnelCoordinator",
]
