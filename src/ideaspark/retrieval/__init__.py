"""Retrieval layer for IdeaSpark Four-Layer Knowledge Architecture.

This package provides unified Retriever abstractions that handle:
- Route: select the best backend for the current query
- Fallback: graceful degradation when backends fail
- Retry: automatic retry with exponential backoff
- Cache: local vector store caching for repeated queries
- Confidence Scoring: rate the quality/reliability of results

Layers:
- Layer 1: MemoryRetriever (persistent research memory)
- Layer 2: AcademicRetriever (Semantic Scholar → OpenAlex → arXiv)
- Layer 3: CodeRetriever (Papers With Code → GitHub)
- Layer 4: WebRetriever (Tavily → DuckDuckGo → trafilatura)
"""

from ideaspark.retrieval.base import BaseRetriever, BackendInfo, RetrievalResult

__all__ = [
    "BaseRetriever",
    "BackendInfo",
    "RetrievalResult",
]
