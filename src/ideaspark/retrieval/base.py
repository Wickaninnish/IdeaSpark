"""Base Retriever abstraction for IdeaSpark Four-Layer Knowledge Architecture.

Defines the unified interface that all retrievers (Academic, Code, Web, Memory)
must implement. Each retriever internally handles routing, fallback, retry,
caching, and confidence scoring.
"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional

logger = logging.getLogger(__name__)


class BackendStatus(str, Enum):
    """Status of a retrieval backend."""
    AVAILABLE = "available"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"


@dataclass
class BackendInfo:
    """Information about a retrieval backend.

    Attributes:
        name: Backend identifier (e.g. "semantic_scholar", "openalex")
        status: Current availability status
        requires_key: Whether an API key is required
        has_key: Whether the API key is currently configured
        priority: Lower number = higher priority (tried first)
        description: Human-readable description
    """
    name: str
    status: BackendStatus
    requires_key: bool = False
    has_key: bool = True
    priority: int = 10
    description: str = ""


@dataclass
class RetrievalItem:
    """A single retrieval result item.

    Attributes:
        title: Title/heading of the result
        content: Main text content (abstract, snippet, etc.)
        url: Link to the source
        metadata: Additional structured data
        confidence: Confidence score (0-1) for this result
        source: Which backend produced this result
    """
    title: str
    content: str
    url: str = ""
    metadata: dict = field(default_factory=dict)
    confidence: float = 1.0
    source: str = ""


@dataclass
class RetrievalResult:
    """Result of a retrieval operation.

    Attributes:
        items: List of retrieved items
        query: The original query
        backend_used: Which backend(s) actually provided results
        fallback_chain: List of backends tried (in order)
        cached: Whether the result came from cache
        timestamp: When the retrieval was performed
        total_time_ms: Time taken in milliseconds
    """
    items: list[RetrievalItem] = field(default_factory=list)
    query: str = ""
    backend_used: str = ""
    fallback_chain: list[str] = field(default_factory=list)
    cached: bool = False
    timestamp: datetime = field(default_factory=datetime.now)
    total_time_ms: float = 0.0

    @property
    def is_empty(self) -> bool:
        """Whether no results were found."""
        return len(self.items) == 0

    @property
    def top_confidence(self) -> float:
        """Highest confidence score among results."""
        if not self.items:
            return 0.0
        return max(item.confidence for item in self.items)

    @property
    def count(self) -> int:
        """Number of results."""
        return len(self.items)


class BaseRetriever(ABC):
    """Abstract base class for all retrievers.

    Each retriever encapsulates:
    1. Route: select the best backend for the current query context
    2. Fallback: if primary backend fails, try next in chain
    3. Retry: automatic retry with backoff on transient failures
    4. Cache: optionally cache results in local vector store
    5. Confidence Scoring: assign quality scores to results

    Subclasses must implement:
    - retrieve(): the main retrieval logic
    - get_backends(): report available backends and their status
    """

    def __init__(self, name: str):
        """
        Initialize the retriever.

        Args:
            name: Retriever name for logging (e.g. "AcademicRetriever")
        """
        self.name = name
        self._logger = logging.getLogger(f"{__name__}.{name}")

    @abstractmethod
    def retrieve(self, query: str, **kwargs) -> RetrievalResult:
        """
        Execute a retrieval operation.

        Internally handles backend selection, fallback, caching, and scoring.

        Args:
            query: The search query
            **kwargs: Additional parameters (limit, filters, etc.)

        Returns:
            RetrievalResult with items and metadata
        """
        pass

    @abstractmethod
    def get_backends(self) -> list[BackendInfo]:
        """
        Report available backends and their current status.

        Returns:
            List of BackendInfo describing each backend's status
        """
        pass

    def is_available(self) -> bool:
        """Check if at least one backend is available."""
        backends = self.get_backends()
        return any(
            b.status in (BackendStatus.AVAILABLE, BackendStatus.DEGRADED)
            for b in backends
        )

    def get_primary_backend(self) -> Optional[BackendInfo]:
        """Get the highest priority available backend."""
        backends = self.get_backends()
        available = [
            b for b in backends
            if b.status in (BackendStatus.AVAILABLE, BackendStatus.DEGRADED)
        ]
        if not available:
            return None
        available.sort(key=lambda b: b.priority)
        return available[0]

    def _log_fallback(self, from_backend: str, to_backend: str, reason: str):
        """Log a fallback event."""
        self._logger.warning(
            f"[{self.name}] Fallback: {from_backend} → {to_backend} "
            f"(reason: {reason})"
        )

    def _log_retrieval(self, backend: str, query: str, count: int, time_ms: float):
        """Log a successful retrieval."""
        self._logger.info(
            f"[{self.name}] Retrieved {count} results from {backend} "
            f"for '{query[:50]}...' in {time_ms:.0f}ms"
        )
