"""arXiv API client for frontier paper search.

arXiv is the primary source for cutting-edge preprints, especially in:
- Foundation Models
- Diffusion Models
- Multimodal LLMs (MLLM)
- Remote Sensing Foundation Models

No API key required. Uses the official `arxiv` Python library.
"""

import logging
import re
from typing import Optional

import arxiv

from ideaspark.config.settings import get_settings
from ideaspark.models import Paper

logger = logging.getLogger(__name__)


class ArxivClient:
    """Client for arXiv paper search.

    Features:
    - No API key required
    - Access to latest preprints (often days before Semantic Scholar indexes them)
    - Category filtering (cs.CV, cs.AI, cs.LG, etc.)
    - Sorted by relevance or submission date
    """

    def __init__(self):
        """Initialize arXiv client."""
        settings = get_settings()
        self.max_results = settings.arxiv_max_results
        self.categories = settings.arxiv_categories

    def search_papers(
        self,
        query: str,
        limit: Optional[int] = None,
        categories: Optional[list[str]] = None,
        sort_by: str = "relevance",
    ) -> list[Paper]:
        """
        Search for papers on arXiv.

        Args:
            query: Search query string
            limit: Maximum number of results (defaults to settings.arxiv_max_results)
            categories: arXiv categories to filter (e.g. ["cs.CV", "cs.AI"])
            sort_by: Sort criterion - "relevance" or "submittedDate"

        Returns:
            List of Paper objects
        """
        limit = limit or self.max_results
        categories = categories or self.categories

        # Build category filter into query if specified
        if categories:
            cat_filter = " OR ".join(f"cat:{cat}" for cat in categories)
            full_query = f"({query}) AND ({cat_filter})"
        else:
            full_query = query

        # Map sort option
        sort_criterion = (
            arxiv.SortCriterion.Relevance
            if sort_by == "relevance"
            else arxiv.SortCriterion.SubmittedDate
        )

        logger.info(
            f"arXiv searching: query='{query}', categories={categories}, "
            f"limit={limit}, sort={sort_by}"
        )

        try:
            client = arxiv.Client(num_retries=1, delay_seconds=2.0)
            search = arxiv.Search(
                query=full_query,
                max_results=limit,
                sort_by=sort_criterion,
                sort_order=arxiv.SortOrder.Descending,
            )

            papers = []
            for result in client.results(search):
                paper = self._parse_result(result)
                if paper:
                    papers.append(paper)

            logger.info(f"arXiv found {len(papers)} papers")
            return papers

        except Exception as e:
            logger.error(f"arXiv search failed: {e}")
            return []

    def search_recent(
        self,
        query: str,
        limit: int = 10,
        categories: Optional[list[str]] = None,
    ) -> list[Paper]:
        """
        Search for the most recent papers (sorted by submission date).

        Useful for tracking emerging trends and frontier research.

        Args:
            query: Search query string
            limit: Maximum number of results
            categories: arXiv categories to filter

        Returns:
            List of Paper objects sorted by newest first
        """
        return self.search_papers(
            query=query,
            limit=limit,
            categories=categories,
            sort_by="submittedDate",
        )

    def _parse_result(self, result) -> Optional[Paper]:
        """Parse arxiv.Result into Paper object."""
        try:
            # Extract arXiv ID
            arxiv_id = result.entry_id.split("/abs/")[-1] if result.entry_id else ""
            # Remove version suffix for cleaner ID
            arxiv_id_clean = re.sub(r"v\d+$", "", arxiv_id)
            paper_id = f"arXiv:{arxiv_id_clean}"

            # Authors
            authors = [author.name for author in result.authors[:10]]

            # Year from published date
            year = result.published.year if result.published else 0

            # Venue: use primary category
            venue = f"arXiv ({result.primary_category})" if result.primary_category else "arXiv"

            # Abstract
            abstract = result.summary or ""
            # Clean up newlines in abstract
            abstract = abstract.replace("\n", " ").strip()

            # PDF URL
            pdf_url = result.pdf_url

            # URL
            url = result.entry_id or ""

            return Paper(
                paper_id=paper_id,
                title=result.title or "",
                authors=authors,
                abstract=abstract,
                venue=venue,
                year=year,
                citation_count=0,  # arXiv doesn't provide citation counts
                url=url,
                pdf_url=pdf_url,
                tldr=abstract[:200] if abstract else None,
            )

        except Exception as e:
            logger.warning(f"Failed to parse arXiv result: {e}")
            return None

    def close(self):
        """Close client (no-op for arXiv, included for interface consistency)."""
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
