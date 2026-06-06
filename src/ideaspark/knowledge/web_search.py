"""
Web Search Fallback Module (CRAG)

When local vector store retrieval quality is poor (INCORRECT/AMBIGUOUS action),
uses Tavily API to search for academic information as a supplement.

Results are formatted to be compatible with IdeaSpark's paper retrieval format.
"""

import logging
from typing import List, Dict

from ideaspark.config.settings import get_settings

logger = logging.getLogger(__name__)


class WebSearcher:
    """Web search fallback for CRAG when local retrieval is insufficient.
    
    Uses Tavily API to search for academic papers and research information,
    formatting results to be compatible with IdeaSpark's paper dict format.
    """

    def __init__(self):
        """Initialize WebSearcher with settings."""
        self.settings = get_settings()
        self._tavily_client = None

    def _get_tavily_client(self):
        """Lazy-initialize Tavily client."""
        if self._tavily_client is None:
            api_key = self.settings.tavily_api_key
            if not api_key:
                logger.warning("[WebSearcher] Tavily API key not configured")
                return None

            try:
                from tavily import TavilyClient
                self._tavily_client = TavilyClient(api_key=api_key)
            except ImportError:
                logger.warning(
                    "[WebSearcher] tavily-python not installed. "
                    "Install with: pip install tavily-python"
                )
                return None
            except Exception as e:
                logger.warning(f"[WebSearcher] Tavily initialization failed: {e}")
                return None

        return self._tavily_client

    def search(self, query: str, max_results: int = 5) -> List[Dict]:
        """
        Search for academic information using Tavily API.

        Args:
            query: Search query (research topic or painpoint)
            max_results: Maximum number of results to return

        Returns:
            List of paper-compatible dicts with keys:
            - paper_id: Unique identifier
            - document: Full text content
            - metadata: {title, venue, year, url, source}
            - similarity: Placeholder score (0.5 for web results)
            - distance: Placeholder distance (0.5 for web results)
        """
        client = self._get_tavily_client()
        if client is None:
            logger.info("[WebSearcher] Tavily client unavailable, returning empty results")
            return []

        # Enhance query for academic search
        academic_query = f"academic research paper: {query}"

        try:
            response = client.search(
                query=academic_query,
                max_results=max_results,
                search_depth="advanced",
                include_answer=False,
            )

            results = []
            for i, item in enumerate(response.get("results", [])):
                content = item.get("content", "")
                title = item.get("title", "Web Search Result")
                url = item.get("url", "")

                if not content:
                    continue

                # Format as IdeaSpark paper-compatible dict
                paper_dict = {
                    "paper_id": f"web_search_{i}",
                    "document": f"Title: {title}\n\n{content}",
                    "metadata": {
                        "title": title,
                        "venue": "Web Search",
                        "year": 0,
                        "citation_count": 0,
                        "url": url,
                        "source": "tavily_web_search",
                    },
                    "distance": 0.5,
                    "similarity": 0.5,
                }
                results.append(paper_dict)

            logger.info(f"[WebSearcher] Retrieved {len(results)} results from Tavily")
            return results

        except Exception as e:
            logger.error(f"[WebSearcher] Tavily search failed: {e}")
            return []

    def search_for_painpoint(self, painpoint_desc: str, domain: str = "") -> List[Dict]:
        """
        Search specifically for a research painpoint, with domain context.

        Args:
            painpoint_desc: Pain point description
            domain: Research domain for context

        Returns:
            List of paper-compatible dicts
        """
        if domain:
            query = f"{domain}: {painpoint_desc}"
        else:
            query = painpoint_desc

        return self.search(query)
