"""DuckDuckGo Search Client for IdeaSpark.

Provides free web search with no API key requirement.
Acts as a fallback for Tavily when no API key is configured,
ensuring the system can always perform web searches.

Uses the `duckduckgo-search` library.
"""

import logging
from typing import Optional

from ideaspark.config.settings import get_settings

logger = logging.getLogger(__name__)


class DuckDuckGoClient:
    """DuckDuckGo web search client.

    Features:
    - No API key required
    - Free unlimited searches
    - Good coverage of technical blogs, discussions, and academic content
    - Serves as Tavily fallback for zero-config operation
    """

    def __init__(self):
        """Initialize DuckDuckGo client."""
        settings = get_settings()
        self.max_results = settings.duckduckgo_max_results
        self.enabled = settings.duckduckgo_enabled

    def search(
        self,
        query: str,
        max_results: Optional[int] = None,
        region: str = "wt-wt",
        time_range: Optional[str] = None,
    ) -> list[dict]:
        """
        Perform a web search using DuckDuckGo.

        Args:
            query: Search query string
            max_results: Maximum number of results (defaults to settings)
            region: Region for results (default: worldwide)
            time_range: Time filter - "d" (day), "w" (week), "m" (month), "y" (year)

        Returns:
            List of result dicts with keys: title, url, snippet
        """
        if not self.enabled:
            logger.info("DuckDuckGo search is disabled")
            return []

        max_results = max_results or self.max_results

        logger.info(f"DuckDuckGo searching: query='{query}', max_results={max_results}")

        try:
            from ddgs import DDGS

            results = []
            with DDGS() as ddgs:
                # 兼容适配：新版 ddgs 使用 query 位置参数，旧版使用 keywords 关键字参数
                try:
                    search_results = ddgs.text(
                        query,
                        region=region,
                        timelimit=time_range,
                        max_results=max_results,
                    )
                except TypeError:
                    # 旧版 ddgs 使用 keywords 关键字参数
                    search_results = ddgs.text(
                        keywords=query,
                        region=region,
                        timelimit=time_range,
                        max_results=max_results,
                    )
                for r in search_results:
                    results.append({
                        "title": r.get("title", ""),
                        "url": r.get("href", ""),
                        "snippet": r.get("body", ""),
                    })

            logger.info(f"DuckDuckGo found {len(results)} results (backend: ddgs)")
            return results

        except ImportError:
            logger.error(
                "ddgs not installed. "
                "Install with: pip install ddgs"
            )
            return []
        except Exception as e:
            logger.error(f"DuckDuckGo search failed: {e}")
            return []

    def search_academic(
        self,
        query: str,
        max_results: Optional[int] = None,
    ) -> list[dict]:
        """
        Search for academic content using DuckDuckGo.

        Appends academic site keywords to improve result quality.

        Args:
            query: Search query string
            max_results: Maximum number of results

        Returns:
            List of result dicts with keys: title, url, snippet
        """
        academic_query = f"{query} site:arxiv.org OR site:scholar.google.com OR site:semanticscholar.org"
        return self.search(query=academic_query, max_results=max_results)

    def search_technical(
        self,
        query: str,
        max_results: Optional[int] = None,
    ) -> list[dict]:
        """
        Search for technical content (blogs, tutorials, discussions).

        Args:
            query: Search query string
            max_results: Maximum number of results

        Returns:
            List of result dicts
        """
        tech_query = f"{query} site:github.com OR site:medium.com OR site:stackoverflow.com"
        return self.search(query=tech_query, max_results=max_results)

    def close(self):
        """Close client (no-op, included for interface consistency)."""
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
