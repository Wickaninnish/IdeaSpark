"""Content Extractor using trafilatura.

Provides clean text extraction from web pages, optimized for LLM consumption.
Removes ads, navigation, sidebars and preserves semantic structure.

Used as:
1. Universal Content Extractor for web search results
2. Companion to DuckDuckGo (which returns URLs, not full content)
3. Cleaner alternative to BeautifulSoup/newspaper3k for LLM pipelines
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)


class ContentExtractor:
    """Web content extractor using trafilatura.

    Features:
    - Removes ads, navigation, sidebars
    - Preserves semantic structure (headings, paragraphs, lists)
    - Outputs clean text suitable for LLM consumption
    - Handles diverse web page layouts
    - Low token waste compared to raw HTML
    """

    def __init__(self, max_length: int = 5000):
        """
        Initialize content extractor.

        Args:
            max_length: Maximum characters to extract per page
        """
        self.max_length = max_length

    def extract_from_url(self, url: str) -> Optional[str]:
        """
        Extract main content from a URL.

        Args:
            url: Web page URL to extract content from

        Returns:
            Extracted text content, or None if extraction fails
        """
        # Normalize arXiv URLs before extraction
        if "arxiv.org" in url:
            from ideaspark.knowledge.pdf_parser import normalize_arxiv_url
            url = normalize_arxiv_url(url)

        logger.info(f"Extracting content from: {url}")

        try:
            import trafilatura

            # Download the page
            downloaded = trafilatura.fetch_url(url)
            if not downloaded:
                logger.warning(f"Failed to download: {url}")
                return None

            # Extract main content
            text = trafilatura.extract(
                downloaded,
                include_comments=False,
                include_tables=True,
                include_links=False,
                output_format="txt",
                favor_precision=True,
            )

            if not text:
                logger.warning(f"No content extracted from: {url}")
                return None

            # Truncate if too long
            if len(text) > self.max_length:
                text = text[: self.max_length] + "\n... [内容已截断]"

            logger.info(f"Extracted {len(text)} chars from {url}")
            return text

        except ImportError:
            logger.error(
                "trafilatura not installed. Install with: pip install trafilatura"
            )
            return None
        except Exception as e:
            logger.error(f"Content extraction failed for {url}: {e}")
            return None

    def extract_from_html(self, html: str, url: Optional[str] = None) -> Optional[str]:
        """
        Extract main content from raw HTML string.

        Args:
            html: Raw HTML content
            url: Optional URL for context (helps trafilatura's heuristics)

        Returns:
            Extracted text content, or None if extraction fails
        """
        try:
            import trafilatura

            text = trafilatura.extract(
                html,
                url=url,
                include_comments=False,
                include_tables=True,
                include_links=False,
                output_format="txt",
                favor_precision=True,
            )

            if text and len(text) > self.max_length:
                text = text[: self.max_length] + "\n... [内容已截断]"

            return text

        except ImportError:
            logger.error("trafilatura not installed.")
            return None
        except Exception as e:
            logger.error(f"HTML extraction failed: {e}")
            return None

    def extract_batch(self, urls: list[str]) -> list[dict]:
        """
        Extract content from multiple URLs.

        Args:
            urls: List of URLs to extract

        Returns:
            List of dicts with keys: url, content, success
        """
        results = []
        for url in urls:
            content = self.extract_from_url(url)
            results.append({
                "url": url,
                "content": content or "",
                "success": content is not None,
            })
        return results

    def close(self):
        """Close extractor (no-op, included for interface consistency)."""
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
