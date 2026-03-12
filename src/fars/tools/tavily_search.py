"""Tavily API client for paper search."""

import hashlib
import logging
import re
from typing import Optional

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from fars.config.settings import get_settings
from fars.models import Paper

logger = logging.getLogger(__name__)


class TavilyClient:
    """Client for Tavily Search API - alternative to Semantic Scholar."""
    
    BASE_URL = "https://api.tavily.com"
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize Tavily client.
        
        Args:
            api_key: Tavily API key (defaults to settings)
        """
        settings = get_settings()
        self.api_key = api_key or settings.tavily_api_key
        
        if not self.api_key:
            raise ValueError("Tavily API key is required. Set TAVILY_API_KEY in .env")
        
        self.client = httpx.Client(
            base_url=self.BASE_URL,
            timeout=30.0,
        )
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_random_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type(httpx.HTTPStatusError),
        reraise=True,
    )
    def search_papers(
        self,
        query: str,
        max_results: int = 10,
        search_depth: str = "advanced",
        include_domains: Optional[list[str]] = None,
    ) -> list[Paper]:
        """
        Search for academic papers using Tavily.
        
        Args:
            query: Search query
            max_results: Maximum number of results
            search_depth: "basic" or "advanced"
            include_domains: List of domains to search (default: academic sites)
            
        Returns:
            List of Paper objects
        """
        # Default to academic domains
        if include_domains is None:
            include_domains = [
                "arxiv.org",
                "semanticscholar.org",
                "scholar.google.com",
                "ieee.org",
                "acm.org",
                "springer.com",
                "sciencedirect.com",
                "mdpi.com",
                "researchgate.net",
            ]
        
        payload = {
            "api_key": self.api_key,
            "query": query,
            "search_depth": search_depth,
            "max_results": max_results,
            "include_domains": include_domains,
            "include_answer": False,
            "include_raw_content": False,
        }
        
        logger.info(f"Tavily search: query='{query}', max_results={max_results}")
        
        response = self.client.post("/search", json=payload)
        response.raise_for_status()
        data = response.json()
        
        papers = []
        for i, result in enumerate(data.get("results", [])):
            paper = self._parse_result(result, i)
            if paper:
                papers.append(paper)
        
        logger.info(f"Tavily found {len(papers)} papers")
        return papers
    
    def search_building_extraction_papers(
        self,
        year_start: int = 2021,
        limit: int = 50,
    ) -> list[Paper]:
        """
        Search for building extraction papers.
        
        Args:
            year_start: Start year for filtering
            limit: Maximum number of papers
            
        Returns:
            List of Paper objects
        """
        queries = [
            f"building extraction remote sensing deep learning {year_start}-2026",
            f"building segmentation satellite imagery neural network {year_start}",
            f"building footprint detection CNN transformer",
            f"urban building mapping semantic segmentation",
        ]
        
        all_papers = []
        seen_urls = set()
        
        for query in queries:
            if len(all_papers) >= limit:
                break
            
            try:
                papers = self.search_papers(
                    query=query,
                    max_results=min(15, limit - len(all_papers)),
                )
                
                for paper in papers:
                    if paper.url not in seen_urls:
                        seen_urls.add(paper.url)
                        all_papers.append(paper)
                        
            except Exception as e:
                logger.warning(f"Tavily search failed for '{query}': {e}")
                continue
        
        return all_papers[:limit]
    
    def _parse_result(self, result: dict, index: int) -> Optional[Paper]:
        """Parse Tavily result into Paper object."""
        title = result.get("title", "")
        url = result.get("url", "")
        content = result.get("content", "")
        
        if not title or not url:
            return None
        
        # Try to extract year from URL or content
        year = self._extract_year(url, content)
        
        # Generate unique paper_id from URL hash
        paper_id = self._extract_arxiv_id(url) or self._generate_id(url)
        
        # Use content as abstract (Tavily provides snippets)
        abstract = content[:1000] if content else ""
        
        return Paper(
            paper_id=paper_id,
            title=title,
            authors=[],  # Tavily doesn't provide author info directly
            abstract=abstract,
            venue=self._extract_venue(url),
            year=year,
            citation_count=0,
            url=url,
            pdf_url=self._extract_pdf_url(url),
            tldr=content[:200] if content else None,
        )
    
    def _generate_id(self, url: str) -> str:
        """Generate unique ID from URL hash."""
        url_hash = hashlib.md5(url.encode()).hexdigest()[:12]
        return f"tavily_{url_hash}"
    
    def _extract_year(self, url: str, content: str) -> int:
        """Extract publication year from URL or content."""
        # Try arXiv format: arxiv.org/abs/2301.xxxxx
        arxiv_match = re.search(r'arxiv\.org/(?:abs|pdf)/(\d{2})\d{2}\.', url)
        if arxiv_match:
            year_prefix = int(arxiv_match.group(1))
            return 2000 + year_prefix if year_prefix < 50 else 1900 + year_prefix
        
        # Try to find year in content
        year_match = re.search(r'\b(202[0-6]|201[0-9])\b', content)
        if year_match:
            return int(year_match.group(1))
        
        return 0
    
    def _extract_arxiv_id(self, url: str) -> Optional[str]:
        """Extract arXiv ID from URL."""
        match = re.search(r'arxiv\.org/(?:abs|pdf)/(\d+\.\d+)', url)
        if match:
            return f"arXiv:{match.group(1)}"
        return None
    
    def _extract_venue(self, url: str) -> str:
        """Extract venue/source from URL."""
        if "arxiv.org" in url:
            return "arXiv"
        elif "ieee.org" in url:
            return "IEEE"
        elif "acm.org" in url:
            return "ACM"
        elif "springer.com" in url:
            return "Springer"
        elif "sciencedirect.com" in url:
            return "ScienceDirect"
        elif "mdpi.com" in url:
            return "MDPI"
        elif "semanticscholar.org" in url:
            return "Semantic Scholar"
        return ""
    
    def _extract_pdf_url(self, url: str) -> Optional[str]:
        """Try to construct PDF URL for arXiv papers."""
        if "arxiv.org/abs/" in url:
            return url.replace("/abs/", "/pdf/") + ".pdf"
        elif "arxiv.org/pdf/" in url and not url.endswith(".pdf"):
            return url + ".pdf"
        return None
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.client.close()
    
    def close(self):
        """Close the HTTP client."""
        self.client.close()
