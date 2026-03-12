"""Semantic Scholar API client for paper search."""

import logging
import time
from typing import Optional

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    wait_random_exponential,
)

from fars.config.settings import get_settings
from fars.models import Paper

logger = logging.getLogger(__name__)


class SemanticScholarClient:
    """Client for Semantic Scholar API."""
    
    SEARCH_ENDPOINT = "/paper/search"
    PAPER_ENDPOINT = "/paper/{paper_id}"
    RECOMMENDATIONS_ENDPOINT = "/recommendations/v1/papers"
    
    # 公共API速率限制: �?00请求/5分钟
    REQUEST_INTERVAL = 3.5  # 每次请求间隔秒数（保守值）
    
    DEFAULT_FIELDS = [
        "paperId",
        "title",
        "abstract",
        "authors",
        "venue",
        "year",
        "citationCount",
        "url",
        "openAccessPdf",
        "tldr",
    ]
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        """
        Initialize Semantic Scholar client.
        
        Args:
            api_key: API key (defaults to settings)
            base_url: API base URL (defaults to settings)
        """
        settings = get_settings()
        self.api_key = api_key or settings.semantic_scholar_api_key
        self.base_url = base_url or settings.semantic_scholar_base_url
        self._last_request_time = 0.0
        
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["x-api-key"] = self.api_key
            self.REQUEST_INTERVAL = 0.5  # 有API Key时可以更�?
        
        self.client = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=30.0,
        )
    
    def _wait_for_rate_limit(self):
        """确保请求间隔符合速率限制"""
        elapsed = time.time() - self._last_request_time
        if elapsed < self.REQUEST_INTERVAL:
            sleep_time = self.REQUEST_INTERVAL - elapsed
            logger.debug(f"Rate limiting: sleeping {sleep_time:.1f}s")
            time.sleep(sleep_time)
        self._last_request_time = time.time()
    
    @retry(
        stop=stop_after_attempt(5),
        wait=wait_random_exponential(multiplier=2, min=5, max=120),
        retry=retry_if_exception_type(httpx.HTTPStatusError),
        reraise=True,
    )
    def search_papers(
        self,
        query: str,
        fields: Optional[list[str]] = None,
        year: Optional[str] = None,
        venue: Optional[list[str]] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Paper]:
        """
        Search for papers matching a query.
        
        Args:
            query: Search query string
            fields: Fields to return (defaults to DEFAULT_FIELDS)
            year: Year filter (e.g., "2021-2026")
            venue: List of venue names to filter
            limit: Maximum number of results
            offset: Offset for pagination
            
        Returns:
            List of Paper objects
        """
        fields = fields or self.DEFAULT_FIELDS
        
        params = {
            "query": query,
            "fields": ",".join(fields),
            "limit": min(limit, 100),  # API max is 100
            "offset": offset,
        }
        
        if year:
            params["year"] = year
        
        logger.info(f"Searching papers: query='{query}', year={year}, limit={limit}")
        
        self._wait_for_rate_limit()
        
        try:
            response = self.client.get(self.SEARCH_ENDPOINT, params=params)
            response.raise_for_status()
            data = response.json()
            
            papers = []
            for item in data.get("data", []):
                paper = self._parse_paper(item)
                
                # Filter by venue if specified
                if venue and paper.venue:
                    venue_match = any(
                        v.lower() in paper.venue.lower() for v in venue
                    )
                    if not venue_match:
                        continue
                
                papers.append(paper)
            
            logger.info(f"Found {len(papers)} papers")
            return papers
            
        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error searching papers: {e.response.status_code}")
            if e.response.status_code == 429:
                logger.warning("Rate limited by Semantic Scholar")
            raise
    
    @retry(
        stop=stop_after_attempt(5),
        wait=wait_random_exponential(multiplier=2, min=5, max=120),
        retry=retry_if_exception_type(httpx.HTTPStatusError),
        reraise=True,
    )
    def get_paper(self, paper_id: str, fields: Optional[list[str]] = None) -> Paper:
        """
        Get details for a specific paper.
        
        Args:
            paper_id: Semantic Scholar paper ID
            fields: Fields to return
            
        Returns:
            Paper object
        """
        fields = fields or self.DEFAULT_FIELDS
        
        endpoint = self.PAPER_ENDPOINT.format(paper_id=paper_id)
        params = {"fields": ",".join(fields)}
        
        self._wait_for_rate_limit()
        
        response = self.client.get(endpoint, params=params)
        response.raise_for_status()
        data = response.json()
        
        return self._parse_paper(data)
    
    @retry(
        stop=stop_after_attempt(5),
        wait=wait_random_exponential(multiplier=2, min=5, max=120),
        retry=retry_if_exception_type(httpx.HTTPStatusError),
        reraise=True,
    )
    def find_similar_papers(
        self,
        paper_id: str,
        limit: int = 10,
    ) -> list[Paper]:
        """
        Find papers similar to a given paper.
        
        Args:
            paper_id: Semantic Scholar paper ID
            limit: Maximum number of similar papers
            
        Returns:
            List of similar Paper objects
        """
        # Use recommendations endpoint
        payload = {
            "positivePaperIds": [paper_id],
            "fields": ",".join(self.DEFAULT_FIELDS),
        }
        
        self._wait_for_rate_limit()
        
        response = self.client.post(
            self.RECOMMENDATIONS_ENDPOINT,
            json=payload,
            params={"limit": limit},
        )
        response.raise_for_status()
        data = response.json()
        
        papers = []
        for item in data.get("recommendedPapers", []):
            papers.append(self._parse_paper(item))
        
        return papers
    
    def search_building_extraction_papers(
        self,
        year_start: int = 2021,
        year_end: int = 2026,
        limit: int = 50,
    ) -> list[Paper]:
        """
        Search for building extraction papers from top venues.
        
        Args:
            year_start: Start year
            year_end: End year
            limit: Maximum number of papers
            
        Returns:
            List of Paper objects
        """
        settings = get_settings()
        
        # Search queries for building extraction
        queries = [
            "building extraction remote sensing deep learning",
            "building segmentation satellite imagery",
            "building footprint detection",
            "urban building mapping neural network",
        ]
        
        year_range = f"{year_start}-{year_end}"
        all_papers = []
        seen_ids = set()
        
        for i, query in enumerate(queries):
            if len(all_papers) >= limit:
                break
            
            logger.info(f"Query {i+1}/{len(queries)}: {query}")
            
            try:
                papers = self.search_papers(
                    query=query,
                    year=year_range,
                    venue=settings.top_venues,
                    limit=min(15, limit - len(all_papers)),  # 减少每次请求�?
                )
                
                for paper in papers:
                    if paper.paper_id not in seen_ids:
                        seen_ids.add(paper.paper_id)
                        all_papers.append(paper)
                
                logger.info(f"Total papers collected: {len(all_papers)}")
                
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 429:
                    logger.warning(f"Rate limited, waiting 60s before retry...")
                    time.sleep(60)
                    continue
                raise
        
        # Sort by citation count
        all_papers.sort(key=lambda p: p.citation_count, reverse=True)
        
        return all_papers[:limit]
    
    def _parse_paper(self, data: dict) -> Paper:
        """Parse API response into Paper object."""
        authors = []
        for author in data.get("authors", []):
            if isinstance(author, dict):
                authors.append(author.get("name", "Unknown"))
            else:
                authors.append(str(author))
        
        pdf_url = None
        if data.get("openAccessPdf"):
            pdf_url = data["openAccessPdf"].get("url")
        
        tldr = None
        if data.get("tldr"):
            tldr = data["tldr"].get("text")
        
        return Paper(
            paper_id=data.get("paperId", ""),
            title=data.get("title", ""),
            authors=authors,
            abstract=data.get("abstract", "") or "",
            venue=data.get("venue", "") or "",
            year=data.get("year", 0) or 0,
            citation_count=data.get("citationCount", 0) or 0,
            url=data.get("url", ""),
            pdf_url=pdf_url,
            tldr=tldr,
        )
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.client.close()
    
    def close(self):
        """Close the HTTP client."""
        self.client.close()
