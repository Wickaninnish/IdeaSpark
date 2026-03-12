"""Paper crawler for building knowledge base."""

import json
import logging
from pathlib import Path
from typing import Optional, Union

from rich.progress import Progress, SpinnerColumn, TextColumn

from fars.config.settings import get_settings
from fars.knowledge.vectorstore import VectorStore
from fars.models import Paper
from fars.tools.semantic_scholar import SemanticScholarClient
from fars.tools.tavily_search import TavilyClient

logger = logging.getLogger(__name__)


class PaperCrawler:
    """Crawler for fetching and indexing papers."""
    
    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
    ):
        """
        Initialize the paper crawler.
        
        Args:
            vector_store: Vector store for indexing
        """
        self.vector_store = vector_store or VectorStore()
        self.settings = get_settings()
        self._ss_client: Optional[SemanticScholarClient] = None
        self._tavily_client: Optional[TavilyClient] = None
    
    def _get_search_client(self) -> Union[SemanticScholarClient, TavilyClient]:
        """Get the appropriate search client based on settings."""
        provider = self.settings.paper_search_provider.lower()
        
        # Auto mode: prefer Tavily if API key is set
        if provider == "auto":
            if self.settings.tavily_api_key:
                provider = "tavily"
            else:
                provider = "semantic_scholar"
        
        if provider == "tavily":
            if not self._tavily_client:
                if not self.settings.tavily_api_key:
                    raise ValueError("Tavily API key required. Set TAVILY_API_KEY in .env")
                self._tavily_client = TavilyClient()
            return self._tavily_client
        else:
            if not self._ss_client:
                self._ss_client = SemanticScholarClient()
            return self._ss_client
    
    def crawl_and_index(
        self,
        limit: int = 50,
        year_start: Optional[int] = None,
        year_end: Optional[int] = None,
    ) -> int:
        """
        Crawl papers and index them in the vector store.
        
        Args:
            limit: Maximum number of papers to fetch
            year_start: Start year for papers
            year_end: End year for papers
            
        Returns:
            Number of papers indexed
        """
        year_start = year_start or self.settings.paper_year_start
        year_end = year_end or self.settings.paper_year_end
        
        client = self._get_search_client()
        provider_name = "Tavily" if isinstance(client, TavilyClient) else "Semantic Scholar"
        
        logger.info(
            f"Starting paper crawl: provider={provider_name}, limit={limit}, years={year_start}-{year_end}"
        )
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
        ) as progress:
            # Fetch papers
            task = progress.add_task(f"Fetching papers from {provider_name}...", total=None)
            
            papers = client.search_building_extraction_papers(
                year_start=year_start,
                limit=limit,
            )
            
            progress.update(task, description=f"Found {len(papers)} papers")
            
            # Save paper metadata
            self._save_paper_metadata(papers)
            
            # Index in vector store
            progress.update(task, description="Indexing papers in vector store...")
            indexed = self.vector_store.add_papers(papers)
            
            progress.update(task, description=f"Indexed {indexed} new papers")
        
        logger.info(f"Crawl complete: {indexed} papers indexed")
        return indexed
    
    def _save_paper_metadata(self, papers: list[Paper]) -> None:
        """Save paper metadata to JSON files."""
        papers_dir = self.settings.papers_dir
        papers_dir.mkdir(parents=True, exist_ok=True)
        
        # Save individual papers
        for paper in papers:
            paper_file = papers_dir / f"{paper.paper_id}.json"
            with open(paper_file, "w", encoding="utf-8") as f:
                json.dump({
                    "paper_id": paper.paper_id,
                    "title": paper.title,
                    "authors": paper.authors,
                    "abstract": paper.abstract,
                    "venue": paper.venue,
                    "year": paper.year,
                    "citation_count": paper.citation_count,
                    "url": paper.url,
                    "pdf_url": paper.pdf_url,
                    "tldr": paper.tldr,
                }, f, ensure_ascii=False, indent=2)
        
        # Save index file
        index_file = papers_dir / "index.json"
        index = {
            "total": len(papers),
            "papers": [
                {
                    "paper_id": p.paper_id,
                    "title": p.title,
                    "year": p.year,
                    "citations": p.citation_count,
                }
                for p in papers
            ]
        }
        with open(index_file, "w", encoding="utf-8") as f:
            json.dump(index, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Saved metadata for {len(papers)} papers")
    
    def load_cached_papers(self) -> list[Paper]:
        """Load papers from local cache."""
        papers_dir = self.settings.papers_dir
        papers = []
        
        if not papers_dir.exists():
            return papers
        
        for paper_file in papers_dir.glob("*.json"):
            if paper_file.name == "index.json":
                continue
            
            try:
                with open(paper_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    papers.append(Paper(
                        paper_id=data["paper_id"],
                        title=data["title"],
                        authors=data["authors"],
                        abstract=data["abstract"],
                        venue=data["venue"],
                        year=data["year"],
                        citation_count=data["citation_count"],
                        url=data["url"],
                        pdf_url=data.get("pdf_url"),
                        tldr=data.get("tldr"),
                    ))
            except Exception as e:
                logger.warning(f"Error loading {paper_file}: {e}")
        
        return papers
    
    def close(self):
        """Close resources."""
        if self._ss_client:
            self._ss_client.close()
        if self._tavily_client:
            self._tavily_client.close()
