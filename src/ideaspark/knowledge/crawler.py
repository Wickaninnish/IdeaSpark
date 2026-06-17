"""Paper crawler for building knowledge base."""

import json
import logging
import re
from pathlib import Path
from typing import Optional, Union

from rich.progress import Progress, SpinnerColumn, TextColumn

from ideaspark.config.settings import get_settings
from ideaspark.knowledge.vectorstore import VectorStore
from ideaspark.models import Paper
from ideaspark.tools.semantic_scholar import SemanticScholarClient
from ideaspark.tools.tavily_search import TavilyClient

logger = logging.getLogger(__name__)

# Survey paper detection keywords
SURVEY_TITLE_KEYWORDS = [
    "survey", "review", "systematic review", "comprehensive",
    "overview", "state of the art", "state-of-the-art", "综述",
    "advances in", "recent progress", "a review of", "a survey of",
]

SURVEY_ABSTRACT_KEYWORDS = [
    "this paper reviews", "we survey", "we review",
    "comprehensive overview", "systematic review",
    "we provide an overview", "this survey",
    "this review", "we present a survey", "we present a review",
]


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
    
    def _get_search_clients(self) -> list[Union[SemanticScholarClient, TavilyClient]]:
        """Get all available search clients."""
        clients = []
        
        # Add Semantic Scholar client
        if not self._ss_client:
            self._ss_client = SemanticScholarClient()
        clients.append(self._ss_client)
        
        # Add Tavily client if API key is set
        if self.settings.tavily_api_key:
            if not self._tavily_client:
                self._tavily_client = TavilyClient()
            clients.append(self._tavily_client)
        
        return clients
    
    @staticmethod
    def _is_survey(paper: Paper, min_citations: int = 0) -> bool:
        """
        Determine if a paper is a survey/review paper.
        
        Args:
            paper: Paper to check
            min_citations: Minimum citation count threshold
            
        Returns:
            True if the paper appears to be a survey
        """
        # Citation filter
        if min_citations > 0 and (paper.citation_count or 0) < min_citations:
            return False
        
        title_lower = (paper.title or "").lower()
        abstract_lower = (paper.abstract or "").lower()
        
        # Check title keywords (strong signal)
        for kw in SURVEY_TITLE_KEYWORDS:
            if kw in title_lower:
                return True
        
        # Check abstract keywords (weaker signal, needs citation support)
        if paper.citation_count and paper.citation_count >= max(50, min_citations):
            for kw in SURVEY_ABSTRACT_KEYWORDS:
                if kw in abstract_lower:
                    return True
        
        return False
    
    def crawl_survey_papers(
        self,
        limit: int = 10,
        discipline_id: Optional[str] = None,
        min_citations: Optional[int] = None,
    ) -> list[Paper]:
        """
        Crawl high-impact survey papers specifically.
        
        Uses specialized search queries targeting survey/review papers,
        sorted by citation count, with quality filtering.
        
        Args:
            limit: Maximum number of survey papers to return
            discipline_id: Discipline ID for context
            min_citations: Minimum citation threshold (default from settings)
            
        Returns:
            List of survey Paper objects
        """
        min_citations = min_citations or self.settings.survey_min_citations
        actual_discipline_id = discipline_id or self.settings.discipline
        
        # Get discipline-specific search context
        from ideaspark.config.disciplines import get_discipline
        discipline = get_discipline(actual_discipline_id)
        
        # Build survey-specific search queries
        survey_queries = []
        for keyword in discipline.search_keywords[:6]:
            survey_queries.append(f"remote sensing {keyword} survey review")
            survey_queries.append(f"remote sensing {keyword} deep learning systematic review")
        
        logger.info(
            f"Searching for survey papers: {len(survey_queries)} queries, "
            f"min_citations={min_citations}, discipline={discipline.name}"
        )
        
        all_papers = []
        paper_ids = set()
        
        clients = self._get_search_clients()
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
        ) as progress:
            task = progress.add_task("Searching for survey papers...", total=None)
            
            for client in clients:
                provider_name = "Tavily" if isinstance(client, TavilyClient) else "Semantic Scholar"
                
                # Use survey-specific search
                if isinstance(client, SemanticScholarClient):
                    for query in survey_queries[:8]:  # Limit queries to avoid rate limits
                        try:
                            year_filter = f"{self.settings.paper_year_start}-{self.settings.effective_paper_year_end}"
                            papers = client.search_papers(
                                query=query,
                                limit=min(limit * 2, 20),
                                year=year_filter,
                            )
                            for paper in papers:
                                if paper.paper_id not in paper_ids and self._is_survey(paper, min_citations):
                                    paper_ids.add(paper.paper_id)
                                    all_papers.append(paper)
                        except Exception as e:
                            logger.warning(f"Error searching surveys with {provider_name}: {e}")
                else:
                    # Tavily client - use generic discipline search
                    try:
                        papers = client.search_discipline_papers(
                            discipline_id=actual_discipline_id,
                            limit=limit * 3,
                        )
                        for paper in papers:
                            if paper.paper_id not in paper_ids and self._is_survey(paper, min_citations):
                                paper_ids.add(paper.paper_id)
                                all_papers.append(paper)
                    except Exception as e:
                        logger.warning(f"Error searching surveys with {provider_name}: {e}")
            
            # Sort by citation count (descending) and take top `limit`
            all_papers.sort(key=lambda p: p.citation_count or 0, reverse=True)
            survey_papers = all_papers[:limit]
            
            progress.update(task, description=f"Found {len(survey_papers)} survey papers (from {len(all_papers)} candidates)")
        
        # Save metadata for the survey papers found
        if survey_papers:
            self._save_paper_metadata(survey_papers)
            
            # Also index them in vector store
            try:
                self.vector_store.add_papers(survey_papers)
            except Exception as e:
                logger.warning(f"Failed to index survey papers in vector store: {e}")
        
        logger.info(f"Survey paper crawl complete: {len(survey_papers)} surveys found")
        return survey_papers
    
    def crawl_and_index(
        self,
        limit: int = 50,
        year_start: Optional[int] = None,
        year_end: Optional[int] = None,
        discipline_id: Optional[str] = None,
    ) -> int:
        """
        Crawl papers and index them in the vector store.
    
        Args:
            limit: Maximum number of papers to fetch
            year_start: Start year for papers
            year_end: End year for papers
            discipline_id: 学科ID，为None时使用settings中的当前学科
                
        Returns:
            Number of papers indexed
        """
        year_start = year_start or self.settings.paper_year_start
        year_end = year_end or self.settings.effective_paper_year_end
    
        clients = self._get_search_clients()
    
        # 获取学科信息用于日志
        from ideaspark.config.disciplines import get_discipline
        actual_discipline_id = discipline_id or self.settings.discipline
        discipline = get_discipline(actual_discipline_id)
    
        logger.info(
            f"Starting paper crawl: {len(clients)} providers, limit={limit}, "
            f"years={year_start}-{year_end}, discipline={discipline.name}"
        )
    
        all_papers = []
        paper_ids = set()  # To avoid duplicates
    
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
        ) as progress:
            # Fetch papers from all clients
            total_papers = 0
            for client in clients:
                provider_name = "Tavily" if isinstance(client, TavilyClient) else "Semantic Scholar"
                task = progress.add_task(f"Fetching papers from {provider_name}...", total=None)
    
                papers = client.search_discipline_papers(
                    discipline_id=discipline_id,
                    year_start=year_start,
                    year_end=year_end if not isinstance(client, TavilyClient) else None,
                    limit=limit,
                )
    
                # Add unique papers
                for paper in papers:
                    if paper.paper_id not in paper_ids:
                        paper_ids.add(paper.paper_id)
                        all_papers.append(paper)
    
                total_papers += len(papers)
                progress.update(task, description=f"Found {len(papers)} papers from {provider_name}")
    
            progress.update(task, description=f"Total unique papers: {len(all_papers)}")
    
            # Save paper metadata
            self._save_paper_metadata(all_papers)
    
            # Index in vector store
            progress.update(task, description="Indexing papers in vector store...")
            indexed = self.vector_store.add_papers(all_papers)
    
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
        
        # Also add to reference manager for citation support
        try:
            from ideaspark.knowledge.reference_manager import ReferenceManager
            ref_mgr = ReferenceManager()
            ref_mgr.add_papers(papers)
        except Exception as e:
            logger.warning(f"Failed to add papers to reference manager: {e}")
        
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
