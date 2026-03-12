"""Novelty checker for research ideas."""

import logging
from typing import Optional, Union

from fars.config.settings import get_settings
from fars.knowledge.vectorstore import VectorStore
from fars.models import IdeaProposal
from fars.tools.semantic_scholar import SemanticScholarClient
from fars.tools.tavily_search import TavilyClient

logger = logging.getLogger(__name__)


class NoveltyChecker:
    """Check novelty of research ideas against existing literature."""
    
    SIMILARITY_THRESHOLD = 0.85  # High similarity indicates low novelty
    
    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
    ):
        """
        Initialize novelty checker.
        
        Args:
            vector_store: Vector store with indexed papers
        """
        self.vector_store = vector_store or VectorStore()
        self.settings = get_settings()
        self._search_client: Optional[Union[SemanticScholarClient, TavilyClient]] = None
    
    def _get_search_client(self) -> Union[SemanticScholarClient, TavilyClient]:
        """Get the appropriate search client based on settings."""
        if self._search_client:
            return self._search_client
        
        provider = self.settings.paper_search_provider.lower()
        
        # Auto mode: prefer Tavily if API key is set
        if provider == "auto":
            if self.settings.tavily_api_key:
                provider = "tavily"
            else:
                provider = "semantic_scholar"
        
        if provider == "tavily" and self.settings.tavily_api_key:
            self._search_client = TavilyClient()
        else:
            self._search_client = SemanticScholarClient()
        
        return self._search_client
    
    def check_novelty(self, idea: IdeaProposal) -> dict:
        """
        Check the novelty of an idea.
        
        Args:
            idea: The idea proposal to check
            
        Returns:
            Dict with novelty assessment
        """
        # Build search query from idea
        query = f"{idea.title} {idea.transferred_method} {idea.painpoint}"
        
        # Check against local vector store
        local_results = self._check_local(query)
        
        # Check against external API (Tavily or Semantic Scholar)
        api_results = self._check_api(idea)
        
        # Combine results
        max_local_sim = max((r["similarity"] for r in local_results), default=0)
        
        is_novel = (
            max_local_sim < self.SIMILARITY_THRESHOLD
            and len(api_results) == 0
        )
        
        return {
            "is_novel": is_novel,
            "novelty_score": self._calculate_novelty_score(local_results, api_results),
            "local_similar_papers": local_results[:3],
            "api_similar_papers": api_results[:3],
            "assessment": self._generate_assessment(is_novel, local_results, api_results),
        }
    
    def _check_local(self, query: str, top_k: int = 5) -> list[dict]:
        """Check against local vector store."""
        try:
            results = self.vector_store.retrieve(query, top_k=top_k)
            return results
        except Exception as e:
            logger.warning(f"Error checking local vector store: {e}")
            return []
    
    def _check_api(self, idea: IdeaProposal) -> list[dict]:
        """Check against external API (Tavily or Semantic Scholar)."""
        try:
            client = self._get_search_client()
            search_query = f"{idea.title} {idea.transferred_method}"
            
            papers = client.search_papers(
                query=search_query,
                max_results=10,
            ) if isinstance(client, TavilyClient) else client.search_papers(
                query=search_query,
                year="2021-2026",
                limit=10,
            )
            
            # Filter highly similar papers
            similar = []
            idea_terms = set(idea.title.lower().split())
            
            for paper in papers:
                paper_terms = set(paper.title.lower().split())
                overlap = len(idea_terms & paper_terms) / max(len(idea_terms | paper_terms), 1)
                
                if overlap > 0.5:  # Significant title overlap
                    similar.append({
                        "paper_id": paper.paper_id,
                        "title": paper.title,
                        "year": paper.year,
                        "venue": paper.venue,
                        "similarity": overlap,
                    })
            
            return similar
            
        except Exception as e:
            logger.warning(f"Error checking external API: {e}")
            return []
    
    def _calculate_novelty_score(
        self,
        local_results: list[dict],
        api_results: list[dict],
    ) -> float:
        """Calculate a novelty score from 0 to 1."""
        # Start with full novelty
        score = 1.0
        
        # Reduce based on local similar papers
        if local_results:
            max_sim = max(r["similarity"] for r in local_results)
            score -= 0.4 * max_sim
        
        # Reduce based on API similar papers
        if api_results:
            max_sim = max(r["similarity"] for r in api_results)
            score -= 0.4 * max_sim
        
        return max(0, min(1, score))
    
    def _generate_assessment(
        self,
        is_novel: bool,
        local_results: list[dict],
        api_results: list[dict],
    ) -> str:
        """Generate human-readable novelty assessment."""
        if is_novel:
            return "该想法具有较高新颖性，在已知文献中未发现高度相似的工作�?
        
        issues = []
        
        if local_results:
            max_sim = max(r["similarity"] for r in local_results)
            if max_sim > self.SIMILARITY_THRESHOLD:
                similar_title = local_results[0]["metadata"].get("title", "未知")
                issues.append(f"与本地库中的'{similar_title}'高度相似（相似度: {max_sim:.2f}�?)
        
        if api_results:
            similar_title = api_results[0]["title"]
            issues.append(f"外部API发现类似工作: '{similar_title}'")
        
        if issues:
            return "该想法的新颖性存疑：" + "�?.join(issues)
        
        return "新颖性评估通过，未发现高度相似的已发表工作�?
    
    def close(self):
        """Close resources."""
        if self._search_client:
            self._search_client.close()
