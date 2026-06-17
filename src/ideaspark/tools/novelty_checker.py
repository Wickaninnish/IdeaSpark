"""Novelty checker for research ideas."""

import logging
from typing import Optional, Union

from ideaspark.config.settings import get_settings
from ideaspark.knowledge.vectorstore import VectorStore
from ideaspark.models import IdeaProposal
from ideaspark.tools.semantic_scholar import SemanticScholarClient
from ideaspark.tools.openalex import OpenAlexClient
from ideaspark.tools.tavily_search import TavilyClient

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
        self._search_client: Optional[Union[SemanticScholarClient, OpenAlexClient, TavilyClient]] = None
    
    def _get_search_client(self) -> Union[SemanticScholarClient, OpenAlexClient, TavilyClient]:
        """Get the appropriate search client based on settings.

        Priority: Tavily (has key) > Semantic Scholar (has key) > OpenAlex (free)
        """
        if self._search_client:
            return self._search_client
        
        provider = self.settings.paper_search_provider.lower()
        
        # Auto mode: pick best available
        if provider == "auto":
            if self.settings.tavily_api_key:
                provider = "tavily"
            elif self.settings.semantic_scholar_api_key:
                provider = "semantic_scholar"
            else:
                provider = "openalex"
        
        if provider == "tavily" and self.settings.tavily_api_key:
            self._search_client = TavilyClient()
        elif provider == "semantic_scholar" and self.settings.semantic_scholar_api_key:
            self._search_client = SemanticScholarClient()
        else:
            # Default to OpenAlex (free, no key required)
            self._search_client = OpenAlexClient()
        
        return self._search_client
    
    def check_novelty(self, idea: IdeaProposal) -> dict:
        """
        Check the novelty of an idea (enhanced with combination check, Task 4).
        
        Returns dict with novelty info plus 'all_fetched_papers' containing all
        papers retrieved from APIs during the check (for reference display).
        """
        query = f"{idea.title} {idea.transferred_method} {idea.painpoint}"
        
        local_results = self._check_local(query)
        api_results, all_fetched_papers = self._check_api(idea)
        
        max_local_sim = max((r["similarity"] for r in local_results), default=0)
        max_api_sim = max((r["similarity"] for r in api_results), default=0)

        # Enhanced: also check combination novelty
        combination_novel = self._check_combination_novelty(idea, api_results)

        # H4 fix: the API embedding similarity (0.65-threshold work in _check_api)
        # must actually gate novelty. Previously only `len(api_results) == 0`
        # mattered and max_api_sim was discarded. Now all three signals
        # contribute: an idea is NOT novel if it is highly similar to any
        # local OR API paper; if neither passes the high-similarity bar it is
        # novel only when the method+painpoint combination is also novel.
        local_too_similar = max_local_sim >= self.SIMILARITY_THRESHOLD
        api_too_similar = max_api_sim >= self.SIMILARITY_THRESHOLD

        if local_too_similar or api_too_similar:
            is_novel = False
        elif len(api_results) == 0:
            # No similar API papers at all -> novel (subject to local check above)
            is_novel = True
        else:
            # Some moderately-similar API papers exist; novel only if the
            # specific combination has not been published.
            is_novel = combination_novel

        return {
            "is_novel": is_novel,
            "combination_novel": combination_novel,
            "max_api_similarity": round(max_api_sim, 3),
            "novelty_score": self._calculate_novelty_score(local_results, api_results, combination_novel),
            "local_similar_papers": local_results[:3],
            "api_similar_papers": api_results[:3],
            "all_fetched_papers": all_fetched_papers,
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
    
    def _check_api(self, idea: IdeaProposal) -> tuple[list[dict], list[dict]]:
        """Check against external API with semantic similarity (Task 4 enhanced).
        
        Returns:
            Tuple of (similar_papers, all_fetched_papers):
            - similar_papers: papers exceeding similarity threshold
            - all_fetched_papers: all papers fetched from API (as dicts for reference display)
        """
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
            
            # Convert all fetched Paper objects to reference-friendly dicts
            all_fetched_papers = []
            for paper in papers:
                all_fetched_papers.append({
                    "paper_id": paper.paper_id,
                    "title": paper.title,
                    "authors": paper.authors,
                    "abstract": paper.abstract,
                    "venue": paper.venue,
                    "year": paper.year,
                    "citation_count": paper.citation_count,
                    "url": paper.url,
                })
            
            # Use embedding model for semantic similarity instead of word overlap
            similar = []
            try:
                from ideaspark.knowledge.vectorstore import get_embedding_model
                model = get_embedding_model()
                
                # Encode idea representation
                idea_text = f"{idea.title} {idea.hypothesis} {idea.transferred_method}"
                idea_emb = model.encode(idea_text, normalize_embeddings=True)
                
                for paper in papers:
                    paper_text = f"{paper.title} {paper.abstract[:300] if paper.abstract else ''}"
                    paper_emb = model.encode(paper_text, normalize_embeddings=True)
                    
                    import numpy as np
                    sim = float(np.dot(idea_emb, paper_emb))
                    
                    if sim > 0.65:  # Semantic similarity threshold
                        similar.append({
                            "paper_id": paper.paper_id,
                            "title": paper.title,
                            "year": paper.year,
                            "venue": paper.venue,
                            "similarity": round(sim, 3),
                        })
            except ImportError:
                # Fallback to word overlap if embedding model unavailable
                idea_terms = set(idea.title.lower().split())
                for paper in papers:
                    paper_terms = set(paper.title.lower().split())
                    overlap = len(idea_terms & paper_terms) / max(len(idea_terms | paper_terms), 1)
                    if overlap > 0.5:
                        similar.append({
                            "paper_id": paper.paper_id,
                            "title": paper.title,
                            "year": paper.year,
                            "venue": paper.venue,
                            "similarity": round(overlap, 3),
                        })
            
            # Sort by similarity descending
            similar.sort(key=lambda x: x["similarity"], reverse=True)
            return similar, all_fetched_papers
            
        except Exception as e:
            logger.warning(f"Error checking external API: {e}")
            return [], []
    
    def _check_combination_novelty(self, idea: IdeaProposal, api_results: list[dict]) -> bool:
        """
        Check if the specific combination of transferred_method + painpoint is novel.
        Even if individual elements exist, the combination may be novel.
        """
        method_lower = idea.transferred_method.lower()
        painpoint_lower = idea.painpoint.lower()
        
        for paper in api_results:
            title_lower = paper.get("title", "").lower()
            # Check if both method and painpoint aspects appear in the same paper
            method_in_title = any(w in title_lower for w in method_lower.split()[:3])
            painpoint_keywords = [w for w in painpoint_lower.split() if len(w) > 3][:3]
            painpoint_in_title = any(kw in title_lower for kw in painpoint_keywords)
            if method_in_title and painpoint_in_title:
                return False  # Combination already exists
        return True  # Combination is novel
    
    def _calculate_novelty_score(
        self,
        local_results: list[dict],
        api_results: list[dict],
        combination_novel: bool = True,
    ) -> float:
        """Calculate a novelty score from 0 to 1 (enhanced with year decay, Task 4)."""
        score = 1.0
        
        # Reduce based on local similar papers
        if local_results:
            max_sim = max(r["similarity"] for r in local_results)
            score -= 0.4 * max_sim
        
        # Reduce based on API similar papers with year decay
        if api_results:
            import datetime
            current_year = datetime.datetime.now().year
            for r in api_results[:3]:
                sim = r.get("similarity", 0)
                year = r.get("year", 2020)
                # Recent papers penalize more: decay factor from 1.0 (current year) to 0.5 (5+ years old)
                recency = max(0.5, 1.0 - 0.1 * (current_year - year)) if year else 0.7
                score -= 0.15 * sim * recency
        
        # Bonus for combination novelty
        if combination_novel and score < 0.8:
            score += 0.1
        
        return max(0, min(1, score))
    
    def _generate_assessment(
        self,
        is_novel: bool,
        local_results: list[dict],
        api_results: list[dict],
    ) -> str:
        """Generate human-readable novelty assessment."""
        if is_novel:
            return "该想法具有较高新颖性，在已知文献中未发现高度相似的工作。"

        issues = []

        if local_results:
            max_sim = max(r["similarity"] for r in local_results)
            if max_sim > self.SIMILARITY_THRESHOLD:
                # Safely extract title from either top-level or nested metadata
                first = local_results[0]
                similar_title = (
                    first.get("title")
                    or first.get("metadata", {}).get("title")
                    or "未知"
                )
                issues.append(f"与本地库中的'{similar_title}'高度相似（相似度: {max_sim:.2f}）")

        if api_results:
            similar_title = api_results[0]["title"]
            issues.append(f"外部API发现类似工作: '{similar_title}'")

        if issues:
            return "该想法的新颖性存疑：" + "；".join(issues)

        return "新颖性评估通过，未发现高度相似的已发表工作。"
    
    def close(self):
        """Close resources."""
        if self._search_client:
            self._search_client.close()
