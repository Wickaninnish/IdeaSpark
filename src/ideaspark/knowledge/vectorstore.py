"""ChromaDB vector store for paper embeddings."""

import logging
from typing import Optional

import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

from ideaspark.config.settings import get_settings
from ideaspark.models import Paper

logger = logging.getLogger(__name__)


class VectorStore:
    """ChromaDB-based vector store for paper retrieval."""
    
    def __init__(
        self,
        persist_dir: Optional[str] = None,
        collection_name: Optional[str] = None,
        embedding_model: Optional[str] = None,
    ):
        """
        Initialize the vector store.
        
        Args:
            persist_dir: Directory for ChromaDB persistence
            collection_name: Name of the collection
            embedding_model: Sentence Transformers model name
        """
        settings = get_settings()
        
        persist_dir = persist_dir or str(settings.chroma_persist_dir)
        collection_name = collection_name or settings.chroma_collection_name
        embedding_model = embedding_model or settings.embedding_model
        
        logger.info(f"Initializing VectorStore: dir={persist_dir}, model={embedding_model}")
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        
        # Initialize embedding model
        self.embedder = SentenceTransformer(embedding_model)
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "Building extraction papers"},
        )
        
        logger.info(f"Collection '{collection_name}' has {self.collection.count()} documents")
    
    def add_papers(self, papers: list[Paper]) -> int:
        """
        Add papers to the vector store.
        
        Args:
            papers: List of Paper objects to add
            
        Returns:
            Number of papers added
        """
        if not papers:
            return 0
        
        # Prepare data for ChromaDB
        ids = []
        documents = []
        metadatas = []
        
        existing_ids = set(self.collection.get()["ids"])
        
        for paper in papers:
            # Skip if already exists
            if paper.paper_id in existing_ids:
                logger.debug(f"Paper {paper.paper_id} already exists, skipping")
                continue
            
            # Create document text
            doc_text = paper.to_document_text()
            
            ids.append(paper.paper_id)
            documents.append(doc_text)
            metadatas.append({
                "title": paper.title,
                "venue": paper.venue,
                "year": paper.year,
                "citation_count": paper.citation_count,
                "url": paper.url,
            })
        
        if not ids:
            logger.info("No new papers to add")
            return 0
        
        # Generate embeddings
        logger.info(f"Generating embeddings for {len(documents)} papers...")
        embeddings = self.embedder.encode(documents, show_progress_bar=True)
        
        # Add to collection
        self.collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings.tolist(),
            metadatas=metadatas,
        )
        
        logger.info(f"Added {len(ids)} papers to vector store")
        return len(ids)
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        year_min: Optional[int] = None,
        year_max: Optional[int] = None,
        venue: Optional[str] = None,
    ) -> list[dict]:
        """
        Retrieve papers similar to a query.
        
        Args:
            query: Search query text
            top_k: Number of results to return
            year_min: Minimum publication year
            year_max: Maximum publication year
            venue: Filter by venue name
            
        Returns:
            List of dicts with paper info and similarity scores
        """
        # Build where clause for filtering
        where_clause = None
        where_conditions = []
        
        if year_min:
            where_conditions.append({"year": {"$gte": year_min}})
        if year_max:
            where_conditions.append({"year": {"$lte": year_max}})
        if venue:
            where_conditions.append({"venue": {"$contains": venue}})
        
        if len(where_conditions) == 1:
            where_clause = where_conditions[0]
        elif len(where_conditions) > 1:
            where_clause = {"$and": where_conditions}
        
        # Generate query embedding
        query_embedding = self.embedder.encode(query).tolist()
        
        # Query collection
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where_clause,
            include=["documents", "metadatas", "distances"],
        )
        
        # Format results
        formatted = []
        for i in range(len(results["ids"][0])):
            formatted.append({
                "paper_id": results["ids"][0][i],
                "document": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
                "similarity": 1 - results["distances"][0][i],  # Convert distance to similarity
            })
        
        return formatted
    
    def hybrid_search(
        self,
        query: str,
        top_k: int = 5,
        keyword_weight: float = 0.3,
    ) -> list[dict]:
        """
        Perform hybrid search combining vector similarity and keyword matching.
        
        Args:
            query: Search query text
            top_k: Number of results to return
            keyword_weight: Weight for keyword matching (0-1)
            
        Returns:
            List of dicts with paper info and combined scores
        """
        # Get more results for re-ranking
        vector_results = self.retrieve(query, top_k=top_k * 2)
        
        # Simple keyword scoring
        query_terms = set(query.lower().split())
        
        for result in vector_results:
            doc_text = result["document"].lower()
            
            # Count keyword matches
            matches = sum(1 for term in query_terms if term in doc_text)
            keyword_score = matches / len(query_terms) if query_terms else 0
            
            # Combine scores
            vector_score = result["similarity"]
            result["combined_score"] = (
                (1 - keyword_weight) * vector_score + keyword_weight * keyword_score
            )
        
        # Sort by combined score and return top_k
        vector_results.sort(key=lambda x: x["combined_score"], reverse=True)
        return vector_results[:top_k]
    
    def get_doc_count(self) -> int:
        """获取向量库中的文档数量"""
        return self.collection.count()

    def get_stats(self) -> dict:
        """Get statistics about the vector store."""
        return {
            "total_documents": self.collection.count(),
            "collection_name": self.collection.name,
        }
    
    def clear(self) -> None:
        """Clear all documents from the collection."""
        # Get all IDs and delete
        all_ids = self.collection.get()["ids"]
        if all_ids:
            self.collection.delete(ids=all_ids)
            logger.info(f"Cleared {len(all_ids)} documents from collection")


def check_vectorstore_status() -> int:
    """检查向量库状态，返回文档数量。如果向量库不存在返回0。"""
    try:
        vs = VectorStore()
        return vs.get_doc_count()
    except Exception:
        return 0


# 模块级缓存
_embedding_model = None


def get_embedding_model():
    """获取共享的 embedding 模型实例，复用 VectorStore 使用的同一模型"""
    global _embedding_model
    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer
        from ideaspark.config.settings import get_settings
        settings = get_settings()
        _embedding_model = SentenceTransformer(settings.embedding_model)
    return _embedding_model
