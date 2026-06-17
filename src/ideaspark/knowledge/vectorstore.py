"""ChromaDB vector store for paper embeddings."""

import logging
import sys
from pathlib import Path
from typing import Optional, Union

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from sentence_transformers import SentenceTransformer

from ideaspark.config.settings import get_app_root, get_settings
from ideaspark.models import IdeaProposal, MemoryType, Paper, ResearchMemoryEntry, ReviewResult

logger = logging.getLogger(__name__)


def _sanitize_model_name(model_name: str) -> str:
    """与 scripts/download_model.py 保持一致的目录名净化规则。"""
    return model_name.replace("/", "__").replace("\\", "__")


def _candidate_local_model_dirs(model_name: str) -> list[Path]:
    """列出可能存放内置模型的候选目录（按优先级排序）。"""
    sanitized = _sanitize_model_name(model_name)
    candidates: list[Path] = []

    # 1) PyInstaller onefile/onedir: sys._MEIPASS/models/<sanitized>/
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "models" / sanitized)

    # 2) exe/开发环境 app_root/models/<sanitized>/
    candidates.append(get_app_root() / "models" / sanitized)

    # 3) onedir 下 exe 同级 _internal/models/<sanitized>/
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).parent / "_internal" / "models" / sanitized)

    return candidates


def resolve_embedding_model(model_name: str) -> Union[str, Path]:
    """
    解析 embedding 模型实际加载路径。

    优先使用打包内置的本地模型目录（离线可用），
    找不到则回落到模型名（由 sentence-transformers 走 HuggingFace 在线下载）。
    """
    for path in _candidate_local_model_dirs(model_name):
        if path.is_dir() and any(path.iterdir()):
            logger.info(f"Using bundled embedding model: {path}")
            return path
    logger.info(
        f"Bundled model not found for '{model_name}', will download from HuggingFace on first use"
    )
    return model_name


def load_sentence_transformer(model_name: str) -> SentenceTransformer:
    """
    加载 SentenceTransformer，优先用内置权重；失败则回落到在线下载。
    """
    resolved = resolve_embedding_model(model_name)
    try:
        return SentenceTransformer(str(resolved))
    except Exception as exc:
        if isinstance(resolved, Path):
            logger.warning(
                f"Failed to load bundled model at {resolved}: {exc}. "
                f"Falling back to online download of '{model_name}'."
            )
            return SentenceTransformer(model_name)
        raise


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
        
        # Initialize embedding model（P1-3: 复用全局共享实例，避免重复加载）
        self.embedder = get_embedding_model()

        # Get or create collection
        # 显式指定 embedding_function，避免 ChromaDB 默认使用 ONNX MiniLM（打包时缺少 onnxruntime）
        # ChromaDB 的 SentenceTransformerEmbeddingFunction 也接受本地目录作为 model_name
        chroma_ef_name = str(resolve_embedding_model(embedding_model))
        chroma_ef = SentenceTransformerEmbeddingFunction(model_name=chroma_ef_name)
        # M2: Force cosine distance space. ChromaDB defaults to L2 (squared euclidean),
        # but downstream code computes `similarity = 1 - distance`, which is only a valid
        # similarity for COSINE distance (range ~0..2). All thresholds (0.6/0.7/0.85)
        # assume cosine. Without this, L2 distances make similarities meaningless/negative.
        # NOTE: hnsw:space only takes effect for a NEWLY created collection. An existing
        # persisted collection at data/vectordb keeps its original space — the vector DB
        # must be REBUILT (clear/re-index) for the cosine space to actually apply.
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=chroma_ef,
            metadata={"description": "Building extraction papers", "hnsw:space": "cosine"},
        )
        self._warn_if_not_cosine(self.collection)

        logger.info(f"Collection '{collection_name}' has {self.collection.count()} documents")

    @staticmethod
    def _warn_if_not_cosine(collection) -> None:
        """Warn if an existing collection was created with a non-cosine distance space.

        `similarity = 1 - distance` is only valid for cosine distance. If the persisted
        collection predates the cosine fix it still uses L2, so similarities/thresholds
        will be wrong until the vector DB is rebuilt. We do NOT auto-delete user data.
        """
        try:
            meta = getattr(collection, "metadata", None) or {}
            space = meta.get("hnsw:space")
            if space and space != "cosine":
                logger.warning(
                    f"Collection '{getattr(collection, 'name', '?')}' uses hnsw:space="
                    f"'{space}', not 'cosine'. similarity=1-distance is INVALID for this "
                    f"space. Rebuild the vector DB (data/vectordb) so cosine takes effect."
                )
            elif space is None:
                logger.warning(
                    f"Collection '{getattr(collection, 'name', '?')}' has no explicit "
                    f"hnsw:space (likely legacy L2). similarity=1-distance may be invalid; "
                    f"rebuild the vector DB so the cosine space applies."
                )
        except Exception as e:
            logger.debug(f"Could not verify collection distance space: {e}")
    
    def add_papers(self, papers: list[Paper]) -> int:
        """
        Add papers to the vector store.
        
        Also writes paper metadata cache to data/papers/ for traceability.
        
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
                # ChromaDB metadata values must be scalars — store authors as a
                # delimited string so References can reconstruct them on retrieval
                # (otherwise papers come back author-less → "Unknown" citations).
                "authors": "; ".join(paper.authors) if paper.authors else "",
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
        
        # Write metadata cache for traceability
        self._write_paper_metadata_cache(papers, ids)
        
        logger.info(f"Added {len(ids)} papers to vector store")
        return len(ids)
    
    def _write_paper_metadata_cache(self, papers: list[Paper], added_ids: list[str]) -> None:
        """Write paper metadata to data/papers/ for traceability and auditing."""
        import json
        
        settings = get_settings()
        cache_dir = settings.papers_dir
        cache_dir.mkdir(parents=True, exist_ok=True)
        
        index_path = cache_dir / "index.json"
        
        # Load existing index
        existing = {}
        if index_path.exists():
            try:
                existing = json.loads(index_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, ValueError):
                existing = {}
        
        # Add new entries
        from datetime import datetime as _dt
        for paper, pid in zip(papers, added_ids):
            existing[pid] = {
                "paper_id": paper.paper_id,
                "title": paper.title,
                "authors": paper.authors,
                "year": paper.year,
                "venue": paper.venue,
                "url": paper.url,
                "pdf_url": paper.pdf_url,
                "citation_count": paper.citation_count,
                "indexed_at": _dt.now().isoformat(),
                "source": "crawler",
            }
        
        # Write index
        index_path.write_text(
            json.dumps(existing, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.debug(f"Updated paper metadata cache: {len(existing)} entries")
    
    def audit_consistency(self) -> dict:
        """Audit consistency between vector store and metadata cache.
        
        Returns:
            Dict with audit results:
            - vectordb_count: Number of documents in vector store
            - cache_count: Number of entries in metadata cache
            - consistent: Whether counts match
            - missing_from_cache: IDs in vectordb but not in cache
            - missing_from_vectordb: IDs in cache but not in vectordb
        """
        import json
        
        # Get vector store document count and IDs
        vectordb_ids = set(self.collection.get()["ids"])
        vectordb_count = len(vectordb_ids)
        
        # Get cache entries
        settings = get_settings()
        cache_path = settings.papers_dir / "index.json"
        cache_entries = {}
        if cache_path.exists():
            try:
                cache_entries = json.loads(cache_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, ValueError):
                pass
        
        cache_ids = set(cache_entries.keys())
        cache_count = len(cache_ids)
        
        # Also check memory collection
        memory_count = 0
        try:
            memory_coll = self._get_memory_collection()
            memory_count = memory_coll.count()
        except Exception:
            pass
        
        return {
            "vectordb_count": vectordb_count,
            "cache_count": cache_count,
            "memory_count": memory_count,
            "consistent": vectordb_count == cache_count,
            "missing_from_cache": list(vectordb_ids - cache_ids)[:20],
            "missing_from_vectordb": list(cache_ids - vectordb_ids)[:20],
        }
    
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

    def is_empty(self) -> bool:
        """检查向量库是否为空"""
        return self.collection.count() == 0

    def cache_search_results(self, papers: list[Paper]) -> int:
        """将在线搜索结果自动缓存到向量库，避免重复 API 调用。

        This is the core of the "vector store as cache" pattern.
        Search results are automatically indexed so that subsequent
        queries can hit the local cache first.

        Args:
            papers: List of Paper objects from online search

        Returns:
            Number of papers actually added (skips duplicates)
        """
        if not papers:
            return 0

        added = self.add_papers(papers)
        if added > 0:
            logger.info(f"Cached {added} search results in vector store")
        return added

    def get_or_search(
        self,
        query: str,
        online_search_fn,
        top_k: int = 5,
        similarity_threshold: float = 0.6,
    ) -> list[dict]:
        """缓存优先策略：先查本地缓存，不足时在线搜索并缓存。

        1. Search local vector store
        2. If results have high enough similarity (> threshold), return them
        3. Otherwise, call online_search_fn to get fresh results
        4. Cache those results in vector store
        5. Return combined results

        Args:
            query: Search query text
            online_search_fn: Callable that returns list[Paper] given a query string
            top_k: Number of results to return
            similarity_threshold: Minimum similarity score for cache hit

        Returns:
            List of paper dicts (same format as retrieve())
        """
        # Step 1: Try local cache first
        local_results = self.retrieve(query, top_k=top_k)

        # Step 2: Check if local results are good enough
        if local_results:
            max_sim = max(r.get("similarity", 0) for r in local_results)
            if max_sim >= similarity_threshold and len(local_results) >= top_k // 2:
                logger.info(
                    f"Cache hit: {len(local_results)} results, "
                    f"max_sim={max_sim:.3f} >= {similarity_threshold}"
                )
                return local_results[:top_k]

        # Step 3: Cache miss or insufficient quality, search online
        logger.info(f"Cache miss for query: '{query[:50]}...', searching online")
        try:
            online_papers = online_search_fn(query)
            if online_papers:
                # Cache for future queries
                self.cache_search_results(online_papers)
                # Re-query to get properly scored results
                fresh_results = self.retrieve(query, top_k=top_k)
                if fresh_results:
                    return fresh_results
        except Exception as e:
            logger.warning(f"Online search failed: {e}, using local results")

        # Fallback to whatever local results we have
        return local_results[:top_k]

    # ================================================================
    # Self-Growing Research Memory (Layer 1)
    # ================================================================

    def _get_memory_collection(self):
        """Get or create the research memory collection (separate from papers)."""
        if not hasattr(self, "_memory_collection") or self._memory_collection is None:
            chroma_ef_name = str(resolve_embedding_model(get_settings().embedding_model))
            chroma_ef = SentenceTransformerEmbeddingFunction(model_name=chroma_ef_name)
            self._memory_collection = self.client.get_or_create_collection(
                name="research_memory",
                embedding_function=chroma_ef,
                # M2: cosine space (memory retrieval also uses similarity = 1 - distance)
                metadata={"description": "Self-growing research memory", "hnsw:space": "cosine"},
            )
            self._warn_if_not_cosine(self._memory_collection)
        return self._memory_collection

    def add_memory_entry(self, entry: ResearchMemoryEntry) -> bool:
        """Add a single research memory entry.

        Args:
            entry: ResearchMemoryEntry to store

        Returns:
            True if successfully added
        """
        try:
            collection = self._get_memory_collection()
            doc_text = entry.to_document_text()
            metadata = entry.to_metadata_dict()

            # Check if already exists
            existing = collection.get(ids=[entry.entry_id])
            if existing and existing["ids"]:
                logger.debug(f"Memory entry {entry.entry_id} already exists, skipping")
                return False

            embedding = self.embedder.encode(doc_text).tolist()
            collection.add(
                ids=[entry.entry_id],
                documents=[doc_text],
                embeddings=[embedding],
                metadatas=[metadata],
            )
            logger.info(f"Added memory entry: {entry.entry_id} (type={entry.memory_type.value})")
            return True
        except Exception as e:
            logger.warning(f"Failed to add memory entry {entry.entry_id}: {e}")
            return False

    def add_idea(self, idea: IdeaProposal) -> bool:
        """Auto-ingest an IdeaProposal into research memory."""
        content = (
            f"Title: {idea.title}\n"
            f"Painpoint: {idea.painpoint}\n"
            f"Method: {idea.transferred_method}\n"
            f"Source Domain: {idea.source_domain}\n"
            f"Hypothesis: {idea.hypothesis}\n"
            f"Expected Gain: {idea.expected_gain}"
        )
        entry = ResearchMemoryEntry(
            entry_id=ResearchMemoryEntry.generate_id("idea"),
            memory_type=MemoryType.IDEA,
            content=content,
            metadata={
                "idea_id": idea.id,
                "title": idea.title,
                "painpoint_category": idea.painpoint_category.value,
                "source_domain": idea.source_domain,
            },
            source="ideation_agent",
        )
        return self.add_memory_entry(entry)

    def add_idea_dict(self, idea: dict, confidence: float = 1.0, source: str = "user_feedback") -> bool:
        """Ingest an idea (serialized dict form) into research memory.

        Used by the feedback loop: an idea enters memory only after the user
        rates it positively, so memory reflects vetted ideas rather than every
        generated candidate. Confidence is typically derived from the user's
        star rating.

        Args:
            idea: Serialized IdeaProposal dict (as stored in final_state.json)
            confidence: Confidence/quality score in [0, 1]
            source: Provenance tag for the memory entry

        Returns:
            True if successfully added
        """
        content = (
            f"Title: {idea.get('title', '')}\n"
            f"Painpoint: {idea.get('painpoint', '')}\n"
            f"Method: {idea.get('transferred_method', '')}\n"
            f"Source Domain: {idea.get('source_domain', '')}\n"
            f"Hypothesis: {idea.get('hypothesis', '')}\n"
            f"Expected Gain: {idea.get('expected_gain', '')}"
        )
        entry = ResearchMemoryEntry(
            entry_id=ResearchMemoryEntry.generate_id("idea"),
            memory_type=MemoryType.IDEA,
            content=content,
            metadata={
                "idea_id": idea.get("id", ""),
                "title": idea.get("title", ""),
                "painpoint_category": idea.get("painpoint_category", ""),
                "source_domain": idea.get("source_domain", ""),
            },
            source=source,
            confidence=max(0.0, min(1.0, confidence)),
        )
        return self.add_memory_entry(entry)

    def add_review(self, review: ReviewResult, idea: IdeaProposal) -> bool:
        """Auto-ingest a ReviewResult into research memory."""
        content = (
            f"Review of: {idea.title}\n"
            f"Decision: {review.decision.value}\n"
            f"Overall Score: {review.overall_score:.2f}\n"
            f"Comments: {review.comments}\n"
            f"Strengths: {'; '.join(review.strengths)}\n"
            f"Weaknesses: {'; '.join(review.weaknesses)}"
        )
        entry = ResearchMemoryEntry(
            entry_id=ResearchMemoryEntry.generate_id("review"),
            memory_type=MemoryType.REVIEW,
            content=content,
            metadata={
                "idea_id": review.idea_id,
                "idea_title": idea.title,
                "decision": review.decision.value,
                "overall_score": review.overall_score,
                "novelty_score": review.novelty_score,
                "feasibility_score": review.feasibility_score,
            },
            source="reviewer_agent",
            confidence=review.overall_score / 5.0,
        )
        return self.add_memory_entry(entry)

    def add_failure_case(self, idea_id: str, idea_title: str, reason: str) -> bool:
        """Record a failed research direction for future avoidance."""
        content = f"Failed Idea: {idea_title}\nReason: {reason}"
        entry = ResearchMemoryEntry(
            entry_id=ResearchMemoryEntry.generate_id("fail"),
            memory_type=MemoryType.FAILURE_CASE,
            content=content,
            metadata={
                "idea_id": idea_id,
                "idea_title": idea_title,
                "failure_reason": reason[:500],  # Truncate for metadata
            },
            source="decide_next_action",
            confidence=0.9,
        )
        return self.add_memory_entry(entry)

    def add_experiment_plan(self, plan_dict: dict, idea_title: str) -> bool:
        """Auto-ingest an experiment plan into research memory."""
        content = (
            f"Experiment Plan for: {idea_title}\n"
            f"Objective: {plan_dict.get('objective', '')}\n"
            f"Method: {plan_dict.get('proposed_method', '')}\n"
            f"Baselines: {', '.join(plan_dict.get('baselines', []))}\n"
            f"Metrics: {', '.join(m.get('name', str(m)) if isinstance(m, dict) else str(m) for m in plan_dict.get('metrics', []))}"
        )
        entry = ResearchMemoryEntry(
            entry_id=ResearchMemoryEntry.generate_id("plan"),
            memory_type=MemoryType.EXPERIMENT_PLAN,
            content=content,
            metadata={
                "plan_id": plan_dict.get("plan_id", ""),
                "idea_id": plan_dict.get("idea_id", ""),
                "idea_title": idea_title,
            },
            source="planning_agent",
        )
        return self.add_memory_entry(entry)

    def retrieve_by_type(
        self,
        query: str,
        memory_type: MemoryType,
        top_k: int = 5,
    ) -> list[dict]:
        """Retrieve memory entries filtered by type.

        Args:
            query: Search query text
            memory_type: Filter by this memory type
            top_k: Number of results

        Returns:
            List of dicts with memory info and similarity scores
        """
        try:
            collection = self._get_memory_collection()
            query_embedding = self.embedder.encode(query).tolist()

            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where={"memory_type": memory_type.value},
                include=["documents", "metadatas", "distances"],
            )

            formatted = []
            if results["ids"] and results["ids"][0]:
                for i in range(len(results["ids"][0])):
                    formatted.append({
                        "entry_id": results["ids"][0][i],
                        "document": results["documents"][0][i],
                        "metadata": results["metadatas"][0][i],
                        "distance": results["distances"][0][i],
                        "similarity": 1 - results["distances"][0][i],
                    })
            return formatted
        except Exception as e:
            logger.warning(f"retrieve_by_type failed: {e}")
            return []

    def retrieve_memory(
        self,
        query: str,
        top_k: int = 10,
        memory_type: Optional[MemoryType] = None,
    ) -> list[dict]:
        """Retrieve from research memory with optional type filter.

        Args:
            query: Search query text
            top_k: Number of results
            memory_type: Optional filter by type (None = all types)

        Returns:
            List of dicts with memory info and similarity scores
        """
        if memory_type:
            return self.retrieve_by_type(query, memory_type, top_k)

        try:
            collection = self._get_memory_collection()
            query_embedding = self.embedder.encode(query).tolist()

            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=["documents", "metadatas", "distances"],
            )

            formatted = []
            if results["ids"] and results["ids"][0]:
                for i in range(len(results["ids"][0])):
                    formatted.append({
                        "entry_id": results["ids"][0][i],
                        "document": results["documents"][0][i],
                        "metadata": results["metadatas"][0][i],
                        "distance": results["distances"][0][i],
                        "similarity": 1 - results["distances"][0][i],
                    })
            return formatted
        except Exception as e:
            logger.warning(f"retrieve_memory failed: {e}")
            return []

    def get_novelty_history(self, domain: str, top_k: int = 20) -> list[dict]:
        """Get historical ideas and failure cases for novelty tracking.

        Args:
            domain: Research domain to search
            top_k: Number of results

        Returns:
            List of historical idea/failure entries
        """
        ideas = self.retrieve_by_type(domain, MemoryType.IDEA, top_k=top_k)
        failures = self.retrieve_by_type(domain, MemoryType.FAILURE_CASE, top_k=top_k)
        # Merge and sort by similarity
        combined = ideas + failures
        combined.sort(key=lambda x: x.get("similarity", 0), reverse=True)
        return combined[:top_k]

    def get_memory_stats(self) -> dict:
        """Get statistics about the research memory collection."""
        try:
            collection = self._get_memory_collection()
            total = collection.count()
            return {"total_memory_entries": total, "collection_name": "research_memory"}
        except Exception:
            return {"total_memory_entries": 0, "collection_name": "research_memory"}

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
        from ideaspark.config.settings import get_settings
        settings = get_settings()
        _embedding_model = load_sentence_transformer(settings.embedding_model)
    return _embedding_model
