"""Hybrid retrieval combining semantic and BM25 search with Reciprocal Rank Fusion."""

import logging
from typing import Any

import chromadb
from sentence_transformers import CrossEncoder, SentenceTransformer

import config
from bm25_search import BM25Retriever
from hierarchical_chunking import ChildChunk


logger = logging.getLogger(__name__)


class HybridVectorStore:
    """Hybrid retrieval with semantic search, BM25, RRF, and cross-encoder reranking."""
    
    def __init__(self):
        # Chroma for semantic search
        self.client = chromadb.PersistentClient(path=config.VECTOR_STORE_DIR)
        self.collection = self.client.get_or_create_collection(
            name="document_chunks",
            metadata={"hnsw:space": "cosine"},
        )
        
        # Embedder for semantic search
        self.embedder = SentenceTransformer(config.EMBEDDING_MODEL)
        
        # Reranker for cross-encoder scoring
        self.reranker = CrossEncoder(config.RERANKER_MODEL)
        
        # BM25 for keyword search
        self.bm25 = BM25Retriever()
        self.child_chunks_cache: dict[str, ChildChunk] = {}

    def add_child_chunks(self, chunks: list[ChildChunk]) -> int:
        """Index child chunks in both semantic and BM25 indices.
        
        Args:
            chunks: List of ChildChunk objects
            
        Returns:
            Number of chunks indexed
        """
        if not chunks:
            return 0
        
        # Cache chunks for later retrieval
        for chunk in chunks:
            self.child_chunks_cache[chunk.parent_id] = chunk
        
        # Semantic indexing via Chroma
        embeddings = self.embedder.encode(
            [chunk.text for chunk in chunks], normalize_embeddings=True
        ).tolist()
        
        self.collection.upsert(
            ids=[f"{chunk.parent_id}:{chunk.child_index}" for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            embeddings=embeddings,
            metadatas=[
                {
                    "source": chunk.source,
                    "heading_path": chunk.heading_path,
                    "parent_id": chunk.parent_id,
                    "child_index": str(chunk.child_index),
                    "page_number": str(chunk.page_number),
                }
                for chunk in chunks
            ],
        )
        
        # BM25 indexing
        bm25_docs = {f"{chunk.parent_id}:{chunk.child_index}": chunk.text for chunk in chunks}
        self.bm25.add_documents(bm25_docs)
        
        if config.VERBOSE:
            logger.info(f"Indexed {len(chunks)} child chunks in hybrid store")
        
        return len(chunks)

    def hybrid_search(self, query: str) -> list[dict[str, Any]]:
        """Search using semantic + BM25 with Reciprocal Rank Fusion.
        
        Args:
            query: Search query
            
        Returns:
            List of ranked results with metadata and scores
        """
        if self.collection.count() == 0:
            return []
        
        # Semantic search
        semantic_results = self._semantic_search(query)
        
        # BM25 keyword search
        bm25_results = self._bm25_search(query)
        
        # Reciprocal Rank Fusion
        fused_results = self._rrf_fusion(semantic_results, bm25_results)
        
        # Cross-encoder reranking
        reranked = self._rerank_results(query, fused_results)
        
        return reranked[:config.RERANK_TOP_K]

    def _semantic_search(self, query: str) -> list[dict[str, Any]]:
        """Dense semantic search using embeddings."""
        query_embedding = self.embedder.encode([query], normalize_embeddings=True)[0]
        
        result = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=config.SEMANTIC_TOP_K,
            include=["documents", "metadatas", "distances"],
        )
        
        candidates = []
        for text, metadata, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            score = max(0.0, 1.0 - distance)
            candidates.append({
                "text": text,
                "metadata": metadata,
                "semantic_score": score,
                "bm25_score": 0.0,
            })
        
        if config.VERBOSE:
            logger.info(f"Semantic search: {len(candidates)} results")
        
        return candidates

    def _bm25_search(self, query: str) -> list[dict[str, Any]]:
        """Sparse keyword search using BM25."""
        bm25_results = self.bm25.search(query, top_k=config.BM25_TOP_K)
        
        candidates = []
        for doc_id, score in bm25_results:
            if doc_id in self.bm25.documents:
                candidates.append({
                    "text": self.bm25.documents[doc_id],
                    "semantic_score": 0.0,
                    "bm25_score": score,
                })
        
        if config.VERBOSE:
            logger.info(f"BM25 search: {len(candidates)} results")
        
        return candidates

    @staticmethod
    def _rrf_fusion(semantic_results: list[dict], bm25_results: list[dict]) -> list[dict]:
        """Reciprocal Rank Fusion: combine semantic and BM25 rankings.
        
        RRF formula: score = 1 / (k + rank)
        where k=60 (config.RRF_K)
        """
        rrf_scores: dict[str, float] = {}
        text_to_result: dict[str, dict] = {}
        
        k = config.RRF_K
        
        for rank, result in enumerate(semantic_results, start=1):
            text_key = result["text"][:100]
            rrf_scores[text_key] = rrf_scores.get(text_key, 0.0) + 1.0 / (k + rank)
            if text_key not in text_to_result:
                text_to_result[text_key] = result
        
        for rank, result in enumerate(bm25_results, start=1):
            text_key = result["text"][:100]
            rrf_scores[text_key] = rrf_scores.get(text_key, 0.0) + 1.0 / (k + rank)
            if text_key not in text_to_result:
                text_to_result[text_key] = result
        
        fused = [
            {**text_to_result[text_key], "rrf_score": score}
            for text_key, score in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        ]
        
        return fused

    def _rerank_results(self, query: str, candidates: list[dict]) -> list[dict]:
        """Re-rank using cross-encoder for precision."""
        if not candidates:
            return []
        
        query_doc_pairs = [(query, result["text"]) for result in candidates]
        rerank_scores = self.reranker.predict(query_doc_pairs)
        
        for result, score in zip(candidates, rerank_scores):
            result["rerank_score"] = float(score)
        
        ranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
        
        if config.VERBOSE:
            logger.info(f"Reranked {len(ranked)} results")
        
        return ranked

    def clear(self) -> None:
        """Clear all indices."""
        self.client.delete_collection("document_chunks")
        self.collection = self.client.get_or_create_collection(
            name="document_chunks", metadata={"hnsw:space": "cosine"}
        )
        self.bm25 = BM25Retriever()
        self.child_chunks_cache.clear()
