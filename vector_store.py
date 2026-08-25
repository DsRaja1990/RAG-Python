"""Private local vector index with embeddings and a cross-encoder reranker."""

from pathlib import Path

import chromadb
from sentence_transformers import CrossEncoder, SentenceTransformer

import config
from rag_chunking import Chunk


class LocalVectorStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=config.VECTOR_STORE_DIR)
        self.collection = self.client.get_or_create_collection(
            name="company_documents",
            metadata={"hnsw:space": "cosine"},
        )
        self.embedder = SentenceTransformer(config.MODEL_NAME)
        self.reranker = CrossEncoder("BAAI/bge-reranker-v2-m3")

    def add_chunks(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        embeddings = self.embedder.encode(
            [chunk.text for chunk in chunks], normalize_embeddings=True
        ).tolist()
        self.collection.upsert(
            ids=[f"{chunk.source}:{chunk.index}" for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            embeddings=embeddings,
            metadatas=[
                {"source": chunk.source, "heading_path": chunk.heading_path}
                for chunk in chunks
            ],
        )
        return len(chunks)

    def search(self, question: str) -> list[dict]:
        if self.collection.count() == 0:
            return []
        query_embedding = self.embedder.encode([question], normalize_embeddings=True)[0]
        result = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=config.RETRIEVAL_TOP_K,
            include=["documents", "metadatas", "distances"],
        )
        candidates = [
            {"text": text, "metadata": metadata, "distance": distance}
            for text, metadata, distance in zip(
                result["documents"][0], result["metadatas"][0], result["distances"][0]
            )
        ]
        scores = self.reranker.predict([(question, item["text"]) for item in candidates])
        for item, score in zip(candidates, scores):
            item["score"] = float(score)
        return sorted(candidates, key=lambda item: item["score"], reverse=True)[
            : config.RERANK_TOP_K
        ]

    def clear(self) -> None:
        self.client.delete_collection("company_documents")
        self.collection = self.client.get_or_create_collection(
            name="company_documents", metadata={"hnsw:space": "cosine"}
        )
