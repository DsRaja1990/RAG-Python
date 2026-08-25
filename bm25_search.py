"""BM25 keyword search using sparse retrieval."""

import logging
import re
from collections import defaultdict

import config


logger = logging.getLogger(__name__)


class BM25Retriever:
    """BM25 (Best Matching 25) keyword search for exact term matching."""
    
    def __init__(self):
        self.documents: dict[str, str] = {}
        self.doc_ids: list[str] = []
        self.inverted_index: dict[str, set[int]] = defaultdict(set)
        self.doc_lengths: dict[int, int] = {}
        self.avg_doc_length = 0
        self.corpus_size = 0
        
        # BM25 parameters
        self.k1 = 1.5  # Term frequency saturation
        self.b = 0.75  # Length normalization

    def add_documents(self, doc_chunks: dict[str, str]) -> None:
        """Build index from documents.
        
        Args:
            doc_chunks: Dict mapping chunk ID to text
        """
        self.documents = doc_chunks
        self.doc_ids = list(doc_chunks.keys())
        self.inverted_index.clear()
        self.doc_lengths.clear()
        
        total_length = 0
        for doc_idx, doc_id in enumerate(self.doc_ids):
            text = doc_chunks[doc_id]
            tokens = self._tokenize(text)
            self.doc_lengths[doc_idx] = len(tokens)
            total_length += len(tokens)
            
            for token in set(tokens):
                self.inverted_index[token].add(doc_idx)
        
        self.corpus_size = len(self.doc_ids)
        self.avg_doc_length = total_length / max(1, self.corpus_size)
        
        if config.VERBOSE:
            logger.info(f"BM25: Indexed {self.corpus_size} documents, {len(self.inverted_index)} unique terms")

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Search documents using BM25 ranking.
        
        Args:
            query: Search query
            top_k: Number of results to return
            
        Returns:
            List of (doc_id, score) tuples
        """
        if not self.doc_ids:
            return []
        
        query_tokens = self._tokenize(query)
        scores: dict[int, float] = defaultdict(float)
        
        for token in set(query_tokens):
            if token not in self.inverted_index:
                continue
            
            doc_freq = len(self.inverted_index[token])
            idf = self._compute_idf(doc_freq)
            
            for doc_idx in self.inverted_index[token]:
                term_freq = self._count_token_in_doc(token, self.documents[self.doc_ids[doc_idx]])
                doc_length = self.doc_lengths[doc_idx]
                
                bm25_score = idf * (
                    (self.k1 + 1) * term_freq
                ) / (
                    self.k1
                    * (
                        1
                        - self.b
                        + self.b * (doc_length / max(1, self.avg_doc_length))
                    )
                    + term_freq
                )
                scores[doc_idx] += bm25_score
        
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [
            (self.doc_ids[doc_idx], score)
            for doc_idx, score in ranked[:top_k]
        ]

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Basic tokenization: lowercase, alphanumeric, no stopwords filtering."""
        text = text.lower()
        tokens = re.findall(r'\b\w+\b', text)
        return tokens

    def _compute_idf(self, doc_freq: int) -> float:
        """Inverse document frequency."""
        return max(0.0, (self.corpus_size - doc_freq + 0.5) / (doc_freq + 0.5))

    @staticmethod
    def _count_token_in_doc(token: str, doc: str) -> int:
        """Count occurrences of token in document."""
        tokens = BM25Retriever._tokenize(doc)
        return tokens.count(token)
