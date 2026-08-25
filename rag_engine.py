"""Grounded RAG engine with hallucination reduction and confidence checks."""

import json
import logging
import urllib.request
from typing import Any

import config
from hybrid_retrieval import HybridVectorStore


logger = logging.getLogger(__name__)


class GroundedRagEngine:
    """Answer questions with grounding in retrieved documents, minimizing hallucination."""
    
    def __init__(self, store: HybridVectorStore | None = None):
        self.store = store or HybridVectorStore()

    def answer(self, question: str) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
        """Generate a grounded answer with hallucination reduction.
        
        Args:
            question: User question
            
        Returns:
            Tuple of (answer, retrieved_chunks, confidence_metrics)
        """
        # Retrieve with hybrid search
        results = self.store.hybrid_search(question)
        
        confidence_metrics = {
            "num_results": len(results),
            "top_score": results[0]["rerank_score"] if results else 0.0,
            "confidence_level": "low",
        }
        
        # Hallucination check 1: Minimum retrieval score
        if not results or results[0]["rerank_score"] < config.MIN_RETRIEVAL_SCORE:
            answer = (
                "I could not find sufficient evidence in the indexed documents to answer "
                "that question. Please rephrase or provide more details."
            )
            confidence_metrics["confidence_level"] = "insufficient"
            return answer, results, confidence_metrics
        
        # Hallucination check 2: Hybrid agreement (if enabled)
        if config.REQUIRE_HYBRID_AGREEMENT:
            semantic_min = min(
                (r.get("semantic_score", 0.0) for r in results),
                default=0.0
            )
            bm25_min = min(
                (r.get("bm25_score", 0.0) for r in results),
                default=0.0
            )
            
            if (
                semantic_min < config.MIN_SEMANTIC_SCORE
                or bm25_min < config.MIN_BM25_SCORE
            ):
                answer = (
                    "The question matches some documents, but the evidence is not consistent "
                    "between keyword and semantic search. I cannot confidently answer."
                )
                confidence_metrics["confidence_level"] = "inconsistent"
                return answer, results, confidence_metrics
        
        confidence_metrics["confidence_level"] = "high" if results[0]["rerank_score"] > 0.5 else "medium"
        
        # Build context from top results
        context_parts = []
        for i, item in enumerate(results[:config.RERANK_TOP_K], 1):
            source = item["metadata"].get("source", "unknown")
            heading = item["metadata"].get("heading_path", "")
            page = item["metadata"].get("page_number", "?")
            
            context_parts.append(
                f"[Ref {i}] Source: {source}, Section: {heading}, Page: {page}\n{item['text']}"
            )
        
        context = "\n\n---\n\n".join(context_parts)
        
        # System prompt with strong grounding instruction
        system_prompt = (
            "You are a private document assistant. You MUST answer ONLY from the provided "
            "retrieved context. Rules:\n"
            "1. Every claim must be directly supported by the context.\n"
            "2. If the context does not answer the question, say 'The indexed documents do not contain that information.'\n"
            "3. Always cite your sources using [Ref N].\n"
            "4. Do not invent facts or use outside knowledge.\n"
            "5. If you are uncertain, express that uncertainty clearly.\n"
        )
        
        prompt = (
            f"{system_prompt}\n\n"
            f"Question: {question}\n\n"
            f"Retrieved Context:\n{context}\n\n"
            f"Answer (grounded in context, with citations):"
        )
        
        # Call Ollama
        try:
            answer = self._call_ollama(prompt)
            confidence_metrics["model"] = config.OLLAMA_MODEL
        except Exception as e:
            logger.error(f"Ollama call failed: {e}")
            answer = f"Error generating answer: {e}"
            confidence_metrics["error"] = str(e)
        
        return answer, results, confidence_metrics

    @staticmethod
    def _call_ollama(prompt: str) -> str:
        """Call Ollama API for text generation."""
        payload = json.dumps({
            "model": config.OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "temperature": config.LLM_TEMPERATURE,
        }).encode("utf-8")
        
        request = urllib.request.Request(
            f"{config.OLLAMA_BASE_URL}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                data = json.loads(response.read().decode("utf-8"))
                return data.get("response", "").strip()
        except urllib.error.URLError as e:
            raise RuntimeError(
                f"Could not reach Ollama at {config.OLLAMA_BASE_URL}. "
                f"Is Ollama running? Error: {e}"
            )
