# API Reference

## Question Answering Endpoint

The private document assistant provides a single interface for grounded question answering.

### Method: GroundedRagEngine.answer()

```python
def answer(question: str) -> tuple[str, list[dict], dict]:
    """
    Generate a grounded answer based on indexed documents.
    
    Args:
        question: User's question text
        
    Returns:
        (answer_text, retrieved_chunks, confidence_metrics)
    """
```

### Parameters

- **question** (str): The user's natural language question

### Returns

1. **answer_text** (str): Grounded answer with source citations
2. **retrieved_chunks** (list[dict]): List of relevant document chunks with:
   - `text`: Chunk content
   - `metadata.source`: File path
   - `metadata.heading_path`: Section hierarchy
   - `metadata.page_number`: Page reference
   - `semantic_score`: Embedding similarity (0-1)
   - `bm25_score`: Keyword relevance
   - `rerank_score`: Cross-encoder score (0-1)
   - `rrf_score`: Reciprocal Rank Fusion score

3. **confidence_metrics** (dict): Quality indicators:
   - `num_results`: Number of retrieved chunks
   - `top_score`: Best rerank score
   - `confidence_level`: "high" / "medium" / "low" / "insufficient"
   - `model`: LLM model name
   - `error` (optional): Error message if generation failed

### Example Usage

```python
from rag_engine import GroundedRagEngine

engine = GroundedRagEngine()
answer, chunks, metrics = engine.answer("What is the system architecture?")

print(f"Answer: {answer}")
print(f"Confidence: {metrics['confidence_level']}")
print(f"Retrieved {len(chunks)} chunks")
```

### Hallucination Reduction Thresholds

| Threshold | Default | Meaning |
|-----------|---------|---------|
| `MIN_RETRIEVAL_SCORE` | 0.25 | Minimum top-result rerank score to answer |
| `MIN_SEMANTIC_SCORE` | 0.35 | Minimum semantic score (0-1) when hybrid agreement enabled |
| `MIN_BM25_SCORE` | 0.1 | Minimum BM25 score when hybrid agreement enabled |
| `REQUIRE_HYBRID_AGREEMENT` | false | Require both search methods to agree |

### Example Responses

**High Confidence**
```
Question: "What is BAAI/bge-m3?"
Confidence: high
Answer: "BAAI/bge-m3 is a multilingual dense embedding model [Ref 1] with 384 dimensions [Ref 1]. 
It is recommended for semantic search in private environments [Ref 1]."
```

**Low Confidence (Insufficient Evidence)**
```
Question: "What is the CEO's favorite color?"
Confidence: insufficient
Answer: "I could not find sufficient evidence in the indexed documents to answer that question. 
Please rephrase or provide more details."
```

## Hybrid Retrieval Pipeline

### Semantic Search
- Model: BAAI/bge-m3 (384-dim embeddings)
- Storage: Chroma persistent vector DB
- Distance: Cosine similarity
- Top K: 12 results by default

### BM25 Keyword Search
- Algorithm: Best Matching 25 with IDF weighting
- Index: In-memory inverted index
- Top K: 12 results by default

### Reciprocal Rank Fusion
- Formula: `RRF(d) = Σ(1 / (k + rank(d)))` where k=60
- Combines semantic and keyword ranks
- Deduplicates and merges result lists

### Cross-Encoder Reranking
- Model: BAAI/bge-reranker-v2-m3
- Input: Query + candidate document pairs
- Output: Relevance score (0-1)
- Top K: 6 results after reranking

## Configuration Environment Variables

```bash
# Paths
SOURCE_REPO_DIR=./data/source-repo
DOCUMENTS_DIR=./data/documents
MARKDOWN_DIR=./data/markdown
VECTOR_STORE_DIR=./data/chroma
ARTIFACTS_DIR=./data/artifacts

# Models
EMBEDDING_MODEL=BAAI/bge-m3
RERANKER_MODEL=BAAI/bge-reranker-v2-m3

# Retrieval
RETRIEVAL_TOP_K=12
BM25_TOP_K=12
SEMANTIC_TOP_K=12
RRF_K=60
RERANK_TOP_K=6

# Hallucination Thresholds
MIN_RETRIEVAL_SCORE=0.25
MIN_SEMANTIC_SCORE=0.35
MIN_BM25_SCORE=0.1
REQUIRE_HYBRID_AGREEMENT=false

# LLM
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:7b
LLM_TEMPERATURE=0.1
LLM_MAX_NEW_TOKENS=1024
```
