# Project Architecture Guide

## Overview

This project implements a private document intelligence system for company knowledge retrieval.

### Core Components

Our RAG (Retrieval-Augmented Generation) system consists of:

1. **Document Ingestion**
   - PDF and image OCR with Docling
   - Markdown extraction with structure preservation
   - Automatic heading hierarchy detection

2. **Hierarchical Chunking**
   - Parent chunks: complete logical sections with full heading context
   - Child chunks: token-sized searchable segments within parents
   - Bidirectional linking for context retrieval

3. **Hybrid Retrieval**
   - Semantic search using BAAI/bge-m3 embeddings
   - BM25 keyword search for exact term matching
   - Reciprocal Rank Fusion to combine both rankings
   - Cross-encoder reranking for precision

4. **Grounded Answer Generation**
   - Ollama local LLM with strong grounding instructions
   - Citation of retrieved sources with page numbers
   - Confidence scoring and hallucination detection
   - Evidence validation before answer

### Data Flow

```
PDF/Image/Markdown Input
        ↓
    OCR Extraction (Docling)
        ↓
    Structure-Aware Parsing
        ↓
    Hierarchical Chunking
        ├─ Parent: Full section
        └─ Child: Token windows
        ↓
    Hybrid Indexing
    ├─ Semantic (Chroma/BAAI-bge-m3)
    └─ Keyword (BM25)
        ↓
    User Question
        ↓
    Hybrid Search + RRF
        ↓
    Cross-Encoder Reranking
        ↓
    Grounded Answer (Ollama)
        ↓
    Confident Result with Citations
```

## Embedding Models

### BAAI/bge-m3 (Recommended)
- **Type**: Multilingual dense embeddings
- **Dimensions**: 384
- **Strengths**: Strong semantic understanding, multilingual support, locally deployable
- **Use case**: Primary semantic search engine
- **Size**: ~500MB

### BAAI/bge-reranker-v2-m3 (Secondary)
- **Type**: Cross-encoder for precision reranking
- **Strengths**: Accurate relevance scoring after initial retrieval
- **Size**: ~200MB

### Alternative Embedding Models

1. **Ollama (Local)**
   - Commands: `ollama pull bge-m3` or `ollama pull nomic-embed-text`
   - Trade-off: Slightly lower quality, simpler local deployment
   - Advantage: Single service (Ollama) for both embeddings and generation

2. **OpenAI (Hosted)**
   - Model: `text-embedding-3-large`
   - Advantage: Highest quality embeddings
   - Disadvantage: Data leaves private environment, API costs

## Configuration

Environment variables in `.env`:
```
EMBEDDING_MODEL=BAAI/bge-m3
RERANKER_MODEL=BAAI/bge-reranker-v2-m3
OLLAMA_MODEL=qwen2.5:7b
OLLAMA_BASE_URL=http://localhost:11434
MIN_RETRIEVAL_SCORE=0.25
REQUIRE_HYBRID_AGREEMENT=false
```

## Hallucination Reduction Strategies

1. **Minimum Score Threshold**: Reject answers if top result scores below `MIN_RETRIEVAL_SCORE`
2. **Hybrid Agreement** (optional): Require both semantic and BM25 to agree when enabled
3. **Strong System Prompt**: Explicit instruction to answer only from context
4. **Source Citations**: Require model to cite retrieved chunks
5. **Confidence Metrics**: Track semantic score, BM25 score, rerank score
6. **Graceful Abstention**: Return "not found" rather than hallucinate

## Performance Tuning

### Accuracy
- Increase `RERANK_TOP_K` for more candidates to rerank
- Lower `MIN_RETRIEVAL_SCORE` if missing relevant results
- Enable `REQUIRE_HYBRID_AGREEMENT` for low-hallucination scenarios

### Speed
- Lower `SEMANTIC_TOP_K`, `BM25_TOP_K` for faster initial retrieval
- Decrease `RERANK_TOP_K` to reduce reranking time
- Use `qwen2.5:3b` instead of `qwen2.5:7b` for faster answers

### Memory
- Use smaller embedding model (depends on hardware)
- Reduce `PARENT_CHUNK_SIZE` to lower memory during indexing
- Use SQLite-backed Chroma instead of in-memory for large corpora
