# Private Company Document Assistant

A **production-ready local-first RAG chatbot** for private company documents: PDFs, images, Word files, Markdown, and source code.

## Architecture Overview

```
PDF/Image/Markdown Input
        ↓
   OCR Extraction (Docling with layout awareness)
        ↓
  Structure-Aware Parsing (headings, tables, lists, code blocks)
        ↓
    Hierarchical Chunking
   ├─ Parent chunks: complete logical sections
   └─ Child chunks: token-sized searchable segments
        ↓
   Dual-Index Hybrid Retrieval
   ├─ Semantic: BAAI/bge-m3 embeddings → Chroma vector DB
   └─ Keyword: BM25 inverted index
        ↓
  Reciprocal Rank Fusion (RRF)
        ↓
  Cross-Encoder Reranking (BAAI/bge-reranker-v2-m3)
        ↓
  Grounded Answer Generation (Ollama local LLM)
        ↓
  Answer with source citations and confidence score
```

## Key Features

✅ **Private by default**: All data stays on-device  
✅ **Hybrid retrieval**: Semantic + keyword search with RRF  
✅ **Hierarchical chunks**: Parent-child structure preserves context  
✅ **OCR-enabled**: Scanned PDFs and images with text extraction  
✅ **Structure-aware**: Preserves headings, tables, lists, code blocks  
✅ **Hallucination reduction**: Confidence scoring, source citations, evidence validation  
✅ **Grounded answers**: Enforced answering only from retrieved documents  
✅ **Streamlit UI**: Simple web interface for questions  

## Quick Start

### Prerequisites
- Python 3.10+
- 8GB+ RAM
- Ollama installed and running

### Installation

1. **Clone and setup**
   ```bash
   cd c:\Users\Dhanasimmaraja\Documents\RAG
   pip install -r requirements.txt
   ```

2. **Install Ollama and a model**
   ```bash
   # Download from https://ollama.ai
   ollama pull qwen2.5:7b
   ollama serve &
   ```

3. **Add documents**
   ```bash
   # Place PDFs, images, Markdown in data/source-repo/
   # Or clone a Git repository:
   git clone https://github.com/your-org/your-repo.git data/source-repo/
   ```

4. **Ingest with OCR and indexing**
   ```bash
   python ingest.py
   # Extracts text, builds hierarchical chunks, creates indices
   # Writes Markdown to data/markdown/
   ```

5. **Start chatbot**
   ```bash
   streamlit run app.py
   # Opens http://localhost:8501
   ```

## Models and Embedding Engines

### Recommended: BAAI/bge-m3 (Hugging Face Local)
- **Embeddings**: BAAI/bge-m3 (384-dim, multilingual)
- **Reranking**: BAAI/bge-reranker-v2-m3 (cross-encoder)
- **Advantages**: Strong semantic understanding, runs locally, no API costs
- **Size**: ~500MB + ~200MB
- **Latency**: ~50-100ms per query (GPU) or ~200ms (CPU)

### Alternative 1: Ollama (Fully Local)
- **Embeddings**: `ollama pull bge-m3` or `ollama pull nomic-embed-text`
- **Advantages**: Single service for embeddings + generation
- **Trade-off**: Slightly lower embedding quality

### Alternative 2: OpenAI (Highest Quality, Hosted)
- **Embeddings**: `text-embedding-3-large`
- **Advantages**: Best embedding quality
- **Trade-off**: Data leaves private environment, monthly API costs

**We recommend BAAI/bge-m3 for privacy + performance balance.**

## Hybrid Retrieval + RRF

1. **Semantic Search** (BAAI/bge-m3 + Chroma)
   - Dense vector embeddings
   - Captures meaning and context
   - Top-12 results

2. **BM25 Keyword Search** (Inverted Index)
   - Exact term matching
   - Fast sparse retrieval
   - Top-12 results

3. **Reciprocal Rank Fusion**
   - Merges both ranking lists
   - Formula: `1 / (k + rank)` where k=60
   - Deduplicates and combines scores

4. **Cross-Encoder Reranking** (BAAI/bge-reranker-v2-m3)
   - Precision scoring for top candidates
   - Returns top-6 refined results

## Hallucination Reduction

Multiple layers prevent false answers:

1. **Minimum Score Threshold** (configurable)
   - Reject answers if top result < `MIN_RETRIEVAL_SCORE` (default: 0.25)
   - Return "not found" instead of guessing

2. **Hybrid Agreement** (optional)
   - Require both semantic AND keyword search to agree
   - Flag inconsistent results
   - Enable: `REQUIRE_HYBRID_AGREEMENT=true`

3. **Strong System Prompt**
   - Explicit instruction: "Answer ONLY from context"
   - No outside knowledge allowed
   - Require source citations [Ref 1], [Ref 2], etc.

4. **Evidence Validation**
   - Track semantic score, BM25 score, rerank score
   - Confidence levels: high / medium / low / insufficient
   - Return metrics with every answer

5. **Graceful Abstention**
   - "The indexed documents do not contain that information."
   - Better than hallucinating

## Configuration

Edit `.env` to customize (or copy `.env.example`):

```bash
# Paths
SOURCE_REPO_DIR=./data/source-repo
MARKDOWN_DIR=./data/markdown
VECTOR_STORE_DIR=./data/chroma

# Embedding models (local)
EMBEDDING_MODEL=BAAI/bge-m3
RERANKER_MODEL=BAAI/bge-reranker-v2-m3

# Retrieval parameters
RETRIEVAL_TOP_K=12          # Initial semantic results
BM25_TOP_K=12               # BM25 keyword results
RERank_TOP_K=6              # Final reranked results
RRF_K=60                    # RRF fusion parameter

# Hallucination thresholds
MIN_RETRIEVAL_SCORE=0.25    # Confidence threshold
MIN_SEMANTIC_SCORE=0.35     # Semantic match threshold
MIN_BM25_SCORE=0.1          # Keyword match threshold
REQUIRE_HYBRID_AGREEMENT=false  # Require both retrieval methods to agree

# Local LLM (Ollama)
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:7b
LLM_TEMPERATURE=0.1         # Lower = more deterministic
LLM_MAX_NEW_TOKENS=1024

# Logging
VERBOSE=false               # Set true for debug output
```

## File Structure

```
RAG/
├── config.py                 # Configuration loader
├── ocr_extractor.py          # Docling-based OCR
├── hierarchical_chunking.py  # Parent-child chunks
├── bm25_search.py            # Keyword search
├── hybrid_retrieval.py       # Semantic + keyword + RRF + reranking
├── rag_engine.py             # Grounded answer generation
├── ingest.py                 # CLI ingestion pipeline
├── app.py                    # Streamlit chatbot UI
├── requirements.txt          # Python dependencies
├── .env.example              # Configuration template
├── README.md                 # This file
└── data/
    ├── source-repo/          # Input documents (add your docs here)
    ├── markdown/             # Extracted Markdown (auto-generated)
    └── chroma/               # Vector database (auto-generated)
```

## Usage Examples

### Programmatic

```python
from rag_engine import GroundedRagEngine

engine = GroundedRagEngine()
answer, chunks, metrics = engine.answer("What is the project architecture?")

print(f"Answer: {answer}")
print(f"Confidence: {metrics['confidence_level']}")
print(f"Retrieved {len(chunks)} chunks")
for chunk in chunks:
    print(f"  - {chunk['metadata']['source']}: {chunk['metadata']['heading_path']}")
```

### CLI Ingestion

```bash
# Ingest documents with OCR
python ingest.py

# Ingest from custom path
python ingest.py ./path/to/documents

# Clear indices and rebuild
python ingest.py --clear

# Verbose logging
VERBOSE=true python ingest.py
```

### Web UI

```bash
streamlit run app.py
```

- Opens http://localhost:8501
- Chat interface with retrieved sources
- Confidence level display
- Session history

## Performance Tuning

### For Higher Accuracy
- Increase `RERANK_TOP_K` from 6 to 10
- Lower `MIN_RETRIEVAL_SCORE` from 0.25 to 0.15
- Enable `REQUIRE_HYBRID_AGREEMENT=true`

### For Faster Answers
- Reduce `SEMANTIC_TOP_K` from 12 to 6
- Reduce `BM25_TOP_K` from 12 to 6
- Use smaller LLM: `OLLAMA_MODEL=qwen2.5:3b`

### For Lower Hallucinations
- Increase `MIN_RETRIEVAL_SCORE` from 0.25 to 0.35
- Enable `REQUIRE_HYBRID_AGREEMENT=true`
- Lower `LLM_TEMPERATURE` from 0.1 to 0.05

## Troubleshooting

| Issue | Solution |
|-------|----------|
| "Could not reach Ollama" | Ensure `ollama serve` is running |
| "No documents found" | Check `SOURCE_REPO_DIR` path and file extensions |
| "Models taking too long" | First run downloads embeddings (~700MB); cached after |
| "Out of memory" | Use `qwen2.5:3b` or reduce `PARENT_CHUNK_SIZE` |
| "Low answer quality" | Run `python ingest.py --clear` to rebuild indices |

## Documentation

- [ARCHITECTURE.md](data/source-repo/ARCHITECTURE.md) - System design details
- [API.md](data/source-repo/API.md) - API reference and examples
- [SETUP.md](data/source-repo/SETUP.md) - Detailed installation guide

## Production Deployment

- Docker support: See [SETUP.md](data/source-repo/SETUP.md#docker)
- Multi-node vector DB: Weaviate, Qdrant, Milvus
- Authentication: Add Nginx + OAuth2
- Load testing: See [SETUP.md](data/source-repo/SETUP.md#deployment)

## License

Private company use. See LICENSE file.

## Support

For issues, check troubleshooting above or enable `VERBOSE=true` for debug logs.