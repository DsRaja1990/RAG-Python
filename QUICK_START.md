# Quick Start Guide

## 30-Second Setup

This private RAG chatbot answers questions about your company documents using local models only (no external APIs).

### Prerequisites
- **Python 3.10+**
- **Ollama** (for local LLM inference)

### Step 1: Install Ollama & Pull Models

```bash
# Download Ollama from https://ollama.ai
# Then run:
ollama pull qwen2.5:7b
ollama pull nomic-embed-text  # Optional embedding fallback
```

Start Ollama (it runs in the background):
```bash
ollama serve
```

### Step 2: Install Python Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Add Your Documents

Place your documents in the `data/source-repo/` folder:
- **Supported formats:** .pdf, .docx, .txt, .md, .png, .jpg, .jpeg, .tif, .bmp
- **Example structure:**
  ```
  data/source-repo/
  ├── CompanyGuide.pdf
  ├── API_Documentation.docx
  ├── FAQ.txt
  └── Team_Handbook.md
  ```

### Step 4: Index Your Documents

```bash
python ingest.py
```

Output: 
- Extracted Markdown: `data/markdown/`
- Vector database: `data/chroma/`
- Console output showing chunk counts and statistics

### Step 5: Start the Chat Interface

```bash
streamlit run app.py
```

Open browser → http://localhost:8501

## Features

✅ **Private**: All processing local (no external APIs, no data leakage)  
✅ **Multilingual**: Handles English, Chinese, and 90+ languages  
✅ **Accurate**: Hybrid search (semantic + keyword) + cross-encoder reranking  
✅ **Grounded**: Cites sources and marks confidence levels  
✅ **Anti-Hallucination**: 5-layer validation prevents false answers  

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `ConnectionError: Failed to connect to Ollama` | Run `ollama serve` in another terminal |
| `No documents indexed` | Check `data/source-repo/` folder and run `python ingest.py --clear` |
| `Out of memory` | Reduce `CHILD_CHUNK_SIZE` in `.env` (e.g., 256) |
| `Slow answers` | Use `qwen2.5:3b` instead or reduce `RERANK_TOP_K` in `.env` |

## Customization

Edit `.env` to adjust:
- **Accuracy vs Speed**: `RERANK_TOP_K` (6→12 for more accuracy, 6→3 for speed)
- **Chunk Size**: `CHILD_CHUNK_SIZE` (512 is balanced, 256 for fine-grained, 1024 for broad)
- **LLM Model**: `OLLAMA_MODEL` (qwen2.5:7b, qwen2.5:3b, llama2, etc.)
- **Confidence Thresholds**: `MIN_RETRIEVAL_SCORE` (0.25 is default, lower for more answers)

## Full Documentation

- **README.md**: Architecture, setup guide, tuning recommendations
- **ARCHITECTURE.md**: System design and data flow
- **API.md**: GroundedRagEngine function reference
- **SETUP.md**: Detailed installation and troubleshooting

## What Happens Under the Hood

1. **Ingest Phase** (one-time):
   - Extract Markdown from PDFs/images using Docling (with OCR)
   - Create hierarchical chunks (parent sections + child windows)
   - Build dual indices: semantic (Chroma) + keyword (BM25)

2. **Query Phase** (every question):
   - Split question into tokens
   - Run semantic search (12 results) + BM25 search (12 results)
   - Fuse rankings using Reciprocal Rank Fusion
   - Rerank top candidates with BAAI cross-encoder
   - Generate grounded answer with citations
   - Compute confidence score based on retrieval quality

## Need Help?

- Check `.env.example` for all configuration options
- Review SETUP.md for common issues
- Look at retrieved sources panel in UI to debug retrieval quality
