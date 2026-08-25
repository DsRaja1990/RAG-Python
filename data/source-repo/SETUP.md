# Installation and Setup Guide

## Prerequisites

- Python 3.10+
- Ollama installed and running
- 8GB+ RAM recommended

## Step 1: Install Python Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- `chromadb`: Vector database
- `docling`: PDF/image OCR and Markdown extraction
- `sentence-transformers`: BAAI embedding models
- `streamlit`: Web UI
- `transformers`: Model loading
- `torch`: Deep learning framework
- `python-dotenv`: Environment configuration

## Step 2: Install and Start Ollama

### On macOS/Linux:
```bash
# Install Ollama from https://ollama.ai
ollama serve &
```

### On Windows:
Download and install from https://ollama.ai/download/windows

Then pull a model:
```bash
ollama pull qwen2.5:7b
# Alternative: ollama pull llama2, qwen3:8b, mistral, etc.
```

## Step 3: Configure Environment

Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```

Edit `.env` to customize (or leave defaults):
```
EMBEDDING_MODEL=BAAI/bge-m3
RERANKER_MODEL=BAAI/bge-reranker-v2-m3
OLLAMA_MODEL=qwen2.5:7b
OLLAMA_BASE_URL=http://localhost:11434
MIN_RETRIEVAL_SCORE=0.25
VERBOSE=false
```

## Step 4: Prepare Documents

Place your documents in `data/source-repo/`:

Supported formats:
- `.pdf` (with OCR for scanned documents)
- `.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.bmp` (images)
- `.docx` (Word documents)
- `.md` (Markdown)
- `.txt` (Plain text)

Example:
```
data/source-repo/
├── ARCHITECTURE.md
├── API.md
├── USER_GUIDE.md
└── scanned-document.pdf
```

Or point to a Git repository:
```bash
git clone https://github.com/your-org/your-repo.git data/source-repo/
```

## Step 5: Ingest Documents

Run the ingestion pipeline:
```bash
python ingest.py
# Or with custom path:
python ingest.py ./path/to/documents

# To clear and rebuild indices:
python ingest.py --clear
```

This will:
1. Extract text from PDFs/images using OCR
2. Create Markdown files in `data/markdown/`
3. Build hierarchical parent-child chunks
4. Index chunks in Chroma vector database
5. Build BM25 keyword index
6. Display statistics

Example output:
```
INFO: Ingesting documents from: ./data/source-repo
INFO: Total documents: 3
INFO: ✓ ARCHITECTURE.md: 2 parent, 8 child chunks
INFO: ✓ API.md: 3 parent, 12 child chunks
INFO: ✓ scanned-document.pdf: 5 parent, 25 child chunks
============================================================
Total parent chunks: 10
Total child chunks indexed: 45
Vector store: ./data/chroma
Markdown files: ./data/markdown
============================================================
Ingestion complete! Ready to answer questions.
```

## Step 6: Start Chatbot

Launch the Streamlit app:
```bash
streamlit run app.py
```

Opens in browser at http://localhost:8501

### Ask Questions

Type your questions in the chat input. The system will:
1. Search using semantic + keyword hybrid retrieval
2. Rerank results with cross-encoder
3. Generate grounded answers with citations
4. Show confidence level and sources

## Troubleshooting

### "Could not reach Ollama at http://localhost:11434"
- Ensure Ollama is running: `ollama serve`
- Check Ollama URL in `.env`
- Try: `curl http://localhost:11434/api/tags`

### Models taking too long to download
- First run downloads embeddings and reranker (~700MB)
- Subsequent runs use cached models
- Check internet connection and disk space

### "No documents found"
- Verify `SOURCE_REPO_DIR` path exists
- Check file extensions are supported
- Run with `--clear` flag if indices corrupted

### Low answer quality
- Ensure documents are in `data/source-repo/`
- Run `python ingest.py --clear` to rebuild
- Adjust thresholds in `.env`:
  - Lower `MIN_RETRIEVAL_SCORE` if missing relevant docs
  - Increase `RERANK_TOP_K` for more context
  - Enable `REQUIRE_HYBRID_AGREEMENT=true` for critical queries

### Out of memory
- Use smaller LLM: `OLLAMA_MODEL=qwen2.5:3b`
- Reduce `PARENT_CHUNK_SIZE=1024`
- Use fewer documents initially

## Production Deployment

### Docker
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["streamlit", "run", "app.py", "--server.port=8000"]
```

### Multi-Node Retrieval
For large corpora, replace Chroma with:
- Weaviate
- Qdrant
- Milvus
- Pinecone (hosted)

Update `hybrid_retrieval.py` to use your vector database client.

### Access Control
Add authentication layer in front of Streamlit using:
- Nginx + basic auth
- OAuth2 proxy
- Streamlit Cloud
