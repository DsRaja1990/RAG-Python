"""Configuration for the private company-document RAG application."""

import os
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()

# Paths
SOURCE_REPO_DIR = Path(os.getenv("SOURCE_REPO_DIR", "./data/source-repo"))
DOCUMENTS_DIR = Path(os.getenv("DOCUMENTS_DIR", "./data/documents"))
MARKDOWN_DIR = Path(os.getenv("MARKDOWN_DIR", "./data/markdown"))
VECTOR_STORE_DIR = os.getenv("VECTOR_STORE_DIR", "./data/chroma")
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", "./data/artifacts"))

# Embedding and retrieval
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")

# OCR and document extraction
ENABLE_OCR = os.getenv("ENABLE_OCR", "true").lower() == "true"
OCROMIZE_PDF = os.getenv("OCROMIZE_PDF", "true").lower() == "true"

# Hierarchical chunking
PARENT_CHUNK_SIZE = int(os.getenv("PARENT_CHUNK_SIZE", "2048"))
CHILD_CHUNK_SIZE = int(os.getenv("CHILD_CHUNK_SIZE", "512"))
CHILD_CHUNK_OVERLAP = int(os.getenv("CHILD_CHUNK_OVERLAP", "128"))

# Hybrid retrieval
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "12"))
BM25_TOP_K = int(os.getenv("BM25_TOP_K", "12"))
SEMANTIC_TOP_K = int(os.getenv("SEMANTIC_TOP_K", "12"))
RRF_K = int(os.getenv("RRF_K", "60"))
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "6"))

# Hallucination reduction
MIN_RETRIEVAL_SCORE = float(os.getenv("MIN_RETRIEVAL_SCORE", "0.25"))
MIN_SEMANTIC_SCORE = float(os.getenv("MIN_SEMANTIC_SCORE", "0.35"))
MIN_BM25_SCORE = float(os.getenv("MIN_BM25_SCORE", "0.1"))
REQUIRE_HYBRID_AGREEMENT = os.getenv("REQUIRE_HYBRID_AGREEMENT", "false").lower() == "true"

# Ollama LLM
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))
LLM_MAX_NEW_TOKENS = int(os.getenv("LLM_MAX_NEW_TOKENS", "1024"))

# Logging
VERBOSE = os.getenv("VERBOSE", "false").lower() == "true"

# Backward compatibility aliases
MODEL_NAME = EMBEDDING_MODEL
CHUNK_SIZE = CHILD_CHUNK_SIZE
CHUNK_OVERLAP = CHILD_CHUNK_OVERLAP

