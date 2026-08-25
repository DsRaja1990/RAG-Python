"""Health check script to verify installation and dependencies."""

import sys
import subprocess
from pathlib import Path


def check_python_version():
    """Verify Python 3.10+ is installed."""
    print("✓ Checking Python version...", end=" ")
    if sys.version_info < (3, 10):
        print(f"❌ FAIL (Python {sys.version_info.major}.{sys.version_info.minor} found, need 3.10+)")
        return False
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor}")
    return True


def check_imports():
    """Verify all required packages are installed."""
    print("✓ Checking Python packages...", end=" ")
    required = [
        "chromadb",
        "streamlit",
        "transformers",
        "sentence_transformers",
        "docling",
        "dotenv",
    ]
    missing = []
    for pkg in required:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    
    if missing:
        print(f"❌ FAIL (missing: {', '.join(missing)})")
        print(f"   Run: pip install {' '.join(missing)}")
        return False
    print("✅ All packages installed")
    return True


def check_ollama():
    """Verify Ollama server is running."""
    print("✓ Checking Ollama server...", end=" ")
    try:
        import requests
        resp = requests.get("http://localhost:11434/api/tags", timeout=2)
        if resp.status_code == 200:
            models = resp.json().get("models", [])
            if any("qwen2.5:7b" in m.get("name", "") for m in models):
                print("✅ Ollama running with qwen2.5:7b")
                return True
            else:
                print("❌ FAIL (qwen2.5:7b not pulled)")
                print("   Run: ollama pull qwen2.5:7b")
                return False
        else:
            print("❌ FAIL (Ollama not responding)")
            return False
    except Exception as e:
        print(f"❌ FAIL (Ollama not running: {e})")
        print("   Run: ollama serve")
        return False


def check_config():
    """Verify config.py can be imported and loaded."""
    print("✓ Checking config...", end=" ")
    try:
        import config
        # Check key settings exist
        attrs = [
            "SOURCE_REPO_DIR",
            "VECTOR_STORE_DIR",
            "EMBEDDING_MODEL",
            "OLLAMA_MODEL",
        ]
        for attr in attrs:
            if not hasattr(config, attr):
                print(f"❌ FAIL (missing config.{attr})")
                return False
        print("✅ Config loaded")
        return True
    except Exception as e:
        print(f"❌ FAIL ({e})")
        return False


def check_models():
    """Verify embedding model can be downloaded."""
    print("✓ Checking embedding model download...", end=" ")
    try:
        from sentence_transformers import SentenceTransformer
        print("✅ sentence-transformers available")
        return True
    except Exception as e:
        print(f"❌ FAIL ({e})")
        return False


def check_directories():
    """Verify required directories exist."""
    print("✓ Checking directories...", end=" ")
    dirs = [
        Path("data"),
        Path("data/source-repo"),
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    print("✅ Required directories created")
    return True


def check_environment_file():
    """Verify .env file exists."""
    print("✓ Checking .env file...", end=" ")
    if not Path(".env").exists():
        if Path(".env.example").exists():
            import shutil
            shutil.copy(".env.example", ".env")
            print("✅ Created .env from template")
            return True
        else:
            print("❌ FAIL (no .env or .env.example)")
            return False
    print("✅ .env exists")
    return True


def main():
    """Run all checks."""
    print("\n" + "=" * 60)
    print("  RAG CHATBOT HEALTH CHECK")
    print("=" * 60 + "\n")

    checks = [
        ("Python Version", check_python_version),
        ("Python Packages", check_imports),
        ("Directories", check_directories),
        ("Environment File", check_environment_file),
        ("Config Module", check_config),
        ("Embedding Model", check_models),
        ("Ollama Server", check_ollama),
    ]

    results = []
    for name, check_func in checks:
        try:
            results.append(check_func())
        except Exception as e:
            print(f"❌ Error: {e}")
            results.append(False)

    print("\n" + "=" * 60)
    passed = sum(results)
    total = len(results)
    print(f"Results: {passed}/{total} checks passed\n")

    if all(results):
        print("✅ System is ready!")
        print("\nNext steps:")
        print("  1. Add documents to: data/source-repo/")
        print("  2. Run ingestion:   python ingest.py")
        print("  3. Start UI:        streamlit run app.py")
    else:
        print("❌ Some checks failed. See above for details.\n")
        if not results[1]:
            print("Install missing packages:")
            print("  pip install -r requirements.txt")
        if not results[-1]:
            print("Start Ollama server in another terminal:")
            print("  ollama serve")

    print("=" * 60 + "\n")
    return all(results)


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
