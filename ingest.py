"""CLI: Convert documents with OCR, create hierarchical chunks, and build hybrid indices."""

import argparse
import logging
from pathlib import Path

import config
from ocr_extractor import ingest_directory
from hierarchical_chunking import chunk_document
from hybrid_retrieval import HybridVectorStore


logging.basicConfig(
    level=logging.INFO if not config.VERBOSE else logging.DEBUG,
    format="%(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest documents with OCR and build hierarchical RAG index"
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=str(config.SOURCE_REPO_DIR),
        help=f"Documents directory (default: {config.SOURCE_REPO_DIR})",
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Clear existing indices before indexing",
    )
    args = parser.parse_args()
    
    source_dir = Path(args.path)
    markdown_dir = config.MARKDOWN_DIR
    markdown_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize store
    store = HybridVectorStore()
    if args.clear:
        store.clear()
        logger.info("Cleared existing indices")
    
    # Step 1: Ingest documents with OCR
    logger.info(f"Ingesting documents from: {source_dir}")
    documents = ingest_directory(source_dir, recursive=True)
    
    if not documents:
        logger.warning("No documents found")
        return
    
    logger.info(f"Total documents: {len(documents)}")
    
    # Step 2: Save Markdown and chunk hierarchically
    total_parents = 0
    total_children = 0
    
    for source_path, markdown in documents.items():
        source = Path(source_path)
        
        # Save extracted Markdown
        md_filename = markdown_dir / f"{source.stem}.md"
        md_filename.write_text(markdown, encoding="utf-8")
        logger.info(f"Saved Markdown: {md_filename}")
        
        # Create hierarchical chunks
        parents, children = chunk_document(markdown, source_path)
        
        if not children:
            logger.warning(f"No chunks created for {source.name}")
            continue
        
        total_parents += len(parents)
        total_children += store.add_child_chunks(children)
        
        logger.info(
            f"✓ {source.name}: {len(parents)} parent, {len(children)} child chunks"
        )
    
    # Step 3: Summary
    logger.info("\n" + "="*60)
    logger.info(f"Total parent chunks: {total_parents}")
    logger.info(f"Total child chunks indexed: {total_children}")
    logger.info(f"Vector store: {config.VECTOR_STORE_DIR}")
    logger.info(f"Markdown files: {markdown_dir}")
    logger.info("="*60)
    logger.info("Ingestion complete! Ready to answer questions.")


if __name__ == "__main__":
    main()
