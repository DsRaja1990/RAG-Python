"""OCR and document extraction using Docling with proper configuration."""

import logging
from pathlib import Path

from docling.document_converter import DocumentConverter, ConversionStatus
from docling_core.types.doc import DoclingDocument

import config


logger = logging.getLogger(__name__)


SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".docx", ".md", ".txt"}


class OCRDocumentConverter:
    def __init__(self):
        """Initialize Docling converter with OCR enabled."""
        self.converter = DocumentConverter(
            allow_pooling=True,
            use_ocr=config.ENABLE_OCR,
            ocromize_pdf=config.OCROMIZE_PDF,
        )

    def convert(self, path: str | Path) -> tuple[DoclingDocument, str]:
        """Convert document to Docling format and extract Markdown.
        
        Returns:
            Tuple of (DoclingDocument, markdown_string)
        
        Raises:
            ValueError: If file type not supported
            Exception: If conversion fails
        """
        source = Path(path)
        if source.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {source.suffix}")
        
        if config.VERBOSE:
            logger.info(f"Converting {source.name}...")
        
        result = self.converter.convert(source)
        
        if result.status != ConversionStatus.SUCCESS:
            raise Exception(f"Conversion failed for {source.name}: {result.status}")
        
        markdown = result.document.export_to_markdown()
        cleaned = self._clean_markdown(markdown)
        
        if config.VERBOSE:
            logger.info(f"Extracted {len(cleaned)} characters from {source.name}")
        
        return result.document, cleaned

    @staticmethod
    def _clean_markdown(markdown: str) -> str:
        """Remove redundant blank lines while preserving structure."""
        lines = [line.rstrip() for line in markdown.replace("\r\n", "\n").split("\n")]
        cleaned: list[str] = []
        previous_blank = False
        for line in lines:
            is_blank = not line.strip()
            if is_blank and previous_blank:
                continue
            cleaned.append(line)
            previous_blank = is_blank
        return "\n".join(cleaned).strip() + "\n"


def ingest_directory(directory: str | Path, recursive: bool = True) -> dict[str, str]:
    """Ingest all supported documents from a directory.
    
    Args:
        directory: Path to directory
        recursive: Scan subdirectories
        
    Returns:
        Dict mapping source path to markdown content
    """
    converter = OCRDocumentConverter()
    documents: dict[str, str] = {}
    
    directory = Path(directory)
    if not directory.exists():
        logger.warning(f"Directory not found: {directory}")
        return documents
    
    pattern = "**/*" if recursive else "*"
    for source_path in sorted(directory.glob(pattern)):
        if not source_path.is_file():
            continue
        if source_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        
        try:
            _, markdown = converter.convert(source_path)
            documents[str(source_path)] = markdown
            logger.info(f"✓ Ingested {source_path.name}")
        except Exception as e:
            logger.error(f"✗ Failed to ingest {source_path.name}: {e}")
    
    logger.info(f"Total documents ingested: {len(documents)}")
    return documents
