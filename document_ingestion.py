"""Convert PDF and image documents into one structure-preserving Markdown string."""

from pathlib import Path

from docling.document_converter import DocumentConverter


SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


class DocumentIngestor:
    def __init__(self):
        self.converter = DocumentConverter()

    def convert_file(self, path: str | Path) -> str:
        source = Path(path)
        if source.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported document type: {source.suffix}")
        result = self.converter.convert(source)
        markdown = result.document.export_to_markdown()
        return self._clean_markdown(markdown)

    @staticmethod
    def _clean_markdown(markdown: str) -> str:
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


def ingest_directory(directory: str | Path) -> dict[str, str]:
    ingestor = DocumentIngestor()
    documents: dict[str, str] = {}
    for path in sorted(Path(directory).rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            documents[str(path)] = ingestor.convert_file(path)
    return documents
