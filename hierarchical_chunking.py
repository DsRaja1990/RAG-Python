"""Hierarchical parent-child chunking with semantic context preservation."""

import logging
import re
from dataclasses import dataclass, field

from transformers import AutoTokenizer

import config


logger = logging.getLogger(__name__)


@dataclass
class ParentChunk:
    """Complete logical section with heading hierarchy."""
    text: str
    source: str
    heading_path: str
    page_number: int = 0
    children: list["ChildChunk"] = field(default_factory=list)
    parent_id: str = ""

    def __post_init__(self):
        if not self.parent_id:
            self.parent_id = f"{self.source}:parent:{id(self)}"


@dataclass
class ChildChunk:
    """Token-sized searchable segment within a parent."""
    text: str
    source: str
    heading_path: str
    parent_id: str
    child_index: int
    page_number: int = 0


class HierarchicalChunker:
    def __init__(self):
        """Initialize tokenizer for accurate token counting."""
        self.tokenizer = AutoTokenizer.from_pretrained(config.EMBEDDING_MODEL)

    def chunk_markdown(self, markdown: str, source: str, page_number: int = 0) -> tuple[list[ParentChunk], list[ChildChunk]]:
        """Split markdown into parent sections and child token-sized chunks.
        
        Args:
            markdown: Full document text
            source: Source file path
            page_number: Starting page number
            
        Returns:
            Tuple of (parent_chunks, child_chunks)
        """
        sections = self._extract_sections(markdown)
        parents: list[ParentChunk] = []
        children: list[ChildChunk] = []
        
        for heading_path, section_text in sections:
            parent = ParentChunk(
                text=section_text,
                source=source,
                heading_path=heading_path,
                page_number=page_number,
            )
            parents.append(parent)
            
            section_children = self._create_child_chunks(
                section_text, source, heading_path, parent.parent_id, page_number
            )
            parent.children = section_children
            children.extend(section_children)
        
        if config.VERBOSE:
            logger.info(f"Created {len(parents)} parent chunks and {len(children)} child chunks from {source}")
        
        return parents, children

    @staticmethod
    def _extract_sections(markdown: str) -> list[tuple[str, str]]:
        """Extract sections by heading hierarchy.
        
        Returns:
            List of (heading_path, section_text) tuples
        """
        headings: list[str] = []
        sections: list[tuple[str, str]] = []
        body: list[str] = []
        
        for line in markdown.splitlines():
            match = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
            if match:
                if body:
                    sections.append((" > ".join(headings), "\n".join(body).strip()))
                    body = []
                level = len(match.group(1))
                headings = headings[: level - 1] + [match.group(2)]
                body.append(line)
            else:
                body.append(line)
        
        if body:
            sections.append((" > ".join(headings), "\n".join(body).strip()))
        
        return [(heading, text) for heading, text in sections if text.strip()]

    def _create_child_chunks(
        self, text: str, source: str, heading_path: str, parent_id: str, page_number: int
    ) -> list[ChildChunk]:
        """Create child chunks from a section, respecting token boundaries.
        
        Each child chunk preserves:
        - The heading context as a prefix
        - Token size limits
        - Overlap for continuity
        """
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not token_ids:
            return []
        
        children: list[ChildChunk] = []
        step = max(1, config.CHILD_CHUNK_SIZE - config.CHILD_CHUNK_OVERLAP)
        child_idx = 0
        
        for start in range(0, len(token_ids), step):
            end = start + config.CHILD_CHUNK_SIZE
            window = token_ids[start:end]
            
            if not window:
                continue
            
            chunk_text = self.tokenizer.decode(window, skip_special_tokens=True).strip()
            
            prefix = ""
            if heading_path:
                prefix = f"**Context:** {heading_path}\n\n"
            
            child = ChildChunk(
                text=prefix + chunk_text,
                source=source,
                heading_path=heading_path,
                parent_id=parent_id,
                child_index=child_idx,
                page_number=page_number,
            )
            children.append(child)
            child_idx += 1
        
        return children


def chunk_document(markdown: str, source: str, page_number: int = 0) -> tuple[list[ParentChunk], list[ChildChunk]]:
    """Convenience function to chunk a single document."""
    chunker = HierarchicalChunker()
    return chunker.chunk_markdown(markdown, source, page_number)
