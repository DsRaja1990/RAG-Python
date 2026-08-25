"""Structure-aware Markdown chunking with token limits and heading context."""

import re
from dataclasses import dataclass

from transformers import AutoTokenizer

import config


@dataclass
class Chunk:
    text: str
    source: str
    heading_path: str
    index: int


def _sections(markdown: str) -> list[tuple[str, str]]:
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
    return [(heading, text) for heading, text in sections if text]


def chunk_markdown(markdown: str, source: str) -> list[Chunk]:
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    chunks: list[Chunk] = []
    for heading_path, section in _sections(markdown):
        prefix = f"Section context: {heading_path}\n\n" if heading_path else ""
        token_ids = tokenizer.encode(section, add_special_tokens=False)
        step = max(1, config.CHUNK_SIZE - config.CHUNK_OVERLAP)
        for start in range(0, len(token_ids), step):
            window = token_ids[start : start + config.CHUNK_SIZE]
            if not window:
                continue
            content = tokenizer.decode(window, skip_special_tokens=True).strip()
            chunks.append(Chunk(prefix + content, source, heading_path, len(chunks)))
    return chunks
