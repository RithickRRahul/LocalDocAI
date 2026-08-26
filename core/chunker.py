"""Semantic / Sliding-Window Text Chunker with Page-Level Metadata Preservation."""

import uuid
from dataclasses import dataclass

from core.pdf_loader import PageData


@dataclass
class Chunk:
    """Represents an atomic text chunk with strict document & page provenance."""
    chunk_id: str
    text: str
    page_number: int
    source_name: str
    char_start: int
    char_end: int


def chunk_pages(
    pages: list[PageData],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[Chunk]:
    """
    Splits page-extracted text into overlapping chunks, retaining page provenance.

    Args:
        pages: List of PageData instances extracted from a PDF.
        chunk_size: Maximum character length of each chunk (default: 500).
        chunk_overlap: Overlap length between adjacent chunks (default: 100).

    Returns:
        A list of Chunk objects ready for vector embedding.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be strictly less than chunk_size ({chunk_size})"
        )

    chunks: list[Chunk] = []
    step = chunk_size - chunk_overlap

    for page in pages:
        text = page.text.strip()
        if not text:
            continue

        # If the page text fits comfortably in one chunk, emit it directly
        if len(text) <= chunk_size:
            chunk = Chunk(
                chunk_id=str(uuid.uuid4())[:8],
                text=text,
                page_number=page.page_number,
                source_name=page.source_name,
                char_start=0,
                char_end=len(text),
            )
            chunks.append(chunk)
            continue

        # Sliding window chunking with boundary safety
        start = 0
        text_len = len(text)

        while start < text_len:
            end = min(start + chunk_size, text_len)
            
            # If not at the very end, try to break at the last newline or space within the window
            if end < text_len:
                cut_candidate = text.rfind("\n", start + chunk_overlap, end)
                if cut_candidate == -1:
                    cut_candidate = text.rfind(" ", start + chunk_overlap, end)
                if cut_candidate != -1 and cut_candidate > start:
                    end = cut_candidate

            chunk_content = text[start:end].strip()
            if chunk_content:
                chunk = Chunk(
                    chunk_id=str(uuid.uuid4())[:8],
                    text=chunk_content,
                    page_number=page.page_number,
                    source_name=page.source_name,
                    char_start=start,
                    char_end=end,
                )
                chunks.append(chunk)

            if end >= text_len:
                break

            start += step

    return chunks
