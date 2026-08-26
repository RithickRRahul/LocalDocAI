"""Unit tests for core/chunker.py."""

import pytest

from core.chunker import chunk_pages
from core.pdf_loader import PageData


def test_chunk_pages_preserves_page_metadata():
    pages = [
        PageData(
            page_number=1,
            text="Short page 1 text.",
            total_pages=2,
            source_name="guide.pdf"
        ),
        PageData(
            page_number=2,
            text="Short page 2 text.",
            total_pages=2,
            source_name="guide.pdf"
        )
    ]
    
    chunks = chunk_pages(pages, chunk_size=200, chunk_overlap=50)
    assert len(chunks) == 2
    assert chunks[0].page_number == 1
    assert chunks[0].text == "Short page 1 text."
    assert chunks[1].page_number == 2
    assert chunks[1].text == "Short page 2 text."
    assert chunks[0].source_name == "guide.pdf"


def test_chunking_sliding_window():
    long_text = "Word " * 200  # ~1000 characters
    pages = [
        PageData(
            page_number=4,
            text=long_text,
            total_pages=5,
            source_name="manual.pdf"
        )
    ]
    
    chunks = chunk_pages(pages, chunk_size=300, chunk_overlap=50)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.page_number == 4
        assert chunk.source_name == "manual.pdf"
        assert len(chunk.text) <= 300


def test_invalid_overlap_raises_error():
    pages = [PageData(page_number=1, text="Sample", total_pages=1, source_name="doc.pdf")]
    with pytest.raises(ValueError, match="strictly less than"):
        chunk_pages(pages, chunk_size=100, chunk_overlap=100)
