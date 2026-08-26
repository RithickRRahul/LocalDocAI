"""Unit tests for core/pdf_loader.py."""

from pathlib import Path

import pymupdf
import pytest

from core.pdf_loader import extract_pages_from_pdf


@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    """Creates a temporary multi-page PDF for test verification."""
    pdf_path = tmp_path / "test_document.pdf"
    doc = pymupdf.open()
    
    # Page 1
    page1 = doc.new_page()
    page1.insert_text((50, 50), "Amazon SDE Interview Process Overview\nRound 1: Online Assessment with 2 Coding Questions.")
    
    # Page 2
    page2 = doc.new_page()
    page2.insert_text((50, 50), "Round 2: Technical Phone Screen with System Design basics.")
    
    # Page 3
    page3 = doc.new_page()
    page3.insert_text((50, 50), "Final Onsite: 4 Rounds including Bar Raiser and Leadership Principles.")
    
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


def test_extract_pages_success(sample_pdf: Path):
    pages = extract_pages_from_pdf(sample_pdf)
    assert len(pages) == 3
    assert pages[0].page_number == 1
    assert "Online Assessment" in pages[0].text
    assert pages[1].page_number == 2
    assert "Technical Phone Screen" in pages[1].text
    assert pages[2].page_number == 3
    assert "Bar Raiser" in pages[2].text
    assert pages[0].source_name == "test_document.pdf"


def test_file_not_found():
    with pytest.raises(FileNotFoundError):
        extract_pages_from_pdf("non_existent_file.pdf")


def test_invalid_extension(tmp_path: Path):
    txt_file = tmp_path / "doc.txt"
    txt_file.write_text("Hello world", encoding="utf-8")
    with pytest.raises(ValueError, match="not a PDF"):
        extract_pages_from_pdf(txt_file)
