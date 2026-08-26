"""PDF Extraction Module using PyMuPDF (fitz) with Page Metadata Tracking."""

from dataclasses import dataclass
from pathlib import Path

import pymupdf


@dataclass
class PageData:
    """Structured container for extracted page text and metadata."""
    page_number: int
    text: str
    total_pages: int
    source_name: str


def extract_pages_from_pdf(pdf_path: str | Path) -> list[PageData]:
    """
    Extracts text page-by-page from a PDF document, preserving page numbers.

    Args:
        pdf_path: Path to the target PDF file.

    Returns:
        A list of PageData objects containing clean text and page metadata.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is not a valid or readable PDF.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found at: {path.resolve()}")

    if path.suffix.lower() != ".pdf":
        raise ValueError(f"File '{path.name}' is not a PDF (expected .pdf extension).")

    try:
        doc = pymupdf.open(str(path))
    except (RuntimeError, OSError) as e:
        raise ValueError(f"Failed to open PDF document: {e}") from e

    total_pages = len(doc)
    if total_pages == 0:
        doc.close()
        raise ValueError(f"PDF '{path.name}' is empty and has 0 pages.")

    pages: list[PageData] = []
    source_name = path.name

    for page_idx in range(total_pages):
        page = doc[page_idx]
        raw_text = page.get_text("text")
        cleaned_text = raw_text.strip()
        
        # We record the page even if text is blank so page indexes remain 1-based and accurate
        pages.append(
            PageData(
                page_number=page_idx + 1,
                text=cleaned_text,
                total_pages=total_pages,
                source_name=source_name,
            )
        )

    doc.close()
    return pages
