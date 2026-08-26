"""Unit tests for core/rag_engine.py."""

from pathlib import Path

import pymupdf
import pytest

from core.rag_engine import REFUSAL_MESSAGE, RAGEngine
from core.vector_store import VectorStore


class MockOllamaClient:
    """Mock LLM client for deterministic testing."""
    def __init__(self, expected_response: str = "Mock answer"):
        self.expected_response = expected_response
        self.last_prompt = ""
        self.last_system_prompt = ""

    def generate(self, prompt: str, system_prompt: str = "") -> str:
        self.last_prompt = prompt
        self.last_system_prompt = system_prompt
        return self.expected_response

    def generate_stream(self, prompt: str, system_prompt: str = ""):
        self.last_prompt = prompt
        self.last_system_prompt = system_prompt
        for word in self.expected_response.split(" "):
            yield word + " "


@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    pdf_path = tmp_path / "amazon_guide.pdf"
    doc = pymupdf.open()
    
    # Page 1
    p1 = doc.new_page()
    p1.insert_text((50, 50), "Amazon Leadership Principles: Customer Obsession, Ownership, Bias for Action.")
    
    # Page 2
    p2 = doc.new_page()
    p2.insert_text((50, 50), "Technical interview rounds consist of 2 Data Structures & Algorithms rounds and 1 System Design round.")
    
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


def test_rag_engine_index_and_ask_grounded(sample_pdf: Path):
    mock_client = MockOllamaClient(expected_response="The rounds include 2 DSA rounds and 1 System Design round.")
    vector_store = VectorStore()
    rag = RAGEngine(vector_store=vector_store, llm_client=mock_client, similarity_threshold=0.1)

    summary = rag.index_pdf(sample_pdf)
    assert summary["pages"] == 2
    assert summary["chunks"] >= 2

    response = rag.ask("What are the technical rounds?")
    assert response.is_grounded is True
    assert "2 DSA rounds" in response.answer
    assert len(response.sources) > 0
    # Page 2 should be in sources
    source_pages = [s.page_number for s in response.sources]
    assert 2 in source_pages


def test_rag_engine_out_of_context_refusal(sample_pdf: Path):
    mock_client = MockOllamaClient(expected_response="Unused")
    vector_store = VectorStore()
    # High threshold to simulate query with no semantic overlap
    rag = RAGEngine(vector_store=vector_store, llm_client=mock_client, similarity_threshold=0.85)

    rag.index_pdf(sample_pdf)
    response = rag.ask("How do you bake a strawberry cheesecake?")
    
    assert response.is_grounded is False
    assert response.answer == REFUSAL_MESSAGE
    assert len(response.sources) == 0


def test_rag_engine_unindexed_document_refusal():
    mock_client = MockOllamaClient()
    vector_store = VectorStore()
    rag = RAGEngine(vector_store=vector_store, llm_client=mock_client)

    response = rag.ask("Any question")
    assert "Please upload a PDF document" in response.answer
    assert response.sources == []
