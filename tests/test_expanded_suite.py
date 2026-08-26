"""
Expanded test suite applying:
- systematic-debugging: root-cause tests for known failure modes
- test-driven-development: new failing test → fix → pass cycle
- error-handling-patterns: explicit error type / propagation coverage
- e2e-testing-patterns: critical user journey through the full pipeline
"""

from __future__ import annotations

import sys
from pathlib import Path

import pymupdf
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.chunker import Chunk, chunk_pages
from core.llm_client import OllamaClient
from core.pdf_loader import PageData, extract_pages_from_pdf
from core.rag_engine import REFUSAL_MESSAGE, RAGEngine
from core.vector_store import VectorStore

# ─────────────────────────────────────────────────────────────────────────────
# Helpers / Fixtures
# ─────────────────────────────────────────────────────────────────────────────


def _make_pdf(tmp_path: Path, pages: list[str], filename: str = "test.pdf") -> Path:
    """Creates an in-memory PDF with one text block per page."""
    pdf_path = tmp_path / filename
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((50, 50), text)
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


class StubLLM:
    """Deterministic stub for OllamaClient — never calls the network."""

    def __init__(self, response: str = "stub answer") -> None:
        self.response = response
        self.calls: list[dict] = []

    def generate(self, prompt: str, system_prompt: str = "") -> str:
        self.calls.append({"prompt": prompt, "system_prompt": system_prompt})
        return self.response

    def generate_stream(self, prompt: str, system_prompt: str = ""):
        self.calls.append({"prompt": prompt, "system_prompt": system_prompt})
        for word in self.response.split():
            yield word + " "


@pytest.fixture()
def sample_pdf(tmp_path: Path) -> Path:
    return _make_pdf(
        tmp_path,
        pages=[
            "Page one content: Amazon SDE rounds include Online Assessment and Phone Screen.",
            "Page two content: The final loop has a Bar Raiser and System Design rounds.",
            "Page three content: Leadership Principles are evaluated throughout all rounds.",
        ],
    )


@pytest.fixture()
def blank_pdf(tmp_path: Path) -> Path:
    """PDF with an empty page (no extractable text)."""
    return _make_pdf(tmp_path, pages=["   "], filename="blank.pdf")


@pytest.fixture()
def single_page_pdf(tmp_path: Path) -> Path:
    return _make_pdf(
        tmp_path,
        pages=["Only one page exists in this document about Amazon interview preparation."],
        filename="single.pdf",
    )


# ─────────────────────────────────────────────────────────────────────────────
# 1. PDF LOADER — Error-Handling Patterns (systematic-debugging)
# ─────────────────────────────────────────────────────────────────────────────


class TestPDFLoaderErrorHandling:
    """Root-cause tests for every error path in pdf_loader."""

    def test_raises_file_not_found_for_missing_path(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="not found"):
            extract_pages_from_pdf(tmp_path / "missing.pdf")

    def test_raises_value_error_for_wrong_extension(self, tmp_path: Path) -> None:
        f = tmp_path / "doc.txt"
        f.write_text("hello", encoding="utf-8")
        with pytest.raises(ValueError, match="not a PDF"):
            extract_pages_from_pdf(f)

    def test_raises_value_error_for_corrupt_pdf(self, tmp_path: Path) -> None:
        bad = tmp_path / "corrupt.pdf"
        bad.write_bytes(b"This is not a real PDF file")
        with pytest.raises(ValueError):
            extract_pages_from_pdf(bad)

    def test_extracts_correct_page_count(self, sample_pdf: Path) -> None:
        pages = extract_pages_from_pdf(sample_pdf)
        assert len(pages) == 3

    def test_page_numbers_are_one_indexed(self, sample_pdf: Path) -> None:
        pages = extract_pages_from_pdf(sample_pdf)
        numbers = [p.page_number for p in pages]
        assert numbers == [1, 2, 3]

    def test_source_name_matches_filename(self, sample_pdf: Path) -> None:
        pages = extract_pages_from_pdf(sample_pdf)
        assert all(p.source_name == sample_pdf.name for p in pages)

    def test_total_pages_field_is_correct(self, sample_pdf: Path) -> None:
        pages = extract_pages_from_pdf(sample_pdf)
        assert all(p.total_pages == 3 for p in pages)

    def test_accepts_path_object_and_string(self, sample_pdf: Path) -> None:
        from_path = extract_pages_from_pdf(sample_pdf)
        from_str = extract_pages_from_pdf(str(sample_pdf))
        assert len(from_path) == len(from_str)

    def test_blank_page_is_still_included(self, blank_pdf: Path) -> None:
        """Blank pages must be recorded so page indexes remain accurate."""
        pages = extract_pages_from_pdf(blank_pdf)
        assert len(pages) == 1
        # Text may be empty or whitespace-stripped
        assert pages[0].page_number == 1


# ─────────────────────────────────────────────────────────────────────────────
# 2. CHUNKER — TDD edge cases
# ─────────────────────────────────────────────────────────────────────────────


class TestChunkerEdgeCases:
    """TDD: write the failing scenario first, then verify the implementation."""

    def _pages(self, texts: list[str]) -> list[PageData]:
        return [
            PageData(page_number=i + 1, text=t, total_pages=len(texts), source_name="doc.pdf")
            for i, t in enumerate(texts)
        ]

    def test_empty_page_list_returns_empty_chunks(self) -> None:
        assert chunk_pages([]) == []

    def test_all_blank_pages_produce_no_chunks(self) -> None:
        pages = self._pages(["   ", "\n", ""])
        chunks = chunk_pages(pages)
        assert chunks == []

    def test_chunk_overlap_must_be_less_than_chunk_size(self) -> None:
        pages = self._pages(["x" * 1000])
        with pytest.raises(ValueError):
            chunk_pages(pages, chunk_size=100, chunk_overlap=100)

    def test_single_short_page_produces_one_chunk(self) -> None:
        pages = self._pages(["Short text that fits in a single chunk easily."])
        chunks = chunk_pages(pages, chunk_size=200, chunk_overlap=50)
        assert len(chunks) == 1
        assert chunks[0].page_number == 1

    def test_long_page_is_split_into_multiple_chunks(self) -> None:
        pages = self._pages(["Word " * 300])  # ~1500 chars
        chunks = chunk_pages(pages, chunk_size=300, chunk_overlap=50)
        assert len(chunks) > 1

    def test_all_chunks_from_page_carry_correct_page_number(self) -> None:
        pages = self._pages(["Word " * 300])
        chunks = chunk_pages(pages, chunk_size=300, chunk_overlap=50)
        assert all(c.page_number == 1 for c in chunks)

    def test_multi_page_chunks_preserve_separate_page_numbers(self) -> None:
        pages = self._pages(["Page 1 text.", "Page 2 text.", "Page 3 text."])
        chunks = chunk_pages(pages, chunk_size=200, chunk_overlap=50)
        page_numbers = {c.page_number for c in chunks}
        assert page_numbers == {1, 2, 3}

    def test_chunks_have_unique_ids(self) -> None:
        pages = self._pages(["Word " * 300])
        chunks = chunk_pages(pages, chunk_size=200, chunk_overlap=50)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_no_chunk_exceeds_chunk_size(self) -> None:
        long_text = "The " * 500
        pages = self._pages([long_text])
        chunks = chunk_pages(pages, chunk_size=400, chunk_overlap=80)
        for c in chunks:
            assert len(c.text) <= 400, f"Chunk exceeded limit: {len(c.text)} chars"


# ─────────────────────────────────────────────────────────────────────────────
# 3. VECTOR STORE — systematic-debugging + error-handling
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def shared_store() -> VectorStore:
    return VectorStore()


class TestVectorStoreEdgeCases:
    def _chunk(self, text: str, page: int = 1) -> Chunk:
        return Chunk(
            chunk_id="x",
            text=text,
            page_number=page,
            source_name="doc.pdf",
            char_start=0,
            char_end=len(text),
        )

    def test_empty_query_returns_empty_results(self, shared_store: VectorStore) -> None:
        shared_store.clear()
        shared_store.add_chunks([self._chunk("Some indexed text about Python testing.")])
        results = shared_store.search("", top_k=3)
        assert results == []

    def test_whitespace_query_returns_empty_results(self, shared_store: VectorStore) -> None:
        results = shared_store.search("   ", top_k=3)
        assert results == []

    def test_search_on_empty_store_returns_empty(self, shared_store: VectorStore) -> None:
        shared_store.clear()
        assert shared_store.total_chunks == 0
        results = shared_store.search("Anything at all", top_k=3)
        assert results == []

    def test_top_k_limits_results_correctly(self, shared_store: VectorStore) -> None:
        shared_store.clear()
        chunks = [
            self._chunk(f"Document text about topic {i} and related concepts.") for i in range(6)
        ]
        shared_store.add_chunks(chunks)
        results = shared_store.search("Document topic", top_k=2)
        assert len(results) <= 2

    def test_scores_are_in_descending_order(self, shared_store: VectorStore) -> None:
        results = shared_store.search("Document topic", top_k=5)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_add_chunks_returns_count(self, shared_store: VectorStore) -> None:
        shared_store.clear()
        n = shared_store.add_chunks([self._chunk("a"), self._chunk("b"), self._chunk("c")])
        assert n == 3

    def test_add_empty_list_returns_zero(self, shared_store: VectorStore) -> None:
        n = shared_store.add_chunks([])
        assert n == 0

    def test_clear_resets_index(self, shared_store: VectorStore) -> None:
        shared_store.clear()
        shared_store.add_chunks([self._chunk("data")])
        assert shared_store.total_chunks == 1
        shared_store.clear()
        assert shared_store.total_chunks == 0

    def test_threshold_filters_low_relevance_results(self, shared_store: VectorStore) -> None:
        shared_store.clear()
        shared_store.add_chunks([self._chunk("Quantum physics and particle wave duality.")])
        results = shared_store.search("strawberry jam recipe", top_k=1, score_threshold=0.85)
        assert results == []


# ─────────────────────────────────────────────────────────────────────────────
# 4. RAG ENGINE — E2E critical user journeys + error-handling guardrails
# ─────────────────────────────────────────────────────────────────────────────


class TestRAGEngineJourneys:
    """E2E user journey tests: Upload → Index → Ask → Verify."""

    def _rag(self, response: str = "grounded answer", threshold: float = 0.1) -> RAGEngine:
        return RAGEngine(
            vector_store=VectorStore(),
            llm_client=StubLLM(response=response),
            top_k=3,
            similarity_threshold=threshold,
        )

    # Journey 1: Happy path — document uploaded, in-domain question asked
    def test_journey_upload_index_ask_returns_answer(self, sample_pdf: Path) -> None:
        rag = self._rag(response="The Bar Raiser and System Design rounds are part of the loop.")
        summary = rag.index_pdf(sample_pdf)
        assert summary["pages"] == 3
        assert summary["chunks"] >= 3

        response = rag.ask("What is the Bar Raiser round?")
        assert response.is_grounded is True
        assert "Bar Raiser" in response.answer

    # Journey 2: Sources must cite real page numbers
    def test_journey_citations_include_page_numbers(self, sample_pdf: Path) -> None:
        rag = self._rag()
        rag.index_pdf(sample_pdf)
        response = rag.ask("Tell me about Amazon interview rounds.")
        assert len(response.sources) > 0
        for src in response.sources:
            assert 1 <= src.page_number <= 3

    # Journey 3: Out-of-domain question triggers grounded refusal
    def test_journey_ood_question_triggers_refusal(self, sample_pdf: Path) -> None:
        rag = RAGEngine(
            vector_store=VectorStore(),
            llm_client=StubLLM(response="unused"),
            similarity_threshold=0.85,  # Very high → OOD queries will have no matches
        )
        rag.index_pdf(sample_pdf)
        response = rag.ask("How do you make pumpkin soup?")
        assert response.answer == REFUSAL_MESSAGE
        assert response.is_grounded is False
        assert response.sources == []

    # Journey 4: Question before upload gives friendly error
    def test_journey_ask_without_upload_returns_instruction(self) -> None:
        rag = self._rag()
        response = rag.ask("What is the capital of France?")
        assert "Please upload" in response.answer
        assert response.sources == []

    # Journey 5: Empty question string is handled gracefully
    def test_journey_empty_question_handled(self, sample_pdf: Path) -> None:
        rag = self._rag()
        rag.index_pdf(sample_pdf)
        # Empty queries hit the FAISS empty-query guard and return []
        response = rag.ask("")
        # Either refusal or no sources — should not crash
        assert isinstance(response.answer, str)

    # Journey 6: Re-indexing a new doc replaces previous index
    def test_journey_reindex_replaces_previous_document(
        self, sample_pdf: Path, single_page_pdf: Path
    ) -> None:
        rag = self._rag()
        rag.index_pdf(sample_pdf)
        assert rag.total_pages_indexed == 3
        rag.index_pdf(single_page_pdf)
        assert rag.total_pages_indexed == 1

    # Journey 7: LLM response containing REFUSAL_MESSAGE is marked not grounded
    def test_journey_llm_refusal_response_marked_ungrounded(self, sample_pdf: Path) -> None:
        rag = self._rag(response=REFUSAL_MESSAGE, threshold=0.05)
        rag.index_pdf(sample_pdf)
        response = rag.ask("What are the rounds?")
        assert response.is_grounded is False

    # Journey 8: Streaming yields incremental text and same citations
    def test_journey_stream_yields_text_and_citations(self, sample_pdf: Path) -> None:
        rag = self._rag(response="streaming answer token by token")
        rag.index_pdf(sample_pdf)
        chunks = list(rag.ask_stream("Tell me about interview rounds."))
        assert len(chunks) > 0
        final_text, citations = chunks[-1]
        assert "streaming" in final_text
        assert isinstance(citations, list)


# ─────────────────────────────────────────────────────────────────────────────
# 5. LLM CLIENT — error-handling: service unavailable scenarios
# ─────────────────────────────────────────────────────────────────────────────


class TestLLMClientErrorHandling:
    def test_is_available_returns_false_when_service_down(self) -> None:
        """is_available() must catch connectivity errors gracefully, never raise."""
        client = OllamaClient(model_name="qwen2.5:1.5b", host="http://localhost:19999")
        result = client.is_available()
        assert result is False

    def test_is_available_returns_bool(self) -> None:
        client = OllamaClient(model_name="qwen2.5:1.5b")
        result = client.is_available()
        assert isinstance(result, bool)
