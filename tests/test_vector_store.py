"""Unit tests for core/vector_store.py."""

import pytest

from core.chunker import Chunk
from core.vector_store import VectorStore


@pytest.fixture(scope="module")
def vector_store() -> VectorStore:
    """Fixture providing a shared VectorStore instance for tests."""
    store = VectorStore(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return store


def test_vector_store_indexing_and_search(vector_store: VectorStore):
    vector_store.clear()
    
    chunks = [
        Chunk(
            chunk_id="1",
            text="The Amazon interview process includes 4 rounds of coding and 1 round of bar raiser.",
            page_number=4,
            source_name="guide.pdf",
            char_start=0,
            char_end=80,
        ),
        Chunk(
            chunk_id="2",
            text="To make pasta, boil water in a pot and add a pinch of salt with olive oil.",
            page_number=7,
            source_name="recipe.pdf",
            char_start=0,
            char_end=70,
        ),
        Chunk(
            chunk_id="3",
            text="System design interviews evaluate scalability, load balancing, caching, and database sharding.",
            page_number=12,
            source_name="guide.pdf",
            char_start=0,
            char_end=95,
        ),
    ]
    
    added_count = vector_store.add_chunks(chunks)
    assert added_count == 3
    assert vector_store.total_chunks == 3

    # Query matching chunk 1
    results = vector_store.search("What are the interview rounds?", top_k=2)
    assert len(results) > 0
    assert results[0].chunk.page_number == 4
    assert "Amazon interview process" in results[0].chunk.text
    assert results[0].score > 0.4

    # Query matching chunk 2
    recipe_results = vector_store.search("How do I cook pasta?", top_k=1)
    assert len(recipe_results) == 1
    assert recipe_results[0].chunk.page_number == 7
    assert "pasta" in recipe_results[0].chunk.text


def test_vector_store_empty_search(vector_store: VectorStore):
    vector_store.clear()
    results = vector_store.search("Any query", top_k=3)
    assert results == []


def test_vector_store_threshold_filtering(vector_store: VectorStore):
    vector_store.clear()
    chunks = [
        Chunk(
            chunk_id="1",
            text="Deep learning neural networks and gradient descent optimization.",
            page_number=1,
            source_name="ml.pdf",
            char_start=0,
            char_end=50,
        )
    ]
    vector_store.add_chunks(chunks)
    
    # Low similarity query with strict threshold
    results = vector_store.search("Baking apple pie in the oven", top_k=1, score_threshold=0.8)
    assert len(results) == 0
