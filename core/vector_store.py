"""FAISS Vector Store with Normalized Cosine Similarity Search."""

from dataclasses import dataclass

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from core.chunker import Chunk


@dataclass
class SearchResult:
    """SearchResult containing the matched Chunk and its Cosine Similarity score."""
    chunk: Chunk
    score: float  # Cosine similarity in range [-1.0, 1.0], typically [0.0, 1.0] for MiniLM


class VectorStore:
    """In-memory FAISS Vector Store using dense sentence embeddings."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initializes the embedding model and empty FAISS index.

        Args:
            model_name: HuggingFace model identifier for sentence embeddings.
        """
        self.model_name = model_name
        self.encoder = SentenceTransformer(model_name)
        if hasattr(self.encoder, "get_embedding_dimension"):
            self.dimension = self.encoder.get_embedding_dimension()
        else:
            self.dimension = self.encoder.get_sentence_embedding_dimension()
        
        # IndexFlatIP computes inner products. When vectors are L2-normalized, Inner Product == Cosine Similarity.
        self.index = faiss.IndexFlatIP(self.dimension)
        self.chunks: list[Chunk] = []

    def clear(self) -> None:
        """Clears all stored embeddings and chunks."""
        self.index.reset()
        self.chunks = []

    @property
    def total_chunks(self) -> int:
        """Returns the total number of chunks currently indexed."""
        return len(self.chunks)

    def add_chunks(self, chunks: list[Chunk]) -> int:
        """
        Generates embeddings for the provided chunks and adds them to the FAISS index.

        Args:
            chunks: List of Chunk objects to index.

        Returns:
            Number of newly indexed chunks.
        """
        if not chunks:
            return 0

        texts = [c.text for c in chunks]
        embeddings = self.encoder.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,  # Crucial for Cosine Similarity with IndexFlatIP
        ).astype(np.float32)

        self.index.add(embeddings)
        self.chunks.extend(chunks)
        return len(chunks)

    def search(
        self,
        query: str,
        top_k: int = 3,
        score_threshold: float = 0.0,
    ) -> list[SearchResult]:
        """
        Performs semantic similarity search for a query string against indexed chunks.

        Args:
            query: The user question or search phrase.
            top_k: Maximum number of relevant chunks to retrieve.
            score_threshold: Minimum similarity score required for inclusion.

        Returns:
            List of SearchResult objects ordered by relevance descending.
        """
        query_text = query.strip()
        if not query_text or self.total_chunks == 0:
            return []

        # Encode & normalize query vector
        query_vector = self.encoder.encode(
            [query_text],
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,
        ).astype(np.float32)

        actual_k = min(top_k, self.total_chunks)
        scores, indices = self.index.search(query_vector, actual_k)

        results: list[SearchResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            sim_score = float(score)
            if sim_score >= score_threshold:
                results.append(SearchResult(chunk=self.chunks[idx], score=sim_score))

        return results
