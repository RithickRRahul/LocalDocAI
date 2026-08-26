"""RAG Engine: Retrieval-Augmented Generation with Strict Hallucination Guardrails + Document Summarization."""

from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path

from core.chunker import chunk_pages
from core.llm_client import OllamaClient
from core.pdf_loader import extract_pages_from_pdf
from core.vector_store import SearchResult, VectorStore

REFUSAL_MESSAGE = "I couldn't find enough information in the uploaded document."

SYSTEM_PROMPT = """You are an accurate, strictly grounded document Q&A assistant.
Your task is to answer the user's question ONLY using the factual context provided below.

CRITICAL INSTRUCTIONS:
1. Rely EXCLUSIVELY on the provided context snippets. Do NOT assume, extrapolate, or use outside knowledge.
2. If the context does not contain sufficient facts to answer the question with certainty, you MUST respond EXACTLY with:
"I couldn't find enough information in the uploaded document."
3. Keep the answer clear, professional, and factual. Do not repeat the prompt instructions."""

SUMMARY_SYSTEM_PROMPT = """You are an expert document analyst. Your task is to produce a concise, well-structured summary of the provided document excerpts.

INSTRUCTIONS:
1. Write a clear executive summary (3-5 sentences) of what the document is about.
2. List the KEY TOPICS covered, using bullet points.
3. Highlight any important conclusions, figures, or recommendations.
4. Be objective — do not add information not present in the excerpts.
5. Format your response clearly with headers."""


@dataclass
class SourceCitation:
    """Detailed attribution for a retrieved context passage."""
    page_number: int
    text: str
    score: float
    source_name: str


@dataclass
class RAGResponse:
    """Encapsulates the grounded answer and source citations."""
    answer: str
    sources: list[SourceCitation]
    is_grounded: bool


class RAGEngine:
    """Coordinates Document Ingestion, FAISS Retrieval, Grounded SLM Generation, and Summarization."""

    def __init__(
        self,
        vector_store: VectorStore | None = None,
        llm_client: OllamaClient | None = None,
        top_k: int = 3,
        similarity_threshold: float = 0.25,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
    ):
        """
        Initializes the RAG Engine.

        Args:
            vector_store: VectorStore instance (or creates new default).
            llm_client: OllamaClient instance (or creates new default).
            top_k: Maximum chunks to retrieve per question.
            similarity_threshold: Minimum cosine similarity score required for retrieval.
            chunk_size: Character size of text chunks.
            chunk_overlap: Overlapping characters between adjacent chunks.
        """
        self.vector_store = vector_store or VectorStore()
        self.llm_client = llm_client or OllamaClient()
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.current_doc_name: str | None = None
        self.total_pages_indexed: int = 0
        # Store raw pages for summarization (sampling across pages)
        self._raw_pages: list = []

    def index_pdf(self, pdf_path: str | Path) -> dict:
        """
        Parses a PDF, chunks its text, and stores vectors into FAISS.

        Args:
            pdf_path: Path to the target PDF file.

        Returns:
            Dictionary with indexing summary statistics.
        """
        self.vector_store.clear()

        pages = extract_pages_from_pdf(pdf_path)
        self._raw_pages = pages  # keep for summarization

        chunks = chunk_pages(
            pages,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        indexed_count = self.vector_store.add_chunks(chunks)
        self.current_doc_name = Path(pdf_path).name
        self.total_pages_indexed = len(pages)

        return {
            "document": self.current_doc_name,
            "pages": self.total_pages_indexed,
            "chunks": indexed_count,
        }

    def _sample_pages_for_summary(self, max_chars: int = 6000) -> str:
        """
        Samples text from pages spread evenly across the document (beginning, middle, end)
        to stay within the SLM context window while covering the full document scope.

        Args:
            max_chars: Maximum total characters to include in the summary context.

        Returns:
            A formatted multi-page context string.
        """
        pages = [p for p in self._raw_pages if p.text.strip()]
        if not pages:
            return ""

        total = len(pages)
        # Choose up to 8 representative pages evenly spread across the document
        max_samples = min(8, total)
        if total <= max_samples:
            sampled = pages
        else:
            # Evenly spaced indices: always include first and last page
            step = (total - 1) / (max_samples - 1)
            indices = sorted({round(i * step) for i in range(max_samples)})
            sampled = [pages[i] for i in indices]

        # Truncate each page excerpt so total stays within max_chars budget
        chars_per_page = max_chars // len(sampled)
        parts = []
        for page in sampled:
            excerpt = page.text.strip()[:chars_per_page]
            parts.append(f"--- Page {page.page_number} ---\n{excerpt}")

        return "\n\n".join(parts)

    def summarize(self) -> str:
        """
        Generates a structured summary of the indexed document using the local SLM.

        Samples pages evenly across the document to stay within context window limits.

        Returns:
            A formatted summary string, or an error/instruction message.
        """
        if not self._raw_pages:
            return "Please upload and index a PDF document before requesting a summary."

        context = self._sample_pages_for_summary()
        if not context:
            return "The uploaded document appears to contain no extractable text (it may be a scanned image PDF)."

        prompt = (
            f"Document name: {self.current_doc_name}\n"
            f"Total pages: {self.total_pages_indexed}\n\n"
            f"Document Excerpts:\n\"\"\"\n{context}\n\"\"\"\n\n"
            "Please provide a comprehensive summary of this document."
        )

        return self.llm_client.generate(prompt=prompt, system_prompt=SUMMARY_SYSTEM_PROMPT)

    def summarize_stream(self) -> Generator[str, None, None]:
        """
        Yields summary tokens progressively for real-time display.

        Yields:
            Accumulated summary text so far.
        """
        if not self._raw_pages:
            yield "Please upload and index a PDF document before requesting a summary."
            return

        context = self._sample_pages_for_summary()
        if not context:
            yield "The uploaded document appears to contain no extractable text."
            return

        prompt = (
            f"Document name: {self.current_doc_name}\n"
            f"Total pages: {self.total_pages_indexed}\n\n"
            f"Document Excerpts:\n\"\"\"\n{context}\n\"\"\"\n\n"
            "Please provide a comprehensive summary of this document."
        )

        accumulated = ""
        for token in self.llm_client.generate_stream(prompt=prompt, system_prompt=SUMMARY_SYSTEM_PROMPT):
            accumulated += token
            yield accumulated

    def _build_context_prompt(self, question: str, results: list[SearchResult]) -> str:
        """Builds the grounded prompt containing retrieved passages with page tags."""
        context_parts = []
        for r in results:
            context_parts.append(
                f"[Page {r.chunk.page_number}]:\n{r.chunk.text}"
            )

        context_block = "\n\n".join(context_parts)

        return f"""Document Context:
\"\"\"
{context_block}
\"\"\"

Question: {question.strip()}

Answer:"""

    def _extract_citations(self, results: list[SearchResult]) -> list[SourceCitation]:
        """Converts SearchResults into clean SourceCitation objects."""
        return [
            SourceCitation(
                page_number=r.chunk.page_number,
                text=r.chunk.text,
                score=round(r.score, 4),
                source_name=r.chunk.source_name,
            )
            for r in results
        ]

    def ask(self, question: str) -> RAGResponse:
        """
        Answers a user question with grounded local SLM inference and citations.

        Args:
            question: User's question about the uploaded document.

        Returns:
            RAGResponse with grounded answer and page citations.
        """
        if self.vector_store.total_chunks == 0:
            return RAGResponse(
                answer="Please upload a PDF document before asking questions.",
                sources=[],
                is_grounded=False,
            )

        # Retrieve relevant passages
        results = self.vector_store.search(
            query=question,
            top_k=self.top_k,
            score_threshold=self.similarity_threshold,
        )

        citations = self._extract_citations(results)

        # Guardrail 1: If no chunks meet the minimum similarity threshold
        if not results:
            return RAGResponse(
                answer=REFUSAL_MESSAGE,
                sources=[],
                is_grounded=False,
            )

        # Construct prompt & query local SLM
        prompt = self._build_context_prompt(question, results)
        raw_answer = self.llm_client.generate(prompt=prompt, system_prompt=SYSTEM_PROMPT)

        # Guardrail 2: Normalize refusal check
        is_refusal = REFUSAL_MESSAGE.lower() in raw_answer.lower()

        return RAGResponse(
            answer=raw_answer,
            sources=citations,
            is_grounded=not is_refusal,
        )

    def ask_stream(
        self, question: str
    ) -> Generator[tuple[str, list[SourceCitation]], None, None]:
        """
        Yields answer tokens in real-time along with source citations.

        Args:
            question: User's question.

        Yields:
            Tuples of (accumulated_text_so_far, citations_list).
        """
        if self.vector_store.total_chunks == 0:
            yield "Please upload a PDF document before asking questions.", []
            return

        results = self.vector_store.search(
            query=question,
            top_k=self.top_k,
            score_threshold=self.similarity_threshold,
        )

        citations = self._extract_citations(results)

        if not results:
            yield REFUSAL_MESSAGE, []
            return

        prompt = self._build_context_prompt(question, results)
        accumulated = ""
        for token in self.llm_client.generate_stream(prompt=prompt, system_prompt=SYSTEM_PROMPT):
            accumulated += token
            yield accumulated, citations
