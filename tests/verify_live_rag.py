import sys
from pathlib import Path

# Ensure workspace root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.llm_client import OllamaClient
from core.rag_engine import RAGEngine
from core.vector_store import VectorStore


def main():
    print("1. Initializing RAG components...")
    vs = VectorStore()
    client = OllamaClient(model_name="qwen2.5:1.5b")
    rag = RAGEngine(vector_store=vs, llm_client=client)

    print("2. Indexing Amazon_Interview_Guide.pdf...")
    summary = rag.index_pdf("Amazon_Interview_Guide.pdf")
    print("Index summary:", summary)

    print("\n3. Asking in-domain question: 'What are the interview rounds?'")
    res1 = rag.ask("What are the interview rounds?")
    print("Answer:\n", res1.answer)
    print("\nSources:")
    for s in res1.sources:
        print(f"  - Page {s.page_number} (Score: {s.score}): {s.text[:80]}...")

    print("\n4. Asking out-of-domain question: 'What is the recipe for chocolate cake?'")
    res2 = rag.ask("What is the recipe for chocolate cake?")
    print("Answer:\n", res2.answer)
    print("Is Grounded:", res2.is_grounded)

if __name__ == "__main__":
    main()
