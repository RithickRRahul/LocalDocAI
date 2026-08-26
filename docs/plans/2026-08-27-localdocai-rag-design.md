# LocalDocAI Implementation Plan

> **For Execution:** REQUIRED SUB-SKILL: Use `executing-plans` to implement this plan task-by-task.

**Goal:** Build a 100% local, privacy-preserving document Q&A application using PyMuPDF, Sentence Transformers, FAISS, a local Qwen2.5 SLM, and Gradio with page citations and grounded generation.

**Architecture:** Modular 5-tier architecture separating document parsing, chunking with metadata, FAISS dense vector search, grounded prompt construction with strict refusal guardrails, and Gradio presentation.

**Tech Stack:** Python 3.11, `uv`, PyMuPDF (`fitz`), `sentence-transformers`, `faiss-cpu`, `ollama` / `transformers`, `torch`, `gradio`, `pytest`.

---

## Task 1: Environment and Core Scaffolding
- Create `pyproject.toml` with `uv`.
- Install dependencies: `pymupdf`, `sentence-transformers`, `faiss-cpu`, `gradio`, `ollama`, `pytest`, `rich`.
- Verify local SLM availability (`qwen2.5:3b` or `qwen2.5:1.5b`).

## Task 2: Page-Aware PDF Extraction & Chunking
- Create `core/pdf_loader.py` and `core/chunker.py`.
- Create `tests/test_pdf_loader.py` and `tests/test_chunker.py`.
- Verify tests pass.

## Task 3: Embeddings & FAISS Vector Store
- Create `core/vector_store.py` with `all-MiniLM-L6-v2` and `IndexFlatIP`.
- Create `tests/test_vector_store.py`.
- Verify semantic search precision and score filtering.

## Task 4: Grounded Prompt Engine & Local SLM Client
- Create `core/llm_client.py` and `core/rag_engine.py`.
- Implement strict grounded prompt enforcing citation and refusal on missing context.
- Create `tests/test_rag_engine.py` and verify.

## Task 5: Gradio Web UI & End-to-End Verification
- Build `app.py` with Gradio blocks, PDF dropzone, Q&A input, answer stream, and page citation chips.
- Create a test PDF and verify end-to-end question answering and out-of-context refusal.
