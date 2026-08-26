# 📄 LocalDocAI — Privacy-Preserving Document Assistant

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Gemma 3 4B](https://img.shields.io/badge/Local%20SLM-Gemma%203%204B-purple.svg)](https://ollama.com/library/gemma3)
[![FAISS](https://img.shields.io/badge/Vector%20Store-FAISS-green.svg)](https://github.com/facebookresearch/faiss)
[![Gradio](https://img.shields.io/badge/UI-Gradio%206-red.svg)](https://gradio.app/)
[![Tests](https://img.shields.io/badge/tests-49%20passed-brightgreen.svg)](#testing)
[![Lint](https://img.shields.io/badge/lint-ruff%20clean-blue.svg)](#testing)

Upload any PDF and instantly **ask questions** or **generate a structured summary** — all powered by a local SLM running on your own hardware. No API keys, no cloud, no data leaving your machine.

---

## ✨ What It Does

| Feature | Description |
| :--- | :--- |
| **🔍 Grounded Q&A** | Ask specific questions about the PDF — answers come strictly from the document with page citations |
| **📋 Document Summary** | One-click AI summary covering the entire PDF — executive overview, key topics, and conclusions |
| **🛡️ Anti-Hallucination** | Two-tier guardrail: cosine similarity threshold + strict prompt constraint — refuses to answer if context is missing |
| **📑 Page Citations** | Every answer shows exact source pages with relevance percentage scores |
| **🔒 100% Local** | Gemma 3 (4B) runs via Ollama — inference never leaves your machine |
| **⚡ Fast Retrieval** | Sub-millisecond FAISS vector search across all indexed chunks |

---

## 🏗️ Architecture

```
  [ PDF Upload ]
       │
       ▼
  [ PyMuPDF ]──────────── Extract text per page, preserve page numbers
       │
       ▼
  [ Chunker ]─────────── Sliding-window: 500-char chunks, 100-char overlap
       │
       ▼
  [ Sentence-Transformers ]── Embed each chunk → 384-dim normalized vector
       │
       ▼
  [ FAISS IndexFlatIP ]───── In-memory cosine similarity index
       │
       ├── Q&A Path ─────────────────────────────────────────────────┐
       │   User question → embed → FAISS top-K → grounding prompt    │
       │   → Gemma 3 (4B) → grounded answer + page citations         │
       │                                                              │
       └── Summary Path ──────────────────────────────────────────────┘
           Sample ≤8 pages evenly (first / middle / last)
           → structured prompt → Gemma 3 (4B)
           → executive summary + key topics + conclusions
```

---

## 🧰 Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Language** | Python 3.11+ |
| **Package Manager** | [uv](https://docs.astral.sh/uv/) |
| **Local SLM** | Gemma 3 4B via [Ollama](https://ollama.ai/) |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` (384-dim) |
| **Vector Store** | FAISS `IndexFlatIP` (exact cosine similarity) |
| **PDF Parsing** | PyMuPDF |
| **Web UI** | Gradio 6 |
| **Linting** | Ruff |
| **Testing** | pytest |

---

## 📂 Project Structure

```
Local_ai_project/
├── app.py                      # Gradio web app — Q&A tab + Summary tab
├── core/
│   ├── pdf_loader.py           # Page-aware PDF extraction (PyMuPDF)
│   ├── chunker.py              # Sliding-window chunker with page metadata
│   ├── vector_store.py         # FAISS index + Sentence-Transformers encoder
│   ├── rag_engine.py           # RAG pipeline, summarizer, grounding guardrails
│   └── llm_client.py           # Ollama client (generate + stream + health check)
├── tests/
│   ├── test_pdf_loader.py
│   ├── test_chunker.py
│   ├── test_vector_store.py
│   ├── test_rag_engine.py
│   ├── test_expanded_suite.py  # 37 TDD + E2E + error-handling tests
│   └── verify_live_rag.py      # Live smoke test (requires Ollama running)
├── pyproject.toml              # Dependencies + pytest config
└── README.md
```

---

## 🚀 Setup

### Requirements
- Python 3.11+
- [uv](https://docs.astral.sh/uv/) — `pip install uv`
- [Ollama](https://ollama.ai/) installed and running

### 1. Pull the model
```bash
ollama pull gemma3:4b
```

### 2. Install dependencies
```bash
uv sync
```

### 3. Launch the app
```bash
uv run python app.py
```

Open **http://127.0.0.1:7860** in your browser.

> The FAISS index lives in memory — re-upload and re-index the PDF each session.

---

## 🖥️ Using the App

### Grounded Q&A
1. Upload a PDF → click **⚡ Index Document**
2. Go to the **🔍 Ask Questions** tab
3. Type a question (e.g. *"What are the main findings?"*) → press Enter or click **Ask**
4. Read the grounded answer and source citations below

If the answer isn't in the document, the model responds:
> *"I couldn't find enough information in the uploaded document."*

### Document Summary
1. Upload and index a PDF (same step as above)
2. Switch to the **📋 Summarize Document** tab
3. Click **📋 Generate Summary**
4. Receive a structured output:
   - Executive overview of the document
   - Bullet-point list of key topics
   - Important conclusions or figures highlighted

The summarizer samples up to 8 pages spread evenly across the document (beginning, middle, end) to achieve full coverage while staying within the SLM context window.

---

## ⚙️ Configuration

All defaults are set in `app.py` and can be adjusted:

| Parameter | Default | Effect |
| :--- | :--- | :--- |
| `MODEL_NAME` | `gemma3:4b` | Ollama model used for generation |
| `chunk_size` | `500` | Characters per chunk |
| `chunk_overlap` | `100` | Overlap between adjacent chunks |
| `top_k` | `3` | Chunks retrieved per Q&A query |
| `similarity_threshold` | `0.25` | Minimum cosine score to retrieve a chunk |
| `temperature` | `0.1` | Low = more deterministic answers |

---

## 🧪 Testing

```bash
# Run all unit, integration, and E2E tests
uv run pytest tests/ --ignore=tests/verify_live_rag.py -v
```

```
tests/test_chunker.py                    3 passed
tests/test_expanded_suite.py
  └─ TestPDFLoaderErrorHandling          9 passed
  └─ TestChunkerEdgeCases                9 passed
  └─ TestVectorStoreEdgeCases            9 passed
  └─ TestRAGEngineJourneys               8 passed
  └─ TestLLMClientErrorHandling          2 passed
tests/test_pdf_loader.py                 3 passed
tests/test_rag_engine.py                 3 passed
tests/test_vector_store.py              3 passed

49 passed in ~85s
```

```bash
# Static analysis
uv run ruff check core/ tests/ app.py
# → All checks passed!
```

```bash
# Live end-to-end smoke test (Ollama must be running)
uv run python tests/verify_live_rag.py
```

---

## 💼 Resume / Interview

### Resume Bullet
> **LocalDocAI — Local SLM RAG Document Assistant** | *Python · FAISS · Sentence Transformers · Ollama · Gradio*
>
> Built a fully local, privacy-preserving document assistant powered by **Gemma 3 (4B)**. Implemented page-aware PDF parsing, sliding-window semantic chunking, and FAISS cosine similarity search for grounded Q&A with page-level citations. Added full-document summarization using an even-page-sampling strategy to stay within SLM context limits. Engineered two-tier anti-hallucination guardrails (similarity threshold + constrained prompting). Achieved 49/49 tests passing with zero lint violations across unit, integration, E2E, and error-handling test classes.

### Interview Talking Points

1. **Why chunk with overlap?** Avoids cutting a sentence mid-meaning — the 100-char overlap ensures semantic context isn't lost at boundaries.
2. **Why `IndexFlatIP` over `IndexIVFFlat`?** Exact cosine similarity (after L2 normalization) with no quantization error — correct for small-to-medium document sets where recall accuracy matters more than ANN speed.
3. **Two-tier hallucination guard** — Layer 1: similarity threshold at retrieval (no match → refuse before LLM is called). Layer 2: system prompt hard constraint (LLM instructed to refuse if context is insufficient). Defence in depth.
4. **Summary sampling strategy** — Even-spaced page sampling (indices spread from 0 to N-1) ensures first/middle/last coverage of any length document while respecting the 6000-char context budget.
5. **Gemma 3 4B vs smaller models** — Better instruction following and structured output at 3.3 GB Q4. Trade-off: slower (~30s/summary) vs a 1.5B model (~8s) but much higher answer quality and coherence.
