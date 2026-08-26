"""LocalDocAI: Privacy-Preserving RAG Document Assistant with Local SLM, FAISS, and Summarization."""

import gradio as gr
from rich.console import Console

from core.llm_client import OllamaClient
from core.rag_engine import RAGEngine, SourceCitation
from core.vector_store import VectorStore

console = Console()

# ── Model config ──────────────────────────────────────────────────────────────
MODEL_NAME = "gemma3:4b"          # Switched to Gemma 3 4B (more capable, still local)
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ── Initialize core RAG components ───────────────────────────────────────────
vector_store = VectorStore(model_name=EMBED_MODEL)
llm_client = OllamaClient(model_name=MODEL_NAME, temperature=0.1)
rag_engine = RAGEngine(
    vector_store=vector_store,
    llm_client=llm_client,
    top_k=3,
    similarity_threshold=0.25,
    chunk_size=500,
    chunk_overlap=100,
)


# ── UI helpers ────────────────────────────────────────────────────────────────

# Keywords that indicate the user wants a summary rather than a specific Q&A
_SUMMARIZE_KEYWORDS = {"summarize", "summary", "overview", "tldr", "tl;dr", "brief", "outline"}


def _is_summarize_intent(text: str) -> bool:
    """Returns True when the user's input looks like a summarization request."""
    words = set(text.lower().split())
    return bool(words & _SUMMARIZE_KEYWORDS)


def format_citations_html(citations: list[SourceCitation]) -> str:
    """Renders clean visual badges and quote cards for retrieved citations."""
    if not citations:
        return "<p style='color: #888; font-style: italic;'>No source pages retrieved for this query — the answer may be outside the document scope.</p>"

    html = "<div style='display: flex; flex-direction: column; gap: 10px; margin-top: 8px;'>"
    for c in citations:
        pct = int(c.score * 100)
        html += f"""
        <div style="border-left: 4px solid #6366f1; background: rgba(99, 102, 241, 0.05); padding: 10px 14px; border-radius: 4px;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                <span style="font-weight: 700; color: #4f46e5; font-size: 0.9em;">Page {c.page_number} ({c.source_name})</span>
                <span style="background: #e0e7ff; color: #3730a3; padding: 2px 8px; border-radius: 12px; font-size: 0.75em; font-weight: 600;">Relevance: {pct}%</span>
            </div>
            <div style="color: #334155; font-size: 0.85em; line-height: 1.4; white-space: pre-wrap;">"{c.text}"</div>
        </div>
        """
    html += "</div>"
    return html


# ── Event handlers ────────────────────────────────────────────────────────────

def process_pdf(file_obj) -> str:
    """Processes and indexes the uploaded PDF."""
    if file_obj is None:
        return "[Error] Please upload a valid PDF file."

    pdf_path = file_obj.name if hasattr(file_obj, "name") else str(file_obj)
    try:
        summary = rag_engine.index_pdf(pdf_path)
        return (
            f"**Document Indexed Successfully!**\n\n"
            f"- **File:** `{summary['document']}`\n"
            f"- **Pages Extracted:** `{summary['pages']}`\n"
            f"- **Semantic Chunks:** `{summary['chunks']}`\n"
            f"- **Embedding Model:** `all-MiniLM-L6-v2` (384-dim)\n"
            f"- **Vector Index:** In-Memory FAISS (Normalized Inner Product)\n"
            f"- **Local SLM:** `{MODEL_NAME}` (Gemma 3 4B)"
        )
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        return f"[Error] Error indexing PDF: {e!s}"


def answer_question(question: str) -> tuple[str, str]:
    """Generates a grounded response and formats source citations."""
    if not question.strip():
        return "Please type a question.", ""

    # Detect summarization intent and redirect gracefully
    if _is_summarize_intent(question):
        redirect_msg = (
            "**Notice: Summarization Request Detected**\n\n"
            "Use the **Summarize Document** tab to generate "
            "a full structured summary of the indexed PDF with one click.\n\n"
            "If you meant to ask a specific question, try rephrasing it — "
            "for example: *\"What are the main topics covered?\"*"
        )
        return redirect_msg, ""

    response = rag_engine.ask(question)
    citations_html = format_citations_html(response.sources)
    return response.answer, citations_html


def summarize_document() -> str:
    """Generates a structured summary of the entire indexed document."""
    if not rag_engine._raw_pages:
        return "[Warning] No document indexed. Please upload a PDF using the **Upload & Index PDF** panel on the left, then try again."
    return rag_engine.summarize()


# ── Styling ───────────────────────────────────────────────────────────────────

CUSTOM_CSS = """
.gradio-container {
    max-width: 1150px !important;
    margin: 0 auto !important;
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
}
.header-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 9999px;
    font-size: 0.75rem;
    font-weight: 600;
    margin-right: 6px;
    background-color: #ede9fe;
    color: #5b21b6;
}
.summary-box {
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 16px;
    background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
}
"""

# ── Gradio UI ─────────────────────────────────────────────────────────────────

with gr.Blocks(title="LocalDocAI - Local SLM RAG Assistant") as demo:

    gr.Markdown(
        f"""
        # LocalDocAI — Local-First Document Intelligence System
        <div style="margin-bottom: 15px;">
            <span class="header-badge">100% Local Inference</span>
            <span class="header-badge">{MODEL_NAME}</span>
            <span class="header-badge">FAISS Vector Search</span>
            <span class="header-badge">Grounded Citations</span>
            <span class="header-badge">PDF Summarization</span>
        </div>
        Upload a PDF to ask questions **or** generate a full document summary. All inference runs locally on your hardware — zero data leaves your machine.
        """
    )

    with gr.Row():
        # ── Left column: upload ──────────────────────────────────────────────
        with gr.Column(scale=1):
            gr.Markdown("### 1. Upload & Index PDF")
            pdf_input = gr.File(label="Upload PDF Document", file_types=[".pdf"], type="filepath")
            index_btn = gr.Button("Index Document", variant="primary", size="lg")
            index_status = gr.Markdown("*No document indexed yet. Please upload a PDF.*")

        # ── Right column: Q&A + summary ──────────────────────────────────────
        with gr.Column(scale=2):  # noqa: SIM117
            with gr.Tabs():

                # Tab 1 — Grounded Q&A
                with gr.Tab("Ask Questions"):
                    gr.Markdown("### Ask Grounded Questions")
                    question_input = gr.Textbox(
                        label="Your Question",
                        placeholder="e.g., What are the interview rounds? / What are the key findings?",
                        lines=2,
                    )
                    with gr.Row():
                        ask_btn = gr.Button("Ask Local SLM", variant="primary")
                        clear_btn = gr.Button("Clear")

                    gr.Markdown("#### Answer")
                    answer_output = gr.Markdown(
                        label="Grounded Answer",
                        value="*Your answer will appear here.*"
                    )

                    with gr.Accordion("Source Citations & Page Provenance", open=True):
                        citations_output = gr.HTML(
                            value="<p style='color: #888; font-style: italic;'>Source citations will appear here after asking a question.</p>"
                        )

                # Tab 2 — Document Summary
                with gr.Tab("Summarize Document"):
                    gr.Markdown(
                        """
                        ### AI-Generated Document Summary
                        Click **Generate Summary** to get a structured overview of the entire indexed PDF.
                        The model samples content evenly across all pages to cover the full document scope.
                        """
                    )
                    summarize_btn = gr.Button("Generate Summary", variant="primary", size="lg")
                    summary_status = gr.Markdown(
                        value="*Index a PDF document first, then click Generate Summary.*"
                    )
                    summary_output = gr.Markdown(
                        label="Document Summary",
                        value="",
                    )

    # ── Event wiring ──────────────────────────────────────────────────────────

    index_btn.click(
        fn=process_pdf,
        inputs=[pdf_input],
        outputs=[index_status],
    )

    ask_btn.click(
        fn=answer_question,
        inputs=[question_input],
        outputs=[answer_output, citations_output],
    )

    question_input.submit(
        fn=answer_question,
        inputs=[question_input],
        outputs=[answer_output, citations_output],
    )

    clear_btn.click(
        fn=lambda: ("", "*Your answer will appear here.*", "<p style='color: #888; font-style: italic;'>Cleared.</p>"),
        inputs=[],
        outputs=[question_input, answer_output, citations_output],
    )

    def _do_summarize():
        status = "*Generating summary with Gemma 3 (4B)… this may take 20–40 seconds.*"
        summary = summarize_document()
        return status, summary

    summarize_btn.click(
        fn=_do_summarize,
        inputs=[],
        outputs=[summary_status, summary_output],
    )


if __name__ == "__main__":
    console.print(f"[bold green]Starting LocalDocAI with {MODEL_NAME}...[/bold green]")
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        show_error=True,
        ssr_mode=False,
        css=CUSTOM_CSS,
        theme=gr.themes.Soft(),
    )
