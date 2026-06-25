"""
app.py
------
Task 4: Interactive chat interface for the CrediTrust Complaint Analyst.

Built on top of the Task 3 RAG core (`src.rag_pipeline.RAGPipeline`), so the
UI and the pipeline share a single source of truth. Key UX features required
by Task 4:
  - Text input + Send button + answer display
  - Token-by-token STREAMING of the answer
  - A dedicated SOURCES panel below the answer (for trust / verification)
  - A Clear button to reset the conversation

LLM backend is auto-detected by RAGPipeline:
  - OpenAI    (set OPENAI_API_KEY)   -> real streaming
  - HF API    (set HF_API_TOKEN)     -> simulated streaming
  - mock      (no keys, default)     -> works out-of-the-box for demos

Usage:
    # Optional — copy .env.example to .env and add OPENAI_API_KEY for best answers
    python app.py
"""

import os
import logging

import gradio as gr

from src.rag_pipeline import RAGPipeline, RetrievedChunk

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
VECTOR_STORE_DIR = os.path.join(ROOT_DIR, "vector_store")

from dotenv import load_dotenv
load_dotenv()

PRODUCT_CATEGORIES = ["All", "Credit Card", "Savings Account", "Personal Loan", "Money Transfer"]

EXAMPLE_QUESTIONS = [
    "What billing issues do credit card customers report most?",
    "Why are customers closing their savings accounts?",
    "What problems do money transfer customers face with delays?",
    "Which companies have the most personal loan complaints about fees?",
]


# ─── Source formatting ──────────────────────────────────────────────────────────

def format_sources(chunks: list[RetrievedChunk]) -> str:
    """Render retrieved chunks as a Markdown verification panel."""
    if not chunks:
        return "_No sources retrieved yet. Ask a question to see the complaint excerpts behind each answer._"

    parts = [f"### Retrieved Sources ({len(chunks)})", ""]
    for i, c in enumerate(chunks, 1):
        parts.append(
            f"**[{i}] {c.product_category}**  —  relevance `{c.relevance_score:.0%}`  \n"
            f"Company: *{c.company}*  ·  Issue: *{c.issue}*  ·  State: *{c.state}*\n\n"
            f"> {c.text.strip()[:320]}{'…' if len(c.text) > 320 else ''}\n\n"
            f"---"
        )
    return "\n".join(parts)


# ─── Gradio app ─────────────────────────────────────────────────────────────────

def build_gradio_app(pipeline: RAGPipeline):
    backend = pipeline.generator.backend
    n_chunks = pipeline.retriever.collection.count()

    def respond(message: str, history: list, product_filter: str, k: int):
        """Streaming chat handler. Yields (history, cleared_input, sources_md)."""
        if not message or not message.strip():
            yield history, "", format_sources([])
            return

        history = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": "▌"},
        ]
        sources_md = "_Retrieving relevant complaints…_"
        yield history, "", sources_md

        try:
            pf = product_filter if product_filter != "All" else None
            last_chunks: list[RetrievedChunk] = []
            for partial_answer, chunks in pipeline.stream_query(
                question=message, k=int(k), product_filter=pf
            ):
                last_chunks = chunks
                history[-1]["content"] = partial_answer + " ▌"
                sources_md = format_sources(chunks)
                yield history, "", sources_md

            history[-1]["content"] = history[-1]["content"].rstrip(" ▌")
            yield history, "", format_sources(last_chunks)

        except Exception as e:
            logger.exception("Error during generation")
            history[-1]["content"] = f"Error generating response: {e}"
            yield history, "", sources_md

    def clear_all():
        return [], "", format_sources([])

    with gr.Blocks(title="CrediTrust Complaint Analyst") as demo:
        gr.HTML(f"""
            <div style="padding: 1.5rem 0 0.5rem 0;">
                <div class="header-logo">CrediTrust Complaint Analyst</div>
                <p class="subtitle">AI-powered complaint intelligence for product teams · Powered by RAG ·
                Backend: <b>{backend}</b> · {n_chunks:,} indexed chunks</p>
            </div>
        """)

        with gr.Row():
            # ── Left: chat + answer ─────────────────────────────────────────────
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    label="Complaint Intelligence Chat",
                    height=460,
                )
                with gr.Row():
                    msg_input = gr.Textbox(
                        placeholder="Ask about complaint trends, top issues, patterns…",
                        show_label=False,
                        scale=5,
                        autofocus=True,
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1)
                    clear_btn = gr.Button("Clear", variant="secondary", scale=1)

                gr.Examples(
                    examples=[[q] for q in EXAMPLE_QUESTIONS],
                    inputs=msg_input,
                    label="Try one of these questions",
                )

            # ── Right: settings + sources ───────────────────────────────────────
            with gr.Column(scale=2):
                with gr.Accordion("Settings", open=True):
                    product_filter = gr.Dropdown(
                        choices=PRODUCT_CATEGORIES, value="All", label="Filter by product",
                    )
                    k_slider = gr.Slider(
                        minimum=3, maximum=10, value=5, step=1, label="Retrieved chunks (k)",
                    )

                with gr.Accordion("Sources (verify the answer)", open=True):
                    sources_panel = gr.Markdown(
                        format_sources([]), elem_id="sources-panel",
                    )

        # ── Wiring ──────────────────────────────────────────────────────────────
        stream_inputs = [msg_input, chatbot, product_filter, k_slider]
        stream_outputs = [chatbot, msg_input, sources_panel]

        send_btn.click(respond, stream_inputs, stream_outputs)
        msg_input.submit(respond, stream_inputs, stream_outputs)
        clear_btn.click(clear_all, outputs=stream_outputs)

    return demo


# ─── Main ───────────────────────────────────────────────────────────────────────

def main():
    if not os.path.exists(VECTOR_STORE_DIR) or not os.listdir(VECTOR_STORE_DIR):
        logger.error("Vector store not found. Build it first: python -m src.embed_and_index")
        raise SystemExit(1)

    logger.info("Initializing RAG pipeline…")
    pipeline = RAGPipeline(vector_store_dir=VECTOR_STORE_DIR, k=5)

    theme = gr.themes.Base(
        primary_hue=gr.themes.colors.blue,
        secondary_hue=gr.themes.colors.indigo,
        neutral_hue=gr.themes.colors.slate,
    ).set(
        body_background_fill="#0f172a",
        body_text_color="#e2e8f0",
        block_background_fill="#1e293b",
        block_border_color="#334155",
        input_background_fill="#0f172a",
    )
    css = """
        .header-logo { font-size: 2rem; font-weight: 800; background: linear-gradient(135deg, #3b82f6, #8b5cf6); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
        .subtitle { color: #94a3b8; font-size: 0.95rem; margin-top: -0.5rem; }
        #sources-panel { max-height: 540px; overflow-y: auto; }
    """

    demo = build_gradio_app(pipeline)
    if hasattr(demo, "queue"):
        demo.queue()  # streaming generators
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        theme=theme,
        css=css,
    )


if __name__ == "__main__":
    main()
