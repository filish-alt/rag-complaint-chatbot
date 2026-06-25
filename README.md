# RAG Complaint Chatbot

An intelligent complaint-answering chatbot for **CrediTrust Financial**, built on top of real CFPB consumer complaint data using Retrieval-Augmented Generation (RAG).

## Business Context

CrediTrust Financial receives thousands of customer complaints per month across four product lines:
- 💳 **Credit Cards**
- 🏦 **Personal Loans**
- 💰 **Savings Accounts**
- 💸 **Money Transfers**

This RAG pipeline enables internal teams to ask plain-English questions and receive synthesized, evidence-backed answers sourced directly from real complaint narratives.

## Project Structure

```
rag-complaint-chatbot/
├── data/
│   ├── raw/                         # Raw CFPB complaints CSV
│   └── processed/
│       └── filtered_complaints.csv  # Cleaned & filtered dataset
├── vector_store/                    # Persisted ChromaDB index
├── notebooks/
│   └── eda_preprocessing.ipynb      # EDA & preprocessing (Task 1)
├── src/
│   ├── __init__.py
│   ├── preprocessing.py             # Load / filter / clean (Task 1)
│   ├── embed_and_index.py           # Chunking, embedding & indexing (Task 2)
│   ├── rag_pipeline.py              # Retriever + Prompt + Generator (Task 3)
│   └── evaluate_rag.py              # Qualitative evaluation harness (Task 3)
├── reports/
│   ├── rag_evaluation.md            # Evaluation table & analysis (Task 3)
│   └── rag_evaluation_raw.json
├── tests/
│   └── test_preprocessing.py
├── app.py                           # Gradio chatbot UI w/ streaming (Task 4)
├── requirements.txt
└── README.md
```

## Setup

```bash
# Clone the repo
git clone https://github.com/filish-alt/rag-complaint-chatbot.git
cd rag-complaint-chatbot

# Install dependencies
pip install -r requirements.txt

# Download the CFPB dataset
python src/download_data.py

# Run EDA & preprocessing
jupyter notebook notebooks/eda_preprocessing.ipynb

# Build the vector store (chunking + embedding + indexing)
python src/embed_and_index.py

# Run the RAG evaluation (Task 3) → writes reports/rag_evaluation.md
python src/evaluate_rag.py

# Launch the chatbot UI (Task 4)
python app.py        # opens http://localhost:7860
```

## RAG Pipeline (Task 3)

The core retrieval + generation logic lives in `src/rag_pipeline.py`:

- **`VectorStoreRetriever`** — embeds the question with `all-MiniLM-L6-v2` and runs a
  cosine similarity search over ChromaDB (default `k=5`, optional product filter).
- **`PromptBuilder`** — wraps the retrieved excerpts in a grounded analyst prompt that
  instructs the LLM to answer *only* from context and to admit when context is insufficient.
- **`LLMGenerator`** — auto-detects a backend: **OpenAI** (`OPENAI_API_KEY`), **HF Inference
  API** (`HF_API_TOKEN`), local HF, or a **mock** backend that works with no keys so the
  pipeline is runnable out-of-the-box. Supports token-by-token streaming.
- **`RAGPipeline`** — orchestrates `retrieve → prompt → generate`, with both `query()` and
  streaming `stream_query()` entry points.

```python
from src.rag_pipeline import RAGPipeline
pipeline = RAGPipeline(k=5)
result = pipeline.query("What are the most common credit card billing issues?")
print(result.answer)
for c in result.retrieved_chunks:
    print(c.product_category, c.relevance_score, c.text[:100])
```

## Chat Interface (Task 4)

`app.py` is a Gradio web app built on the same `RAGPipeline`. Features:

- Question input box, **Send** button, and a chat-style answer display.
- **Streaming**: the answer renders token-by-token.
- **Sources panel**: every answer is accompanied by the retrieved complaint excerpts
  (product, company, issue, relevance score) so users can verify the response.
- **Clear** button to reset the conversation.
- **Settings**: filter by product category and tune the number of retrieved chunks (`k`).
- Runs with **no API key** thanks to the mock backend; set `OPENAI_API_KEY` for the best answers.

> Screenshots / GIF of the running app belong in `reports/screenshots/` and are embedded in
> `reports/rag_evaluation.md`.

## Data Source

Dataset: [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/)

The full dataset (~464K complaints) is downloaded from the official CFPB bulk download endpoint.

## Pipeline Overview

```
CFPB Raw Data
    ↓
EDA & Filtering (4 product categories)
    ↓
Text Cleaning & Normalization
    ↓
Stratified Sampling (10K–15K complaints)
    ↓
Text Chunking (chunk_size=500, overlap=50)
    ↓
Embedding (all-MiniLM-L6-v2)
    ↓
ChromaDB Vector Store
    ↓
RAG Chatbot (LLM + Retrieval)
```

## KPIs

1. Reduce complaint trend identification from days → minutes
2. Enable non-technical teams to query complaints without data analysts
3. Shift from reactive to proactive issue identification

## License

For internal use at CrediTrust Financial.