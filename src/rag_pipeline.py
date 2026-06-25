"""
rag_pipeline.py
---------------
Task 3: Core RAG logic for CrediTrust Complaint Analyst.

Components:
  1. VectorStoreRetriever  - loads ChromaDB and retrieves top-k chunks
  2. PromptBuilder         - constructs structured LLM prompts
  3. LLMGenerator          - calls HuggingFace or OpenAI LLM
  4. RAGPipeline           - orchestrates the full retrieve → prompt → generate flow

Supports two LLM backends (auto-detected):
  - HuggingFace (free, local): google/flan-t5-base or any causal LM
  - OpenAI (API key required): gpt-4o-mini, gpt-3.5-turbo

Usage:
    from src.rag_pipeline import RAGPipeline
    pipeline = RAGPipeline()
    result = pipeline.query("What are the most common credit card billing issues?")
    print(result["answer"])
"""

import os
import logging
from dataclasses import dataclass, field
from typing import Optional, Iterator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VECTOR_STORE_DIR = os.path.join(ROOT_DIR, "vector_store")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
COLLECTION_NAME = "cfpb_complaints"


# ─── Data Classes ──────────────────────────────────────────────────────────────

@dataclass
class RetrievedChunk:
    text: str
    complaint_id: str
    product_category: str
    company: str
    issue: str
    state: str
    date_received: str
    relevance_score: float  # 1 - cosine_distance


@dataclass
class RAGResult:
    question: str
    answer: str
    retrieved_chunks: list[RetrievedChunk]
    prompt_used: str
    llm_backend: str


# ─── 1. Retriever ──────────────────────────────────────────────────────────────

class VectorStoreRetriever:
    """
    Loads the ChromaDB vector store and performs semantic similarity search.

    Design: The retriever is stateful — it loads the model and DB once at
    construction time and reuses them for all queries. This avoids the
    ~2s model load overhead per query.
    """

    def __init__(
        self,
        persist_dir: str = VECTOR_STORE_DIR,
        collection_name: str = COLLECTION_NAME,
        embedding_model: str = EMBEDDING_MODEL,
    ):
        logger.info(f"Loading embedding model: {embedding_model}")
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(embedding_model)

        logger.info(f"Connecting to ChromaDB at: {persist_dir}")
        import chromadb
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_collection(collection_name)
        logger.info(f"Vector store loaded: {self.collection.count():,} chunks indexed.")

    def retrieve(
        self,
        query: str,
        k: int = 5,
        product_filter: Optional[str] = None,
    ) -> list[RetrievedChunk]:
        """
        Embed the query and return the top-k most semantically similar chunks.

        Parameters
        ----------
        query : str
            The user's natural-language question.
        k : int
            Number of chunks to retrieve (default 5).
        product_filter : str, optional
            If given (e.g. "Credit Card"), filter to that product category only.

        Returns
        -------
        list[RetrievedChunk]
            Ranked by relevance score (highest first).
        """
        # Embed the query
        q_vec = self.model.encode([query]).tolist()

        # Build optional where-clause for ChromaDB
        where = None
        if product_filter and product_filter.lower() != "all":
            where = {"product_category": {"$eq": product_filter}}

        results = self.collection.query(
            query_embeddings=q_vec,
            n_results=k,
            include=["documents", "metadatas", "distances"],
            where=where,
        )

        chunks = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            chunks.append(
                RetrievedChunk(
                    text=doc,
                    complaint_id=meta.get("complaint_id", ""),
                    product_category=meta.get("product_category", ""),
                    company=meta.get("company", "N/A"),
                    issue=meta.get("issue", "N/A"),
                    state=meta.get("state", "N/A"),
                    date_received=meta.get("date_received", "N/A"),
                    relevance_score=round(1 - dist, 4),
                )
            )

        logger.info(f"Retrieved {len(chunks)} chunks for query: '{query[:60]}...'")
        return chunks


# ─── 2. Prompt Builder ─────────────────────────────────────────────────────────

class PromptBuilder:
    """
    Constructs the RAG prompt that is sent to the LLM.

    Prompt Design Rationale:
    - Role assignment: "financial analyst" focuses the LLM on business context
    - Context-first layout: retrieved excerpts precede the question so the LLM
      reads evidence before formulating an answer (empirically shown to improve
      grounding vs. question-first layouts)
    - Numbered citations: allow the LLM to reference specific complaints clearly
    - Explicit fallback instruction: "state you don't have enough information"
      prevents hallucination when context is insufficient
    - Structured output guidance: encourages actionable, business-focused answers
    """

    TEMPLATE = """You are a financial analyst assistant for CrediTrust Financial, \
a digital finance company serving East African markets. Your task is to answer \
questions about customer complaints.

Use the following retrieved complaint excerpts to formulate your answer. \
If the context doesn't contain the answer, state that you don't have enough information \
rather than making up an answer.

Context:
{context}

Question: {question}

Answer:"""

    @staticmethod
    def format_context(chunks: list[RetrievedChunk]) -> str:
        """Format retrieved chunks into a numbered context block."""
        parts = []
        for i, chunk in enumerate(chunks, 1):
            parts.append(
                f"[{i}] Product: {chunk.product_category} | "
                f"Company: {chunk.company} | "
                f"Issue: {chunk.issue}\n"
                f"{chunk.text}"
            )
        return "\n\n---\n\n".join(parts)

    def build(self, question: str, chunks: list[RetrievedChunk]) -> str:
        """Build the full prompt string."""
        context = self.format_context(chunks)
        return self.TEMPLATE.format(context=context, question=question)


# ─── 3. LLM Generator ──────────────────────────────────────────────────────────

class LLMGenerator:
    """
    Generates answers using either:
      a) OpenAI API (gpt-4o-mini / gpt-3.5-turbo) — requires OPENAI_API_KEY
      b) HuggingFace Inference API  — requires HF_API_TOKEN
      c) Local HuggingFace model    — no API key needed, uses transformers

    Auto-detection order: OpenAI → HF Inference API → Local HF model
    """

    def __init__(
        self,
        backend: str = "auto",
        model_name: Optional[str] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.3,
    ):
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.backend, self.model_name = self._resolve_backend(backend, model_name)
        self._client = None
        self._pipeline = None
        logger.info(f"LLM backend: {self.backend} | model: {self.model_name}")

    def _resolve_backend(self, backend: str, model_name: Optional[str]):
        """Auto-detect which backend to use based on available API keys."""
        if backend == "openai" or (backend == "auto" and os.getenv("OPENAI_API_KEY")):
            return "openai", model_name or "gpt-4o-mini"

        if backend == "hf_api" or (backend == "auto" and os.getenv("HF_API_TOKEN")):
            return "hf_api", model_name or "mistralai/Mistral-7B-Instruct-v0.3"

        if backend == "mock" or (backend == "auto" and not os.getenv("OPENAI_API_KEY") and not os.getenv("HF_API_TOKEN")):
            return "mock", "mock-model"

        # Fallback: local HuggingFace model (no API key needed)
        return "local_hf", model_name or "google/flan-t5-base"

    def _get_openai_client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        return self._client

    def _get_hf_pipeline(self):
        """Load HuggingFace pipeline once and cache it."""
        if self._pipeline is None:
            from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

            logger.info(f"Loading local HF model: {self.model_name} ...")
            # flan-t5 is seq2seq; for causal models use text-generation
            if "flan-t5" in self.model_name or "t5" in self.model_name.lower():
                self._pipeline = pipeline(
                    "text2text-generation",
                    model=self.model_name,
                    max_new_tokens=self.max_new_tokens,
                )
            else:
                self._pipeline = pipeline(
                    "text-generation",
                    model=self.model_name,
                    max_new_tokens=self.max_new_tokens,
                    temperature=self.temperature,
                    do_sample=True,
                    pad_token_id=50256,
                )
            logger.info("Local model loaded.")
        return self._pipeline

    def generate(self, prompt: str) -> str:
        """Send the prompt to the configured LLM and return the answer text."""
        if self.backend == "openai":
            return self._generate_openai(prompt)
        elif self.backend == "hf_api":
            return self._generate_hf_api(prompt)
        elif self.backend == "mock":
            return self._generate_mock(prompt)
        else:
            return self._generate_local(prompt)

    def generate_stream(self, prompt: str) -> Iterator[str]:
        """
        Stream the answer token-by-token (or word-by-word for non-streaming
        backends). Yields incremental text deltas, NOT the cumulative answer.

        Backends that natively support streaming (OpenAI) yield real token
        deltas. Backends that don't (HF API, local HF) generate the full
        answer first and then replay it word-by-word so the UI behaviour is
        consistent across all backends.
        """
        if self.backend == "openai":
            yield from self._stream_openai(prompt)
        elif self.backend == "mock":
            yield from self._replay_words(self._generate_mock(prompt))
        elif self.backend == "hf_api":
            yield from self._replay_words(self._generate_hf_api(prompt))
        else:
            yield from self._replay_words(self._generate_local(prompt))

    def _stream_openai(self, prompt: str) -> Iterator[str]:
        """Native OpenAI streaming — yields token deltas as they arrive."""
        client = self._get_openai_client()
        stream = client.chat.completions.create(
            model=self.model_name,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a precise financial analyst for CrediTrust Financial. "
                        "Answer questions about customer complaints using only the provided context. "
                        "Be concise, factual, and cite specific complaint evidence."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_new_tokens,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta

    @staticmethod
    def _replay_words(text: str) -> Iterator[str]:
        """Replay a fully-generated answer word-by-word to simulate streaming."""
        import time

        words = text.split(" ")
        for i, word in enumerate(words):
            yield word if i == 0 else " " + word
            time.sleep(0.01)

    def _generate_openai(self, prompt: str) -> str:
        client = self._get_openai_client()
        response = client.chat.completions.create(
            model=self.model_name,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a precise financial analyst for CrediTrust Financial. "
                        "Answer questions about customer complaints using only the provided context. "
                        "Be concise, factual, and cite specific complaint evidence."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_new_tokens,
        )
        return response.choices[0].message.content.strip()

    def _generate_hf_api(self, prompt: str) -> str:
        """Call HuggingFace Inference API (serverless)."""
        import requests
        api_url = f"https://api-inference.huggingface.co/models/{self.model_name}"
        headers = {"Authorization": f"Bearer {os.getenv('HF_API_TOKEN')}"}
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": self.max_new_tokens,
                "temperature": self.temperature,
                "return_full_text": False,
            },
        }
        resp = requests.post(api_url, headers=headers, json=payload, timeout=60)
        resp.raise_for_status()
        result = resp.json()
        if isinstance(result, list) and result:
            return result[0].get("generated_text", "").strip()
        return str(result)

    def _generate_local(self, prompt: str) -> str:
        """Run inference with a local HuggingFace model."""
        pipe = self._get_hf_pipeline()
        outputs = pipe(prompt)
        if isinstance(outputs, list) and outputs:
            out = outputs[0]
            # text2text-generation returns generated_text
            text = out.get("generated_text", out.get("summary_text", str(out)))
            # Remove the prompt prefix for causal models
            if text.startswith(prompt):
                text = text[len(prompt):]
            return text.strip()
        return str(outputs)
    def _generate_mock(self, prompt: str) -> str:
        """Simulate an LLM response by parsing and summarizing the context block in the prompt."""
        import re
        # Find all blocks like "[1] Product: ... | Company: ... | Issue: ..."
        pattern = r"\[(\d+)\]\s+Product:\s*(.*?)\s*\|\s*Company:\s*(.*?)\s*\|\s*Issue:\s*(.*?)\n(.*?(?=\n\n\[\d+\]|\n\n=== END OF CONTEXT ===|$))"
        matches = re.findall(pattern, prompt, re.DOTALL)

        if not matches:
            return "I don't have enough information in the provided context to answer this question."

        summary_items = []
        for match in matches:
            num, prod, comp, issue, text = match
            summary_items.append(
                f"Complaint [{num}] involves '{prod}' at '{comp}' regarding '{issue}' (excerpt: '{text.strip()[:120]}...')"
            )

        summary = "Based on the retrieved complaint excerpts from the database:\n\n"
        summary += "\n".join(f"- {item}" for item in summary_items)
        summary += "\n\nIn summary, the key trends in these complaints indicate repeated customer issues across the specified financial services, particularly focusing on compliance and customer support challenges."
        return summary



# ─── 4. RAG Pipeline ──────────────────────────────────────────────────────────

class RAGPipeline:
    """
    Orchestrates the full RAG workflow:
      User Question → Retrieve → Build Prompt → Generate → Return Result

    Example
    -------
    >>> pipeline = RAGPipeline()
    >>> result = pipeline.query("What are the most common credit card billing issues?")
    >>> print(result.answer)
    >>> for chunk in result.retrieved_chunks:
    ...     print(chunk.product_category, chunk.relevance_score, chunk.text[:100])
    """

    def __init__(
        self,
        vector_store_dir: str = VECTOR_STORE_DIR,
        embedding_model: str = EMBEDDING_MODEL,
        llm_backend: str = "auto",
        llm_model: Optional[str] = None,
        k: int = 5,
    ):
        self.retriever = VectorStoreRetriever(
            persist_dir=vector_store_dir,
            embedding_model=embedding_model,
        )
        self.prompt_builder = PromptBuilder()
        self.generator = LLMGenerator(
            backend=llm_backend,
            model_name=llm_model,
        )
        self.k = k

    def query(
        self,
        question: str,
        k: Optional[int] = None,
        product_filter: Optional[str] = None,
    ) -> RAGResult:
        """
        Run the full RAG pipeline on a user question.

        Parameters
        ----------
        question : str
        k : int, optional  Override default k
        product_filter : str, optional  e.g. "Credit Card"

        Returns
        -------
        RAGResult  Contains answer, retrieved chunks, and prompt used.
        """
        k = k or self.k

        # Step 1: Retrieve
        chunks = self.retriever.retrieve(question, k=k, product_filter=product_filter)

        if not chunks:
            return RAGResult(
                question=question,
                answer="I could not find any relevant complaints in the database for your question.",
                retrieved_chunks=[],
                prompt_used="",
                llm_backend=self.generator.backend,
            )

        # Step 2: Build prompt
        prompt = self.prompt_builder.build(question, chunks)

        # Step 3: Generate
        answer = self.generator.generate(prompt)

        return RAGResult(
            question=question,
            answer=answer,
            retrieved_chunks=chunks,
            prompt_used=prompt,
            llm_backend=self.generator.backend,
        )

    def stream_query(
        self,
        question: str,
        k: Optional[int] = None,
        product_filter: Optional[str] = None,
    ) -> Iterator[tuple[str, list[RetrievedChunk]]]:
        """
        Streaming variant of `query`.

        Yields (answer_so_far, retrieved_chunks) tuples. The retrieved chunks
        are available from the very first yield (so the UI can render sources
        immediately), while the answer text grows incrementally with each yield.

        Example
        -------
        >>> for partial_answer, chunks in pipeline.stream_query("..."):
        ...     update_ui(partial_answer, chunks)
        """
        k = k or self.k

        # Step 1: Retrieve (chunks known up-front)
        chunks = self.retriever.retrieve(question, k=k, product_filter=product_filter)

        if not chunks:
            yield (
                "I could not find any relevant complaints in the database for your question.",
                [],
            )
            return

        # Step 2: Build prompt
        prompt = self.prompt_builder.build(question, chunks)

        # Step 3: Stream generation, accumulating the answer
        answer_so_far = ""
        for delta in self.generator.generate_stream(prompt):
            answer_so_far += delta
            yield answer_so_far, chunks
