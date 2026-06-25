"""
embed_and_index.py
------------------
Task 2: Text chunking, embedding, and vector store indexing.

Pipeline:
  1. Load filtered complaints from data/processed/filtered_complaints.csv
  2. Create a stratified sample of 10,000–15,000 complaints
  3. Chunk narratives using RecursiveCharacterTextSplitter
  4. Embed chunks using sentence-transformers/all-MiniLM-L6-v2
  5. Store embeddings in ChromaDB with per-chunk metadata
  6. Persist the vector store to vector_store/

Usage:
    python src/embed_and_index.py [--sample-size 12000] [--chunk-size 500] [--overlap 50]
"""

import os
import sys
import argparse
import logging
import time
import pandas as pd
import numpy as np
from tqdm import tqdm

# ─── Setup logging ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ─── Paths ─────────────────────────────────────────────────────────────────────
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_CSV = os.path.join(ROOT_DIR, "data", "processed", "filtered_complaints.csv")
VECTOR_STORE_DIR = os.path.join(ROOT_DIR, "vector_store")

# ─── Sampling ──────────────────────────────────────────────────────────────────

def stratified_sample(
    df: pd.DataFrame,
    n: int = 12000,
    category_col: str = "product_category",
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Create a stratified sample with proportional representation
    across all product categories.

    Strategy:
      - Calculate each category's proportion in the full dataset.
      - Allocate sample slots proportionally (floor, then top-up with remainder).
      - Sample from each category without replacement.

    Parameters
    ----------
    df : pd.DataFrame
    n : int
        Target total sample size
    category_col : str
        Column to stratify on
    random_state : int

    Returns
    -------
    pd.DataFrame  Stratified sample
    """
    counts = df[category_col].value_counts()
    total = len(df)
    proportions = (counts / total * n).astype(int)

    # Top-up to reach exactly n
    remainder = n - proportions.sum()
    top_categories = (counts / total * n - proportions).nlargest(remainder).index
    proportions[top_categories] += 1

    logger.info(f"Stratified sample allocation:")
    for cat, cnt in proportions.items():
        logger.info(f"  {cat}: {cnt:,} complaints ({cnt/n*100:.1f}%)")

    frames = []
    for cat, cnt in proportions.items():
        available = df[df[category_col] == cat]
        k = min(cnt, len(available))
        frames.append(available.sample(n=k, random_state=random_state))

    sampled = pd.concat(frames).reset_index(drop=True)
    logger.info(f"Total sample: {len(sampled):,} complaints")
    return sampled


# ─── Chunking ──────────────────────────────────────────────────────────────────

def chunk_complaints(
    df: pd.DataFrame,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    text_col: str = "cleaned_narrative",
) -> list[dict]:
    """
    Chunk complaint narratives using LangChain's RecursiveCharacterTextSplitter.

    Justification for chunk_size=500, overlap=50:
      - 500 characters ≈ 80–100 words: long enough to carry semantic meaning,
        short enough to fit in most LLM context windows without diluting relevance.
      - 50-char overlap (10%) ensures that sentences split at a chunk boundary
        are represented in both adjacent chunks, preventing context loss.

    Parameters
    ----------
    df : pd.DataFrame
    chunk_size : int
    chunk_overlap : int
    text_col : str

    Returns
    -------
    list[dict]  Each dict has: text, complaint_id, product_category,
                               product, issue, company, state,
                               date_received, chunk_index, total_chunks
    """
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except ImportError:
        from langchain.text_splitter import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Chunking"):
        text = str(row.get(text_col, "")).strip()
        if not text:
            continue

        splits = splitter.split_text(text)
        for idx, chunk_text in enumerate(splits):
            chunks.append(
                {
                    "text": chunk_text,
                    "complaint_id": str(row.get("complaint_id", "")),
                    "product_category": str(row.get("product_category", "")),
                    "product": str(row.get("product", "")),
                    "issue": str(row.get("issue", "")),
                    "company": str(row.get("company", "")),
                    "state": str(row.get("state", "")),
                    "date_received": str(row.get("date_received", "")),
                    "chunk_index": idx,
                    "total_chunks": len(splits),
                }
            )

    logger.info(f"Generated {len(chunks):,} chunks from {len(df):,} complaints.")
    return chunks


# ─── Embedding + Indexing ──────────────────────────────────────────────────────

def embed_and_store(
    chunks: list[dict],
    persist_dir: str,
    model_name: str = "all-MiniLM-L6-v2",
    collection_name: str = "cfpb_complaints",
    batch_size: int = 256,
) -> None:
    """
    Embed chunks and store in ChromaDB.

    Embedding model: sentence-transformers/all-MiniLM-L6-v2
    Justification:
      - 384-dimensional embeddings — compact but high quality for semantic search
      - ~80 MB model size — fits on CPU without GPU requirements
      - Trained specifically for sentence similarity tasks
      - Widely benchmarked and used in production RAG pipelines
      - Inference speed: ~2,000 sentences/second on CPU

    Parameters
    ----------
    chunks : list[dict]
    persist_dir : str
    model_name : str
    collection_name : str
    batch_size : int
    """
    import chromadb
    from chromadb.config import Settings
    from sentence_transformers import SentenceTransformer

    os.makedirs(persist_dir, exist_ok=True)

    # Load model
    logger.info(f"Loading embedding model: {model_name}")
    model = SentenceTransformer(model_name)

    # Initialize ChromaDB
    logger.info(f"Initializing ChromaDB at: {persist_dir}")
    client = chromadb.PersistentClient(path=persist_dir)

    # Delete existing collection if present
    try:
        client.delete_collection(collection_name)
        logger.info(f"Deleted existing collection: {collection_name}")
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    # Process in batches
    total_batches = (len(chunks) + batch_size - 1) // batch_size
    logger.info(f"Embedding {len(chunks):,} chunks in {total_batches} batches...")

    start = time.time()
    for i in tqdm(range(0, len(chunks), batch_size), desc="Embedding & indexing"):
        batch = chunks[i : i + batch_size]
        texts = [c["text"] for c in batch]
        ids = [f"{c['complaint_id']}_chunk_{c['chunk_index']}" for c in batch]
        metadatas = [
            {
                "complaint_id": c["complaint_id"],
                "product_category": c["product_category"],
                "product": c["product"],
                "issue": c["issue"],
                "company": c["company"],
                "state": c["state"],
                "date_received": c["date_received"],
                "chunk_index": c["chunk_index"],
                "total_chunks": c["total_chunks"],
            }
            for c in batch
        ]

        embeddings = model.encode(texts, batch_size=64, show_progress_bar=False).tolist()

        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

    elapsed = time.time() - start
    logger.info(f"✓ Indexed {collection.count():,} chunks in {elapsed:.1f}s")
    logger.info(f"✓ Vector store persisted to: {persist_dir}")


# ─── Verification ──────────────────────────────────────────────────────────────

def verify_vector_store(
    persist_dir: str,
    collection_name: str = "cfpb_complaints",
    model_name: str = "all-MiniLM-L6-v2",
) -> None:
    """Run a quick sanity check query on the vector store."""
    import chromadb
    from sentence_transformers import SentenceTransformer

    logger.info("Running verification query...")
    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_collection(collection_name)
    model = SentenceTransformer(model_name)

    test_query = "problems with credit card billing charges"
    q_embedding = model.encode([test_query]).tolist()

    results = collection.query(
        query_embeddings=q_embedding,
        n_results=3,
        include=["documents", "metadatas", "distances"],
    )

    logger.info(f"\nVerification query: '{test_query}'")
    for i, (doc, meta, dist) in enumerate(
        zip(results["documents"][0], results["metadatas"][0], results["distances"][0])
    ):
        logger.info(
            f"\n  Result {i+1}: [{meta['product_category']}] "
            f"(distance={dist:.4f})\n  {doc[:200]}..."
        )


# ─── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Chunk, embed, and index CFPB complaints.")
    parser.add_argument("--input", default=PROCESSED_CSV, help="Path to filtered_complaints.csv")
    parser.add_argument("--output", default=VECTOR_STORE_DIR, help="Path to vector store dir")
    parser.add_argument("--sample-size", type=int, default=12000, help="Stratified sample size")
    parser.add_argument("--chunk-size", type=int, default=500, help="Chunk size in characters")
    parser.add_argument("--overlap", type=int, default=50, help="Chunk overlap in characters")
    parser.add_argument("--model", default="all-MiniLM-L6-v2", help="Sentence-transformer model")
    parser.add_argument("--batch-size", type=int, default=256, help="Embedding batch size")
    parser.add_argument("--skip-verify", action="store_true", help="Skip verification query")
    args = parser.parse_args()

    # ── 1. Load
    if not os.path.exists(args.input):
        logger.error(f"Filtered complaints not found at: {args.input}")
        logger.error("Please run the EDA preprocessing notebook first, or:")
        logger.error("  python src/preprocessing.py")
        sys.exit(1)

    logger.info(f"Loading from: {args.input}")
    df = pd.read_csv(args.input, dtype=str)
    logger.info(f"Loaded {len(df):,} complaints.")
    logger.info(f"Product distribution:\n{df['product_category'].value_counts().to_string()}")

    # ── 2. Stratified sample
    sample = stratified_sample(df, n=args.sample_size)

    # ── 3. Chunk
    chunks = chunk_complaints(
        sample,
        chunk_size=args.chunk_size,
        chunk_overlap=args.overlap,
    )

    # ── 4. Embed + Index
    embed_and_store(
        chunks,
        persist_dir=args.output,
        model_name=args.model,
        batch_size=args.batch_size,
    )

    # ── 5. Verify
    if not args.skip_verify:
        verify_vector_store(args.output, model_name=args.model)

    logger.info("\n✓ Task 2 complete! Vector store ready for RAG pipeline.")


if __name__ == "__main__":
    main()
