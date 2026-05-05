#!/usr/bin/env python3
"""
Corpus Ingestion Pipeline — HackerRank Orchestrate
===================================================
Walks data/{hackerrank,claude,visa}, parses all files, chunks text into
~400-token overlapping windows, embeds with all-MiniLM-L6-v2, and builds
both a FAISS index and a BM25 index for hybrid retrieval.

Outputs (in code/):
  - corpus.index  — FAISS flat-IP index
  - chunks.json   — chunk metadata + text
  - bm25.pkl      — pickled BM25Okapi index

No network calls. All embeddings run locally.
"""

import json
import os
import pickle
import random
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Deterministic seeds
# ---------------------------------------------------------------------------
random.seed(42)
np.random.seed(42)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent          # code/
REPO_ROOT = SCRIPT_DIR.parent                         # repo root
DATA_DIR = REPO_ROOT / "data"

FAISS_INDEX_PATH = SCRIPT_DIR / "corpus.index"
CHUNKS_JSON_PATH = SCRIPT_DIR / "chunks.json"
BM25_PKL_PATH = SCRIPT_DIR / "bm25.pkl"

# Map top-level data folders → company label
COMPANY_MAP = {
    "hackerrank": "HackerRank",
    "claude": "Claude",
    "visa": "Visa",
}

# Embedding model (runs locally via sentence-transformers)
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

# Chunking parameters (in approximate token count)
CHUNK_SIZE = 400       # target tokens per chunk
CHUNK_OVERLAP = 50     # token overlap between consecutive chunks


# ===================================================================
# 1. FILE DISCOVERY
# ===================================================================

def discover_files() -> list[dict[str, str]]:
    """Walk data directories and return list of {path, company, ext}."""
    files: list[dict[str, str]] = []
    for folder_name, company in COMPANY_MAP.items():
        folder = DATA_DIR / folder_name
        if not folder.exists():
            print(f"[WARN] Data folder not found: {folder}")
            continue
        for fpath in sorted(folder.rglob("*")):
            if fpath.is_file():
                files.append({
                    "path": str(fpath),
                    "company": company,
                    "ext": fpath.suffix.lower(),
                })
    return files


# ===================================================================
# 2. FILE PARSING — extract plain text from each format
# ===================================================================

def parse_markdown(path: str) -> str:
    """Read a Markdown file and return cleaned plain text."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    # Strip markdown link syntax but keep link text
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # Strip images
    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
    # Strip HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Collapse whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_txt(path: str) -> str:
    """Read a plain text file."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read().strip()


def parse_html(path: str) -> str:
    """Parse HTML via BeautifulSoup and extract text."""
    from bs4 import BeautifulSoup
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        soup = BeautifulSoup(f, "html.parser")
    # Remove script/style elements
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    return soup.get_text(separator="\n", strip=True)


def parse_pdf(path: str) -> str:
    """Extract text from a PDF via pdfminer."""
    from pdfminer.high_level import extract_text
    return extract_text(path).strip()


def parse_json_file(path: str) -> str:
    """Read a JSON file and flatten it to text."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        data = json.load(f)
    return _flatten_json(data)


def _flatten_json(obj: Any, depth: int = 0) -> str:
    """Recursively flatten JSON to human-readable text."""
    parts: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            val = _flatten_json(v, depth + 1)
            parts.append(f"{k}: {val}")
    elif isinstance(obj, list):
        for item in obj:
            parts.append(_flatten_json(item, depth + 1))
    else:
        parts.append(str(obj))
    return "\n".join(parts)


def parse_csv_file(path: str) -> str:
    """Read a CSV and convert rows to text."""
    import pandas as pd
    df = pd.read_csv(path, encoding="utf-8", on_bad_lines="skip")
    lines: list[str] = []
    for _, row in df.iterrows():
        line = " | ".join(f"{col}: {val}" for col, val in row.items() if pd.notna(val))
        lines.append(line)
    return "\n".join(lines)


# Dispatcher
PARSERS = {
    ".md": parse_markdown,
    ".txt": parse_txt,
    ".html": parse_html,
    ".htm": parse_html,
    ".pdf": parse_pdf,
    ".json": parse_json_file,
    ".csv": parse_csv_file,
}


def parse_file(path: str, ext: str) -> str:
    """Parse a file based on its extension. Returns empty string on failure."""
    parser = PARSERS.get(ext)
    if parser is None:
        # Fallback: try reading as plain text
        try:
            return parse_txt(path)
        except Exception:
            return ""
    try:
        return parser(path)
    except Exception as e:
        print(f"[WARN] Failed to parse {path}: {e}")
        return ""


# ===================================================================
# 3. CHUNKING — ~400-token overlapping windows
# ===================================================================

def approx_tokenize(text: str) -> list[str]:
    """Simple whitespace tokenizer for chunking. Good enough for ~400-token targets."""
    return text.split()


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks of approximately chunk_size tokens."""
    tokens = approx_tokenize(text)
    if not tokens:
        return []
    if len(tokens) <= chunk_size:
        return [" ".join(tokens)]

    chunks: list[str] = []
    start = 0
    while start < len(tokens):
        end = start + chunk_size
        chunk_tokens = tokens[start:end]
        chunks.append(" ".join(chunk_tokens))
        if end >= len(tokens):
            break
        start += chunk_size - overlap
    return chunks


# ===================================================================
# 4. EMBEDDING
# ===================================================================

def load_embedder():
    """Load the sentence-transformers model."""
    from sentence_transformers import SentenceTransformer
    print(f"Loading embedding model: {EMBED_MODEL_NAME}")
    model = SentenceTransformer(EMBED_MODEL_NAME)
    return model


def embed_chunks(model, texts: list[str], batch_size: int = 256) -> np.ndarray:
    """Embed a list of texts, returning a (N, dim) float32 array."""
    print(f"Embedding {len(texts)} chunks...")
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,   # unit-norm for cosine via inner product
        convert_to_numpy=True,
    )
    return embeddings.astype(np.float32)


# ===================================================================
# 5. INDEX BUILDING
# ===================================================================

def build_faiss_index(embeddings: np.ndarray, save_path: Path):
    """Build a FAISS IndexFlatIP and save to disk."""
    import faiss
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)       # inner-product (cosine when normalized)
    index.add(embeddings)
    faiss.write_index(index, str(save_path))
    print(f"[OK] FAISS index saved: {save_path}  ({index.ntotal} vectors, dim={dim})")


def build_bm25_index(tokenized_corpus: list[list[str]], save_path: Path):
    """Build a BM25Okapi index and pickle it."""
    from rank_bm25 import BM25Okapi
    bm25 = BM25Okapi(tokenized_corpus)
    with open(save_path, "wb") as f:
        pickle.dump(bm25, f)
    print(f"[OK] BM25 index saved: {save_path}  ({len(tokenized_corpus)} documents)")


def save_chunks_metadata(chunks_meta: list[dict], save_path: Path):
    """Save chunk metadata (including text) as JSON."""
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(chunks_meta, f, ensure_ascii=False, indent=2)
    print(f"[OK] Chunks metadata saved: {save_path}  ({len(chunks_meta)} chunks)")


# ===================================================================
# 6. MAIN PIPELINE
# ===================================================================

def main():
    print("=" * 60)
    print("  Corpus Ingestion Pipeline")
    print("=" * 60)

    # Step 1: Discover files
    files = discover_files()
    print(f"\nDiscovered {len(files)} files across {len(COMPANY_MAP)} companies")
    for company in COMPANY_MAP.values():
        count = sum(1 for f in files if f["company"] == company)
        print(f"  {company}: {count} files")

    # Step 2: Parse and chunk
    all_chunks: list[dict] = []
    chunk_counter = 0

    print("\nParsing and chunking documents...")
    for file_info in tqdm(files, desc="Processing files"):
        text = parse_file(file_info["path"], file_info["ext"])
        if not text or len(text.strip()) < 20:
            continue

        chunks = chunk_text(text)
        rel_path = os.path.relpath(file_info["path"], REPO_ROOT)
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "chunk_id": f"chunk_{chunk_counter:06d}",
                "company": file_info["company"],
                "source_file": rel_path.replace("\\", "/"),
                "chunk_index": i,
                "total_chunks": len(chunks),
                "text": chunk,
            })
            chunk_counter += 1

    print(f"\nTotal chunks: {len(all_chunks)}")
    for company in COMPANY_MAP.values():
        count = sum(1 for c in all_chunks if c["company"] == company)
        print(f"  {company}: {count} chunks")

    if not all_chunks:
        print("ERROR: No chunks produced. Check data/ directory.")
        sys.exit(1)

    # Step 3: Embed chunks
    model = load_embedder()
    texts = [c["text"] for c in all_chunks]
    embeddings = embed_chunks(model, texts)

    # Step 4: Build FAISS index
    build_faiss_index(embeddings, FAISS_INDEX_PATH)

    # Step 5: Build BM25 index
    tokenized = [t.lower().split() for t in texts]
    build_bm25_index(tokenized, BM25_PKL_PATH)

    # Step 6: Save chunk metadata
    save_chunks_metadata(all_chunks, CHUNKS_JSON_PATH)

    print("\n" + "=" * 60)
    print("  Ingestion complete!")
    print("=" * 60)
    print(f"  FAISS index : {FAISS_INDEX_PATH}")
    print(f"  Chunks JSON : {CHUNKS_JSON_PATH}")
    print(f"  BM25 index  : {BM25_PKL_PATH}")
    print(f"  Total chunks: {len(all_chunks)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
