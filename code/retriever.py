#!/usr/bin/env python3
"""
Hybrid Retriever — HackerRank Orchestrate
==========================================
Combines BM25 keyword search and FAISS semantic search using
Reciprocal Rank Fusion (RRF) for robust document retrieval.

Usage:
    from retriever import Retriever
    r = Retriever("corpus.index", "chunks.json", "bm25.pkl")
    results = r.retrieve("How do I reset my password?", company="HackerRank", top_k=8)
"""

import json
import pickle
import time
from collections import defaultdict
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RRF_K = 60                   # RRF smoothing constant
CANDIDATE_POOL = 20          # candidates from each retrieval method
COMPANY_BOOST = 1.5          # score multiplier for matching company
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"


class Retriever:
    """Hybrid BM25 + FAISS retriever with Reciprocal Rank Fusion."""

    def __init__(self, index_path: str, chunks_path: str, bm25_path: str):
        self._index_path = Path(index_path)
        self._chunks_path = Path(chunks_path)
        self._bm25_path = Path(bm25_path)

        # Lazy-loaded components (heavy imports deferred)
        self._faiss_index = None
        self._chunks: list[dict] = []
        self._bm25 = None
        self._embed_model = None

        self._load()

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _load(self):
        """Load all three index artifacts from disk."""
        import faiss

        print(f"Loading FAISS index from {self._index_path} ...")
        self._faiss_index = faiss.read_index(str(self._index_path))
        print(f"  -> {self._faiss_index.ntotal} vectors, dim={self._faiss_index.d}")

        print(f"Loading chunks from {self._chunks_path} ...")
        with open(self._chunks_path, "r", encoding="utf-8") as f:
            self._chunks = json.load(f)
        print(f"  -> {len(self._chunks)} chunks")

        print(f"Loading BM25 index from {self._bm25_path} ...")
        with open(self._bm25_path, "rb") as f:
            self._bm25 = pickle.load(f)
        print(f"  -> BM25 ready")

        # Validate consistency
        assert len(self._chunks) == self._faiss_index.ntotal, (
            f"Chunk count mismatch: {len(self._chunks)} chunks vs "
            f"{self._faiss_index.ntotal} FAISS vectors"
        )

    def _get_embed_model(self):
        """Lazy-load the sentence-transformers model."""
        if self._embed_model is None:
            from sentence_transformers import SentenceTransformer
            print(f"Loading embedding model: {EMBED_MODEL_NAME} ...")
            self._embed_model = SentenceTransformer(EMBED_MODEL_NAME)
            print("  -> Embedding model ready")
        return self._embed_model

    # ------------------------------------------------------------------
    # Core retrieval
    # ------------------------------------------------------------------

    def _embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string, returning a (1, dim) float32 array."""
        model = self._get_embed_model()
        vec = model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vec.astype(np.float32)

    def _bm25_search(self, query: str, top_n: int = CANDIDATE_POOL) -> list[tuple[int, float]]:
        """
        Run BM25 keyword search.
        Returns list of (chunk_index, bm25_score) sorted descending by score.
        """
        tokens = query.lower().split()
        scores = self._bm25.get_scores(tokens)
        # Get top_n indices by score
        top_indices = np.argsort(scores)[::-1][:top_n]
        return [(int(idx), float(scores[idx])) for idx in top_indices if scores[idx] > 0]

    def _faiss_search(self, query: str, top_n: int = CANDIDATE_POOL) -> list[tuple[int, float]]:
        """
        Run FAISS semantic search (inner product on normalized vectors = cosine).
        Returns list of (chunk_index, similarity_score) sorted descending.
        """
        query_vec = self._embed_query(query)
        scores, indices = self._faiss_index.search(query_vec, top_n)
        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx >= 0:  # FAISS returns -1 for missing results
                results.append((int(idx), float(score)))
        return results

    def _reciprocal_rank_fusion(
        self,
        ranked_lists: list[list[tuple[int, float]]],
        k: int = RRF_K,
    ) -> dict[int, float]:
        """
        Merge multiple ranked lists using Reciprocal Rank Fusion.
        
        RRF score for document d = sum over all lists of 1/(k + rank_i(d))
        where rank_i is 1-based rank in list i.
        
        Returns {chunk_index: rrf_score}.
        """
        fused: dict[int, float] = defaultdict(float)
        for ranked_list in ranked_lists:
            for rank_1based, (doc_idx, _raw_score) in enumerate(ranked_list, start=1):
                fused[doc_idx] += 1.0 / (k + rank_1based)
        return dict(fused)

    def retrieve(
        self,
        query: str,
        company: str | None = None,
        top_k: int = 8,
    ) -> list[dict]:
        """
        Retrieve top_k chunks most relevant to the query using hybrid search.

        Steps:
            1. BM25 keyword search -> top 20 candidates
            2. FAISS semantic search -> top 20 candidates
            3. Reciprocal Rank Fusion (RRF) to merge
            4. Company boost (1.5x) if company is specified
            5. Return top_k results

        Args:
            query:   The search query string.
            company: If set, boost chunks from this company by 1.5x.
                     One of "HackerRank", "Claude", "Visa", or None.
            top_k:   Number of results to return.

        Returns:
            List of dicts: {text, company, source_file, score, chunk_id}
        """
        # Step 1 & 2: Dual retrieval
        bm25_results = self._bm25_search(query, top_n=CANDIDATE_POOL)
        faiss_results = self._faiss_search(query, top_n=CANDIDATE_POOL)

        # Step 3: RRF fusion
        rrf_scores = self._reciprocal_rank_fusion([bm25_results, faiss_results])

        # Step 4: Company boost
        if company is not None:
            company_lower = company.strip().lower()
            for idx in rrf_scores:
                chunk_company = self._chunks[idx].get("company", "").lower()
                if chunk_company == company_lower:
                    rrf_scores[idx] *= COMPANY_BOOST

        # Step 5: Sort and return top_k
        sorted_indices = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)
        top_indices = sorted_indices[:top_k]

        results = []
        for idx in top_indices:
            chunk = self._chunks[idx]
            results.append({
                "text": chunk["text"],
                "company": chunk["company"],
                "source_file": chunk["source_file"],
                "chunk_id": chunk["chunk_id"],
                "score": round(rrf_scores[idx], 6),
            })
        return results


# ======================================================================
# Smoke test
# ======================================================================

def _smoke_test():
    """Quick end-to-end test of the retriever."""
    script_dir = Path(__file__).resolve().parent

    index_path = script_dir / "corpus.index"
    chunks_path = script_dir / "chunks.json"
    bm25_path = script_dir / "bm25.pkl"

    print("=" * 70)
    print("  Retriever Smoke Test")
    print("=" * 70)

    retriever = Retriever(
        index_path=str(index_path),
        chunks_path=str(chunks_path),
        bm25_path=str(bm25_path),
    )

    queries = [
        ("How do I reset my HackerRank password?", "HackerRank"),
        ("What happens if I dispute a Visa charge?", "Visa"),
    ]

    for query, company in queries:
        print(f"\n{'-' * 70}")
        print(f"  Query:   {query}")
        print(f"  Company: {company}")
        print(f"{'-' * 70}")

        t0 = time.time()
        results = retriever.retrieve(query, company=company, top_k=3)
        elapsed = time.time() - t0

        for i, r in enumerate(results, 1):
            print(f"\n  [{i}] score={r['score']:.6f}  company={r['company']}")
            print(f"      source: {r['source_file']}")
            # Show first 200 chars of text
            snippet = r["text"][:200].replace("\n", " ")
            print(f"      text:   {snippet}...")

        print(f"\n  Retrieval time: {elapsed:.3f}s")

    print(f"\n{'=' * 70}")
    print("  Smoke test complete!")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    _smoke_test()
