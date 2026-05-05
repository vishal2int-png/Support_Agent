# HackerRank Orchestrate — Support Triage Agent

AI-powered support ticket resolution agent that uses hybrid retrieval (FAISS + BM25) over HackerRank, Claude, and Visa knowledge bases.

## Quick Start

### 1. Install dependencies

```bash
cd code
pip install -r requirements.txt
```

### 2. Set up environment

```bash
cp ../.env.example ../.env
# Edit ../.env and add your ANTHROPIC_API_KEY
```

### 3. Run corpus ingestion

```bash
python ingest.py
```

This will:
- Walk all files in `data/hackerrank/`, `data/claude/`, `data/visa/`
- Parse Markdown content and extract plain text
- Chunk documents into ~400-token overlapping windows (50-token overlap)
- Embed chunks using `all-MiniLM-L6-v2` (runs locally, no API calls)
- Save a FAISS index to `corpus.index`
- Save chunk metadata to `chunks.json`
- Save a BM25 index to `bm25.pkl`

### 4. Run the agent

```bash
python main.py
```

Reads `support_tickets/support_tickets.csv` and writes predictions to `support_tickets/output.csv`.

## Architecture

```
data/
├── hackerrank/  — HackerRank help center docs (394 articles)
├── claude/      — Claude Help Center export (321 articles)
└── visa/        — Visa consumer + small-business support

code/
├── ingest.py        — Corpus ingestion & indexing pipeline
├── agent.py         — Agent logic (retrieval + LLM reasoning)
├── main.py          — Entry point: reads tickets, runs agent, writes output
├── requirements.txt — Pinned Python dependencies
├── corpus.index     — FAISS vector index (generated)
├── chunks.json      — Chunk metadata (generated)
└── bm25.pkl         — BM25 index (generated)
```

## Constraints

- All embeddings run locally (sentence-transformers, no network calls)
- API keys read from environment variables only
- Deterministic: seeded random/numpy where relevant
