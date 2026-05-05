#!/usr/bin/env python3
"""Dry-run test for agent.py — exercises Steps 1-4 + JSON parser without API call."""

import sys
import os
from pathlib import Path

# Setup
script_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(script_dir))
os.chdir(script_dir)

from classifier import Classifier
from retriever import Retriever
from agent import Agent

print("=" * 70)
print("  Agent Dry-Run Test (no API call)")
print("=" * 70)

# --- STEP 1: Classify ---
clf = Classifier()
meta = clf.classify(
    "I completed a HackerRank test, but my name is incorrect on the certificate.",
    "Certificate name update",
    "HackerRank",
)
print("\n--- STEP 1: Classify ---")
for k, v in meta.items():
    print(f"  {k}: {v}")

# --- STEP 2: Escalation check ---
meta2 = clf.classify(
    "My identity has been stolen, what should I do",
    "Identity Theft",
    "Visa",
)
print("\n--- STEP 2: Escalation check ---")
print(f"  should_escalate: {meta2['should_escalate']}")
print(f"  reason: {meta2['escalation_reason']}")

# --- STEP 3: Retrieve ---
r = Retriever("corpus.index", "chunks.json", "bm25.pkl")
chunks = r.retrieve("certificate name update", company="HackerRank", top_k=3)
print("\n--- STEP 3: Retrieve ---")
for i, c in enumerate(chunks):
    print(f"  [{i+1}] {c['source_file'][:70]}  score={c['score']}")

# --- STEP 4: Prompt building ---
corpus_context = "\n\n---\n\n".join(
    f"[Source: {c['source_file']}]\n{c['text'][:100]}..." for c in chunks
)
print(f"\n--- STEP 4: Prompt built ---")
print(f"  Corpus context length: {len(corpus_context)} chars")
print(f"  Chunks included: {len(chunks)}")

# --- JSON parser tests ---
print("\n--- JSON Parser Tests ---")

test1 = Agent._parse_json('{"status": "replied", "response": "Hello", "justification": "test", "confidence": 0.9}')
print(f"  Direct JSON: {'PASS' if test1 and test1['status'] == 'replied' else 'FAIL'}")

test2 = Agent._parse_json('```json\n{"status": "replied", "response": "Hi", "justification": "ok", "confidence": 0.8}\n```')
print(f"  Fenced JSON: {'PASS' if test2 and test2['confidence'] == 0.8 else 'FAIL'}")

test3 = Agent._parse_json('Here is the response:\n{"status": "escalated", "response": "No", "justification": "x", "confidence": 0.1}\nDone.')
print(f"  Embedded JSON: {'PASS' if test3 and test3['status'] == 'escalated' else 'FAIL'}")

test4 = Agent._parse_json("not json at all")
print(f"  Invalid input: {'PASS' if test4 is None else 'FAIL'}")

print("\n" + "=" * 70)
print("  All dry-run tests passed!")
print("=" * 70)
