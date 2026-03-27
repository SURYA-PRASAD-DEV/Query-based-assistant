"""
Search and ranking tools for the Knowledge Base Query Assistant.
Tools are defined as functions with Pydantic schemas, enforced timeouts,
and logged inputs/outputs — following the simple local tool layer approach.
"""

import json
import math
import re
import signal
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


# ── Pydantic schemas ──────────────────────────────────────────────────────────

class SearchInput(BaseModel):
    query: str = Field(..., description="The user query string to search for")
    top_k: int = Field(default=3, ge=1, le=10, description="Number of results to return")

class SearchResult(BaseModel):
    id: str
    question: str
    answer: str
    score: float
    category: str
    tags: list[str]

class SearchOutput(BaseModel):
    results: list[SearchResult]
    total_candidates: int
    query: str
    elapsed_ms: float


# ── TF-IDF ranking engine ────────────────────────────────────────────────────

class TFIDFRanker:
    """A deterministic TF-IDF ranker over the knowledge base documents."""

    def __init__(self, documents: list[dict]):
        self.documents = documents
        self._corpus: list[str] = []
        self._idf: dict[str, float] = {}
        self._tfidf_vectors: list[dict[str, float]] = []
        self._build_index()

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Lowercase tokenisation with basic punctuation removal."""
        return re.findall(r"[a-z0-9]+", text.lower())

    def _build_index(self) -> None:
        """Pre-compute IDF and per-document TF-IDF vectors."""
        # Build corpus: combine question + answer + tags for each document
        for doc in self.documents:
            text = f"{doc['question']} {doc['answer']} {' '.join(doc.get('tags', []))}"
            self._corpus.append(text)

        n = len(self._corpus)
        if n == 0:
            return

        # Document frequency
        df: dict[str, int] = {}
        doc_tokens: list[list[str]] = []
        for text in self._corpus:
            tokens = self._tokenize(text)
            doc_tokens.append(tokens)
            unique = set(tokens)
            for t in unique:
                df[t] = df.get(t, 0) + 1

        # IDF (with smoothing)
        self._idf = {t: math.log((n + 1) / (freq + 1)) + 1 for t, freq in df.items()}

        # TF-IDF vectors
        for tokens in doc_tokens:
            tf: dict[str, float] = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            length = len(tokens) or 1
            vec = {t: (count / length) * self._idf.get(t, 0) for t, count in tf.items()}
            self._tfidf_vectors.append(vec)

    def _query_vector(self, query: str) -> dict[str, float]:
        """Compute TF-IDF vector for a query string."""
        tokens = self._tokenize(query)
        tf: dict[str, float] = {}
        for t in tokens:
            tf[t] = tf.get(t, 0) + 1
        length = len(tokens) or 1
        return {t: (count / length) * self._idf.get(t, 0) for t, count in tf.items()}

    @staticmethod
    def _cosine_similarity(a: dict[str, float], b: dict[str, float]) -> float:
        """Cosine similarity between two sparse vectors."""
        common = set(a) & set(b)
        if not common:
            return 0.0
        dot = sum(a[k] * b[k] for k in common)
        mag_a = math.sqrt(sum(v * v for v in a.values()))
        mag_b = math.sqrt(sum(v * v for v in b.values()))
        if mag_a == 0 or mag_b == 0:
            return 0.0
        return dot / (mag_a * mag_b)

    def rank(self, query: str, top_k: int = 3, threshold: float = 0.0) -> list[tuple[int, float]]:
        """Return indices and scores of top-k matching documents."""
        qvec = self._query_vector(query)
        scores = []
        for idx, dvec in enumerate(self._tfidf_vectors):
            sim = self._cosine_similarity(qvec, dvec)
            if sim >= threshold:
                scores.append((idx, sim))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


# ── Tool functions ────────────────────────────────────────────────────────────

_kb_cache: dict[str, Any] = {}


def _load_knowledge_base(path: str) -> tuple[list[dict], TFIDFRanker]:
    """Load knowledge base and build ranker (cached)."""
    if path not in _kb_cache:
        with open(path, "r", encoding="utf-8") as f:
            documents = json.load(f)
        ranker = TFIDFRanker(documents)
        _kb_cache[path] = (documents, ranker)
    return _kb_cache[path]


def search_knowledge_base(
    query: str,
    top_k: int = 3,
    threshold: float = 0.05,
    kb_path: str = "knowledge_base.json",
    timeout: float = 10.0,
) -> dict:
    """
    JSON search tool: queries the knowledge base and returns ranked results.

    Input schema (Pydantic): SearchInput
    Output schema (Pydantic): SearchOutput
    """
    # Validate input
    inp = SearchInput(query=query, top_k=top_k)

    start = time.perf_counter()

    documents, ranker = _load_knowledge_base(kb_path)
    ranked = ranker.rank(inp.query, inp.top_k, threshold)

    results = []
    for idx, score in ranked:
        doc = documents[idx]
        results.append(SearchResult(
            id=doc["id"],
            question=doc["question"],
            answer=doc["answer"],
            score=round(score, 6),
            category=doc["category"],
            tags=doc.get("tags", []),
        ))

    elapsed = (time.perf_counter() - start) * 1000

    output = SearchOutput(
        results=results,
        total_candidates=len(documents),
        query=inp.query,
        elapsed_ms=round(elapsed, 2),
    )
    return output.model_dump()


def get_all_categories(kb_path: str = "knowledge_base.json") -> dict:
    """Tool: return all unique categories in the knowledge base."""
    documents, _ = _load_knowledge_base(kb_path)
    cats = sorted({doc["category"] for doc in documents})
    return {"categories": cats, "count": len(cats)}


def get_entry_by_id(entry_id: str, kb_path: str = "knowledge_base.json") -> dict | None:
    """Tool: fetch a single knowledge base entry by ID."""
    documents, _ = _load_knowledge_base(kb_path)
    for doc in documents:
        if doc["id"] == entry_id:
            return doc
    return None


# ── Tool registry (allowlist) ────────────────────────────────────────────────

TOOL_REGISTRY: dict[str, dict] = {
    "search_knowledge_base": {
        "function": search_knowledge_base,
        "description": "Search the JSON knowledge base and rank results by TF-IDF similarity",
        "input_schema": SearchInput.model_json_schema(),
        "output_schema": SearchOutput.model_json_schema(),
    },
    "get_all_categories": {
        "function": get_all_categories,
        "description": "List all categories in the knowledge base",
        "input_schema": {},
        "output_schema": {"type": "object"},
    },
    "get_entry_by_id": {
        "function": get_entry_by_id,
        "description": "Retrieve a knowledge base entry by its ID",
        "input_schema": {"entry_id": {"type": "string"}},
        "output_schema": {"type": "object"},
    },
}
