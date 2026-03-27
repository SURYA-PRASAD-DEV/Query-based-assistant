"""
Evaluation harness for the Knowledge Base Query Assistant.

- 10 test scenarios with known expected answers
- 3 quantitative metrics: Precision@K, Mean Reciprocal Rank (MRR), Retrieval Accuracy
- Baseline comparison: no-tool (random) vs. TF-IDF agent
- Seed reproducibility test
"""

import json
import random
import time
from pathlib import Path
from typing import Any

from agent import KBQueryAgent, RunLog
from logger import RunLogger

# ── Test scenarios (10 required) ──────────────────────────────────────────────

TEST_SCENARIOS = [
    {
        "id": "ts01",
        "query": "Tell me about Python programming language",
        "expected_id": "kb001",
        "description": "Direct question about Python",
    },
    {
        "id": "ts02",
        "query": "How does machine learning work?",
        "expected_id": "kb002",
        "description": "ML concept question",
    },
    {
        "id": "ts03",
        "query": "Explain REST APIs and HTTP methods",
        "expected_id": "kb003",
        "description": "REST API question",
    },
    {
        "id": "ts04",
        "query": "What are containers and Docker?",
        "expected_id": "kb004",
        "description": "Docker/container question",
    },
    {
        "id": "ts05",
        "query": "How to query a relational database?",
        "expected_id": "kb005",
        "description": "SQL database question",
    },
    {
        "id": "ts06",
        "query": "Version control with Git",
        "expected_id": "kb006",
        "description": "Git version control question",
    },
    {
        "id": "ts07",
        "query": "Neural networks and deep learning models",
        "expected_id": "kb007",
        "description": "Deep learning question",
    },
    {
        "id": "ts08",
        "query": "What is NLP and text analysis?",
        "expected_id": "kb016",
        "description": "NLP question",
    },
    {
        "id": "ts09",
        "query": "Kubernetes container orchestration",
        "expected_id": "kb018",
        "description": "Kubernetes question",
    },
    {
        "id": "ts10",
        "query": "What is encryption and cryptography?",
        "expected_id": "kb024",
        "description": "Encryption/security question",
    },
]


# ── Metric computation ────────────────────────────────────────────────────────

def precision_at_k(retrieved_ids: list[str], relevant_id: str, k: int = 3) -> float:
    """Fraction of top-k results that match the expected answer."""
    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0
    return sum(1 for rid in top_k if rid == relevant_id) / len(top_k)


def reciprocal_rank(retrieved_ids: list[str], relevant_id: str) -> float:
    """1/rank of the first correct result. 0 if not found."""
    for i, rid in enumerate(retrieved_ids):
        if rid == relevant_id:
            return 1.0 / (i + 1)
    return 0.0


def retrieval_accuracy(retrieved_ids: list[str], relevant_id: str) -> float:
    """1 if the expected answer is anywhere in retrieved results, else 0."""
    return 1.0 if relevant_id in retrieved_ids else 0.0


# ── Baseline: random retrieval (no-tool baseline) ────────────────────────────

def random_baseline(kb_path: str, query: str, top_k: int, seed: int) -> list[str]:
    """Simulate a no-tool baseline that returns random KB entries."""
    with open(kb_path, "r", encoding="utf-8") as f:
        docs = json.load(f)
    rng = random.Random(seed)
    sampled = rng.sample(docs, min(top_k, len(docs)))
    return [d["id"] for d in sampled]


# ── Run full evaluation ──────────────────────────────────────────────────────

def run_evaluation(
    kb_path: str = "knowledge_base.json",
    top_k: int = 3,
    threshold: float = 0.05,
    seed: int = 42,
) -> dict:
    """
    Run all test scenarios through both the agent and the random baseline.
    Returns aggregate metrics for comparison.
    """
    agent = KBQueryAgent(
        kb_path=kb_path,
        top_k=top_k,
        similarity_threshold=threshold,
        seed=seed,
    )

    agent_results = []
    baseline_results = []

    for scenario in TEST_SCENARIOS:
        # ── Agent run ─────────────────────────────────────────────────
        run_log = agent.run(scenario["query"])
        tool_output = None
        for tc in run_log.tool_calls:
            if tc.tool_name == "search_knowledge_base" and tc.success:
                tool_output = tc.output_data
                break

        retrieved_ids = []
        if tool_output and "results" in tool_output:
            retrieved_ids = [r["id"] for r in tool_output["results"]]

        p_at_k = precision_at_k(retrieved_ids, scenario["expected_id"], top_k)
        rr = reciprocal_rank(retrieved_ids, scenario["expected_id"])
        acc = retrieval_accuracy(retrieved_ids, scenario["expected_id"])

        agent_results.append({
            "scenario_id": scenario["id"],
            "query": scenario["query"],
            "expected_id": scenario["expected_id"],
            "retrieved_ids": retrieved_ids,
            "precision_at_k": p_at_k,
            "reciprocal_rank": rr,
            "retrieval_accuracy": acc,
            "run_id": run_log.run_id,
        })

        # ── Baseline run ──────────────────────────────────────────────
        baseline_ids = random_baseline(kb_path, scenario["query"], top_k, seed)
        bp_at_k = precision_at_k(baseline_ids, scenario["expected_id"], top_k)
        brr = reciprocal_rank(baseline_ids, scenario["expected_id"])
        bacc = retrieval_accuracy(baseline_ids, scenario["expected_id"])

        baseline_results.append({
            "scenario_id": scenario["id"],
            "query": scenario["query"],
            "expected_id": scenario["expected_id"],
            "retrieved_ids": baseline_ids,
            "precision_at_k": bp_at_k,
            "reciprocal_rank": brr,
            "retrieval_accuracy": bacc,
        })

    # ── Aggregate metrics ─────────────────────────────────────────────
    def avg(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    agent_metrics = {
        "mean_precision_at_k": round(avg([r["precision_at_k"] for r in agent_results]), 4),
        "mean_reciprocal_rank": round(avg([r["reciprocal_rank"] for r in agent_results]), 4),
        "retrieval_accuracy": round(avg([r["retrieval_accuracy"] for r in agent_results]), 4),
    }

    baseline_metrics = {
        "mean_precision_at_k": round(avg([r["precision_at_k"] for r in baseline_results]), 4),
        "mean_reciprocal_rank": round(avg([r["reciprocal_rank"] for r in baseline_results]), 4),
        "retrieval_accuracy": round(avg([r["retrieval_accuracy"] for r in baseline_results]), 4),
    }

    return {
        "agent": {
            "per_scenario": agent_results,
            "aggregate": agent_metrics,
        },
        "baseline": {
            "per_scenario": baseline_results,
            "aggregate": baseline_metrics,
        },
        "scenarios_count": len(TEST_SCENARIOS),
        "seed": seed,
        "top_k": top_k,
    }


def test_reproducibility(
    kb_path: str = "knowledge_base.json",
    seed: int = 42,
) -> dict:
    """Run the same seed twice and verify identical outputs."""
    agent = KBQueryAgent(kb_path=kb_path, seed=seed)

    query = "What is machine learning?"
    log1 = agent.run(query)
    log2 = agent.run(query)

    # Compare tool outputs
    ids1 = []
    ids2 = []
    for tc in log1.tool_calls:
        if tc.tool_name == "search_knowledge_base" and tc.success:
            ids1 = [r["id"] for r in tc.output_data.get("results", [])]
    for tc in log2.tool_calls:
        if tc.tool_name == "search_knowledge_base" and tc.success:
            ids2 = [r["id"] for r in tc.output_data.get("results", [])]

    return {
        "seed": seed,
        "query": query,
        "run1_ids": ids1,
        "run2_ids": ids2,
        "reproducible": ids1 == ids2,
        "run1_answer": log1.final_answer,
        "run2_answer": log2.final_answer,
        "answers_match": log1.final_answer == log2.final_answer,
    }


# ── CLI entry point ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  Knowledge Base Query Assistant — Evaluation Harness")
    print("=" * 60)

    results = run_evaluation()

    print(f"\nScenarios: {results['scenarios_count']}")
    print(f"Seed: {results['seed']}")
    print(f"Top-K: {results['top_k']}")

    print("\n── Agent (TF-IDF) Metrics ──")
    for k, v in results["agent"]["aggregate"].items():
        print(f"  {k}: {v}")

    print("\n── Baseline (Random) Metrics ──")
    for k, v in results["baseline"]["aggregate"].items():
        print(f"  {k}: {v}")

    print("\n── Reproducibility Test ──")
    repro = test_reproducibility()
    print(f"  Reproducible: {repro['reproducible']}")
    print(f"  Answers match: {repro['answers_match']}")
