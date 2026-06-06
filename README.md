# Knowledge Base Query Assistant

**Single-Agent + Tools** — Structured answer retrieval from a JSON knowledge base using TF-IDF ranking.

## Overview

This project implements a knowledge base query assistant that:

- Accepts natural-language user queries
- Searches a curated **JSON knowledge base** using a **TF-IDF ranking engine**
- Returns the best matching answer through an **explicit agent state machine**
- Logs runs with full **observability** into states, tool usage, and metrics
- Includes a Streamlit UI for interaction, results, and evaluation

## Architecture

```
User Query → KBQueryAgent (State Machine) → JSON Search Tool (TF-IDF) → Ranked Answer
                    ↓
            RunLogger (JSONL)
                    ↓
            Streamlit UI (state + transcript + tool I/O + metrics)
```

### State Machine

```
IDLE → QUERY_RECEIVED → SEARCHING → RANKING → ANSWER_READY → COMPLETED
                                            ↘  NO_RESULT   → COMPLETED
Any active state → ERROR → COMPLETED (on exception)
```

## Project Structure

```
├── app.py                  # Streamlit UI (main entry point)
├── agent.py                # State machine + agent logic
├── tools.py                # TF-IDF search/ranking tools (Pydantic schemas)
├── evaluation.py           # Evaluation harness (10 scenarios, 3 metrics, baseline)
├── logger.py               # Run logging (JSON Lines)
├── knowledge_base.json     # JSON knowledge store (30 entries)
├── config.json             # Runtime configuration (seed, parameters)
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
└── logs/                   # Run logs (auto-created)
```

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the Streamlit UI
streamlit run app.py

# 3. Or run the evaluation harness directly
python evaluation.py
```

## Required Technical Components (per guidelines)

| Requirement             | Implementation                                                              |
| ----------------------- | --------------------------------------------------------------------------- |
| **State machine**       | Explicit `AgentState` enum with validated transitions in `agent.py`         |
| **Observability**       | Run ID, JSONL logs, state/tool/message logging in `logger.py`               |
| **Reproducibility**     | Seedable runs; TF-IDF is deterministic; same seed → same output             |
| **Metrics (3+)**        | Precision@K, Mean Reciprocal Rank (MRR), Retrieval Accuracy                 |
| **Scenarios (10)**      | 10 test scenarios in `evaluation.py` with known expected answers            |
| **Baseline comparison** | Random retrieval baseline vs. TF-IDF agent                                  |
| **UI**                  | Streamlit: state display, transcript, tool I/O, metrics dashboard, controls |
| **Guardrails**          | Tool allowlist, max steps, timeouts, Pydantic output validation, reset      |
| **Configuration**       | `config.json` + `.env.example`                                              |

## Metrics

- **Precision@K**: Fraction of top-K results that match the expected answer
- **Mean Reciprocal Rank (MRR)**: Average of 1/rank of the first correct result
- **Retrieval Accuracy**: Whether the expected answer appears in retrieved results

## Demo Flow (5–7 minutes)

1. Show architecture diagram + state machine (Architecture tab)
2. Start a run with a visible seed (sidebar)
3. Show agent/tool actions in UI (Query tab — transcript + tool I/O)
4. Show state transitions (state machine panel)
5. Finish run and show metrics (metrics dashboard)
6. Re-run same seed to show reproducibility (Evaluation tab)
7. Run a failure scenario (e.g., nonsensical query) and show graceful handling
