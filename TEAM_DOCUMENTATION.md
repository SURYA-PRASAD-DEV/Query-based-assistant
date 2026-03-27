# Knowledge Base Query Assistant — Team Documentation

**Project:** Single-Agent AI: Knowledge Base Query Assistant  
**Track:** Single-Agent + Tools  
**Tech Stack:** Python 3.11 · Streamlit · Pydantic · TF-IDF (local, no paid APIs)  
**Duration:** 2 Weeks  

---

## Team Members & Role Assignment

| # | Member | Role |
|---|--------|------|
| 1 | **Aman Kumar** | Project Lead · State Machine & Agent Core |
| 2 | **Nithya R** | Knowledge Base Design & Search/Ranking Tools |
| 3 | **Deepak B P** | Streamlit UI & Visualization |
| 4 | **D Tejesh** | Evaluation Harness & Metrics |
| 5 | **Lalith S** | Logging, Observability & Configuration |
| 6 | **Surya Prasad** | Integration, Demo Preparation & Documentation |

---

## 1. Aman Kumar — Project Lead · State Machine & Agent Core

### Owned Files
| File | Scope |
|------|-------|
| [agent.py](agent.py) | Full ownership |
| [config.json](config.json) | Runtime parameter defaults |

### Responsibilities

**State Machine Design**
- Define and own the `AgentState` enum (`IDLE → QUERY_RECEIVED → SEARCHING → RANKING → ANSWER_READY / NO_RESULT → COMPLETED → ERROR`)
- Maintain the `TRANSITIONS` dictionary (valid state-to-state paths)
- Ensure every transition logs `previous_state → event → next_state`

**Agent Core (`KBQueryAgent`)**
- Implement `run(query, should_stop)` orchestration method
- Enforce the tool allowlist (`TOOL_ALLOWLIST`) before any tool call
- Implement the `max_steps` guardrail (raises `RuntimeError` when exceeded)
- Implement real timeout enforcement via `ThreadPoolExecutor` + `future.result(timeout=...)`
- Wire human-override stop checkpoints (`_is_stopped()`) at each state boundary
- Attach `scenario` and `parameters` fields to every `RunLog` for per-run config traceability

**Pydantic Data Models**
- Own `StateTransition`, `ToolCall`, `RunLog` Pydantic models
- Ensure `RunLog` captures: `run_id`, `seed`, `agent_name`, `scenario`, `parameters`, `state_transitions`, `tool_calls`, `messages`, `final_answer`, `metrics`, `start_time`, `end_time`

**Project Coordination**
- Define the integration contract between all modules (function signatures, shared model types)
- Review pull requests / code from all other members
- Ensure the project remains strictly compliant with the PDF guidelines

### Key Lines to Maintain
- `agent.py:23` — `AgentState` enum  
- `agent.py:35` — `TRANSITIONS` table  
- `agent.py:88` — `TOOL_ALLOWLIST`  
- `agent.py:153` — max-steps guardrail  
- `agent.py:164–166` — `ThreadPoolExecutor` timeout enforcement  

---

## 2. Nithya R — Knowledge Base Design & Search/Ranking Tools

### Owned Files
| File | Scope |
|------|-------|
| [tools.py](tools.py) | Full ownership |
| [knowledge_base.json](knowledge_base.json) | Full ownership |

### Responsibilities

**Knowledge Base (`knowledge_base.json`)**
- Maintain the 30-entry JSON knowledge store; each entry must contain: `id`, `question`, `answer`, `category`, `tags`
- Expand or curate entries to improve retrieval accuracy when needed
- Ensure entries are diverse across categories (programming, AI, devops, database, networking, security, etc.)
- Validate JSON schema integrity — no malformed or duplicate entries

**TF-IDF Ranking Engine (`TFIDFRanker`)**
- Own the full TF-IDF pipeline: tokenisation → IDF computation → per-doc vector building → cosine similarity
- Maintain deterministic, seedable behaviour (same input always produces same output)
- Tune IDF smoothing formula: `log((n+1)/(freq+1)) + 1`
- Profile and optimise the `_build_index()` method for large KB sizes

**Tool Functions & Registry**
- Own `search_knowledge_base()` — the primary JSON search tool
- Own `get_all_categories()` and `get_entry_by_id()` utility tools
- Maintain Pydantic input/output schemas: `SearchInput`, `SearchResult`, `SearchOutput`
- Keep `TOOL_REGISTRY` accurate (function reference, description, input/output JSON schemas)
- Validate all tool outputs via `SearchOutput.model_dump()` before returning

**Tool Determinism Contract**
- Guarantee: for the same `query`, `top_k`, `threshold`, and identical `knowledge_base.json`, the result is always identical (no randomness)

### Key Lines to Maintain
- `tools.py:20` — `SearchInput` Pydantic model  
- `tools.py:32` — `SearchOutput` Pydantic model  
- `tools.py:45–110` — `TFIDFRanker` class  
- `tools.py:120–180` — `search_knowledge_base()` function  
- `tools.py:200–215` — `TOOL_REGISTRY`  

---

## 3. Deepak B P — Streamlit UI & Visualization

### Owned Files
| File | Scope |
|------|-------|
| [app.py](app.py) | Full ownership |

### Responsibilities

**Run Controls (Sidebar)**
- Seed input (`st.number_input`) — visible, user-configurable
- Top-K slider and similarity threshold slider
- `▶️ Run Query` — Start button (disabled when stop override is active)
- `⏹️ Stop Run` — Human override: sets `stop_requested` session flag
- `🗑️ Reset Session` — Clears run state and stop override flag
- Tool allowlist display section (shows all approved tools)

**Query Tab — Live Display**
- `🤖 Active Agent` panel (sources from `run_log.agent_name`, shown before and after runs)
- State machine panel: shows all states, highlights current state with `🟢`
- `🔄 State Transitions` list: renders `previous_state → event → next_state` for every transition
- `💬 Agent Transcript`: renders user and agent messages as `st.chat_message` bubbles
- `🔧 Tool Calls`: per-call expanders showing JSON input and JSON output side by side
- `📊 Run Metrics` dashboard: 4-column metric tiles (Results Found, Top Score, Search Time, Answer Found)
- Run caption: `Run ID | Seed | Active Agent`

**Evaluation Tab**
- Evaluation seed + top-K inputs
- `▶️ Run Evaluation` button triggering `run_evaluation()`
- Aggregate metrics comparison columns: Agent (TF-IDF) vs Baseline (Random)
- Per-scenario expandable results
- `🔁 Reproducibility Check` button and result display

**Architecture Tab**
- ASCII architecture diagram (system layers)
- ASCII state machine diagram
- Tool schema expandable sections

**Run Logs Tab**
- List all previous runs from `RunLogger.list_runs()`
- Expandable per-run full JSON viewer

**UI Correctness Requirement (from PDF)**  
The following must always be visible after every run:
- Current state + state transition history ✓
- Which agent is active ✓
- Agent messages/transcript ✓
- Tool calls (tool name + JSON input/output) ✓
- Metrics dashboard ✓
- Run controls (Start / Reset / Seed / Stop) ✓

---

## 4. D Tejesh — Evaluation Harness & Metrics

### Owned Files
| File | Scope |
|------|-------|
| [evaluation.py](evaluation.py) | Full ownership |

### Responsibilities

**10 Test Scenarios (`TEST_SCENARIOS`)**
- Maintain the 10 mandatory test scenarios, each with: `id`, `query`, `expected_id`, `description`
- Ensure scenarios cover diverse categories (AI, programming, devops, networking, security, etc.)
- Scenarios must have a known correct expected `id` matching a `knowledge_base.json` entry

**Three Quantitative Metrics**
| Metric | Function | Description |
|--------|----------|-------------|
| Precision@K | `precision_at_k()` | Fraction of top-K results matching expected answer |
| Mean Reciprocal Rank | `reciprocal_rank()` | 1/rank of first correct result; 0 if absent |
| Retrieval Accuracy | `retrieval_accuracy()` | 1 if expected answer anywhere in top-K |

**No-Tool Baseline**
- `random_baseline()`: returns randomly sampled KB entries (seeded, deterministic) to simulate the "no-tool" scenario required by PDF
- Aggregate baseline metrics must be computed and compared against agent metrics

**`run_evaluation()` Orchestration**
- Loops over all 10 scenarios, runs agent + baseline for each
- Computes per-scenario and aggregate metrics
- Returns structured dict for both Streamlit UI consumption and CLI output

**Reproducibility Test**
- `test_reproducibility()`: runs the same query twice with the same seed
- Asserts `run1_ids == run2_ids` and `run1_answer == run2_answer`
- Must return `reproducible: True` and `answers_match: True`

**CLI Output**
- `if __name__ == "__main__"` block must print formatted metrics table and reproducibility result
- `python evaluation.py` must run cleanly and show results

### Key Lines to Maintain
- `evaluation.py:21` — `TEST_SCENARIOS` list  
- `evaluation.py:87` — `precision_at_k()`  
- `evaluation.py:95` — `reciprocal_rank()`  
- `evaluation.py:103` — `retrieval_accuracy()`  
- `evaluation.py:110` — `random_baseline()`  
- `evaluation.py:125` — `run_evaluation()`  
- `evaluation.py:216` — `test_reproducibility()`  

---

## 5. Lalith S — Logging, Observability & Configuration

### Owned Files
| File | Scope |
|------|-------|
| [logger.py](logger.py) | Full ownership |
| [.env.example](.env.example) | Full ownership |
| [requirements.txt](requirements.txt) | Full ownership |

### Responsibilities

**Structured Run Logging (`RunLogger`)**
- `save_run(run_log)`: persists two artifacts per run:
  1. `logs/<run_id>.json` — full structured run log (all fields)
  2. `logs/<run_id>.config.json` — per-run config artifact containing `run_id`, `seed`, `scenario`, `parameters`
- `all_runs.jsonl` — aggregate JSON Lines file, one record per line, for downstream analysis
- `load_run(run_id)` — fetch individual run by ID
- `list_runs()` — return lightweight summary list (id, query, seed, answer_found, top_score, start_time)
- `clear_logs()` — remove all log files (used by UI reset)

**Observability Requirements (from PDF)**
- Every run must have a unique `Run ID` (UUID4)
- Log must capture: agent name, prompt/inputs, tool calls, tool I/O, state transitions, timestamps
- Storage format: JSON Lines (`.jsonl`) recommended by PDF

**Configuration**
- Keep `.env.example` up to date with all required environment variables
- Ensure `requirements.txt` lists all packages with minimum version pins (`streamlit>=1.30.0`, `pydantic>=2.0.0`, `python-dotenv>=1.0.0`)
- Validate that `config.json` keys match what `app.py` and `agent.py` consume

**Log Directory**
- Ensure `logs/` directory is auto-created on first run
- Ensure no sensitive data appears in log files

### Key Lines to Maintain
- `logger.py:35` — per-run `.config.json` artifact  
- `logger.py:40–41` — `scenario` and `parameters` fields in config artifact  
- `logger.py:47` — `all_runs.jsonl` aggregate append  

---

## 6. Surya Prasad — Integration, Demo Preparation & Documentation

### Owned Files
| File | Scope |
|------|-------|
| [README.md](README.md) | Full ownership |

### Responsibilities

**Integration Testing**
- Run `python evaluation.py` before every demo — must show:
  - Agent MRR = 1.0, Retrieval Accuracy = 1.0
  - Baseline clearly weaker than agent
  - `Reproducible: True`, `Answers match: True`
- Run `streamlit run app.py` and manually verify all 4 UI tabs work correctly
- Test the Stop/Reset/Seed controls in the UI
- Test failure scenario: submit a nonsensical query like `"xyzzy foobar quux"` and confirm graceful `No matching answer found` response

**Demo Script (5–7 minutes, per PDF requirements)**

| Step | Action | Where |
|------|--------|-------|
| 1 | Show Architecture Diagram + State Machine | Architecture tab |
| 2 | Set seed to `42`, submit a query | Sidebar + Query tab |
| 3 | Show agent/tool actions live | Transcript + Tool Calls panels |
| 4 | Point out state transitions panel | State Machine panel |
| 5 | Show metrics dashboard | Run Metrics tiles |
| 6 | Re-run exact same seed → same output | Evaluation tab → Reproducibility Check |
| 7 | Submit a nonsensical query → graceful No-Result | Query tab |

**README.md Maintenance**
- Keep setup instructions accurate (`pip install -r requirements.txt`, `streamlit run app.py`)
- Keep architecture diagram and state machine diagram in sync with actual code
- Keep the required technical components table accurate
- Keep the metrics definitions section updated

**Final Submission Checklist**
- [ ] `python evaluation.py` passes cleanly
- [ ] `streamlit run app.py` launches without errors
- [ ] All 7 mandatory UI elements are visible after a query run
- [ ] Per-run `.config.json` artifacts appear in `logs/`
- [ ] `Reproducible: True` confirmed via Evaluation tab
- [ ] Demo script rehearsed and fits within 7 minutes
- [ ] README is accurate and complete

---

## 2-Week Project Timeline

### Week 1 — Backbone

| Day | Task | Owner |
|-----|------|-------|
| 1 | Freeze scope, inputs, outputs, constraints | Aman Kumar |
| 1–2 | Design doc: architecture, state machine, tool schemas, UI plan | Aman Kumar + all |
| 2–3 | State machine + agent core (`agent.py`) | Aman Kumar |
| 2–3 | Knowledge base entries + TF-IDF ranker (`tools.py`, `knowledge_base.json`) | Nithya R |
| 3–4 | Logging module + config artifacts (`logger.py`) | Lalith S |
| 3–5 | Evaluation harness + 10 scenarios + metrics (`evaluation.py`) | D Tejesh |

### Week 2 — Make It Reviewable

| Day | Task | Owner |
|-----|------|-------|
| 6–9 | Streamlit UI all 4 tabs + run controls (`app.py`) | Deepak B P |
| 8–10 | Evaluation harness finalization + baseline comparison | D Tejesh |
| 9–10 | Integration: wire agent → tools → logger → UI | Surya Prasad |
| 11–12 | Hardening: failure cases, stop override, timeout edge cases | Aman Kumar |
| 12–13 | Final compliance check against PDF mandatory items | Aman Kumar + Surya Prasad |
| 13–14 | Demo preparation, rehearsal, documentation polish | Surya Prasad |

---

## Inter-Member Dependencies

```
Nithya R (tools.py)
    └─► Aman Kumar (agent.py) — agent calls tools via TOOL_REGISTRY
            └─► Lalith S (logger.py) — agent passes RunLog to logger
                    └─► Deepak B P (app.py) — UI reads logs and calls agent
                            └─► D Tejesh (evaluation.py) — eval imports agent + logger
                                    └─► Surya Prasad — integration + demo uses all of the above
```

**Key contracts:**
- Nithya R must keep `TOOL_REGISTRY` stable (names, signatures) before Aman Kumar finalises `TOOL_ALLOWLIST`
- Lalith S must finalise `RunLog` field names in `logger.py` before Deepak B P reads them in `app.py`
- D Tejesh must confirm `expected_id` values match actual `knowledge_base.json` `id` fields (owned by Nithya R)

---

## Guardrails Implementation Summary

| Guardrail | Implementation | Owner |
|-----------|---------------|-------|
| Tool allowlist | `TOOL_ALLOWLIST` set in `KBQueryAgent` | Aman Kumar |
| Max steps per run | `_step_count > max_steps` → `RuntimeError` | Aman Kumar |
| Timeout on tool calls | `future.result(timeout=tool_timeout)` via `ThreadPoolExecutor` | Aman Kumar |
| Output validation | Pydantic `SearchOutput.model_dump()` on every tool return | Nithya R |
| Human override (Stop/Reset) | `stop_requested` session flag + sidebar buttons | Deepak B P |
| Per-run config artifact | `<run_id>.config.json` with seed + parameters + scenario | Lalith S |

---

## File Ownership Summary

| File | Primary Owner | Secondary (reviewer) |
|------|--------------|----------------------|
| `agent.py` | Aman Kumar | Surya Prasad |
| `tools.py` | Nithya R | Aman Kumar |
| `knowledge_base.json` | Nithya R | D Tejesh |
| `app.py` | Deepak B P | Surya Prasad |
| `evaluation.py` | D Tejesh | Aman Kumar |
| `logger.py` | Lalith S | Aman Kumar |
| `config.json` | Aman Kumar | Lalith S |
| `.env.example` | Lalith S | Surya Prasad |
| `requirements.txt` | Lalith S | Surya Prasad |
| `README.md` | Surya Prasad | Aman Kumar |

---

## Demo Day Responsibilities

| Segment | Presenter | Duration |
|---------|-----------|----------|
| Project intro + architecture overview | Aman Kumar | ~1 min |
| Live query demo + state transitions | Deepak B P | ~2 min |
| Evaluation metrics + baseline comparison | D Tejesh | ~1.5 min |
| Reproducibility check | Surya Prasad | ~0.5 min |
| Failure scenario (graceful handling) | Nithya R | ~0.5 min |
| Logging / observability walkthrough | Lalith S | ~0.5 min |
| Q&A | All | ~1 min |

**Total: ~7 minutes**
