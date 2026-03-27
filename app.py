"""
Streamlit UI for the Knowledge Base Query Assistant.

Shows: state machine, state transitions, agent messages, tool I/O,
       metrics dashboard, run controls (Start / Reset / Seed).
"""

import json
import sys
import time
from pathlib import Path

import streamlit as st

# ── Ensure project root is on path ──
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent import KBQueryAgent, AgentState, TRANSITIONS
from logger import RunLogger
from evaluation import run_evaluation, test_reproducibility, TEST_SCENARIOS
from tools import TOOL_REGISTRY

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="KB Query Assistant",
    page_icon="🔍",
    layout="wide",
)

# ── Load config ───────────────────────────────────────────────────────────────
CONFIG_PATH = Path(__file__).resolve().parent / "config.json"
if CONFIG_PATH.exists():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
else:
    config = {
        "max_steps_per_run": 20,
        "tool_timeout_seconds": 10,
        "top_k_results": 3,
        "similarity_threshold": 0.05,
        "seed": 42,
        "knowledge_base_path": "knowledge_base.json",
        "log_dir": "logs",
    }

KB_PATH = str(Path(__file__).resolve().parent / config["knowledge_base_path"])
LOG_DIR = str(Path(__file__).resolve().parent / config["log_dir"])

logger = RunLogger(LOG_DIR)

# ── Session state ─────────────────────────────────────────────────────────────
if "run_log" not in st.session_state:
    st.session_state.run_log = None
if "eval_results" not in st.session_state:
    st.session_state.eval_results = None
if "stop_requested" not in st.session_state:
    st.session_state.stop_requested = False

# ── Sidebar: controls ────────────────────────────────────────────────────────
st.sidebar.title("⚙️ Run Controls")

seed = st.sidebar.number_input("Seed", min_value=0, max_value=999999, value=config["seed"])
top_k = st.sidebar.slider("Top K Results", 1, 10, config["top_k_results"])
threshold = st.sidebar.slider("Similarity Threshold", 0.0, 1.0, config["similarity_threshold"], 0.01)

st.sidebar.markdown("---")
if st.sidebar.button("🗑️ Reset Session"):
    st.session_state.run_log = None
    st.session_state.eval_results = None
    st.session_state.stop_requested = False
    st.rerun()

if st.sidebar.button("⏹️ Stop Run"):
    st.session_state.stop_requested = True
    st.sidebar.warning("Stop requested. Reset to clear override.")

if st.sidebar.button("🧹 Clear All Logs"):
    logger.clear_logs()
    st.sidebar.success("Logs cleared.")

st.sidebar.markdown("---")
st.sidebar.subheader("Tool Allowlist")
for name, info in TOOL_REGISTRY.items():
    st.sidebar.write(f"• **{name}**: {info['description']}")

# ── Main title ────────────────────────────────────────────────────────────────
st.title("🔍 Knowledge Base Query Assistant")
st.caption("Single-agent + TF-IDF ranking tool — structured answer retrieval from a JSON knowledge base")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_query, tab_eval, tab_arch, tab_logs = st.tabs([
    "💬 Query", "📊 Evaluation", "🏗️ Architecture", "📜 Run Logs"
])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1: Query
# ═══════════════════════════════════════════════════════════════════════════════
with tab_query:
    col_input, col_state = st.columns([2, 1])

    with col_input:
        query = st.text_input("Enter your query:", placeholder="e.g., What is machine learning?")
        run_btn = st.button(
            "▶️ Run Query",
            type="primary",
            disabled=(not query) or st.session_state.stop_requested,
        )
        if st.session_state.stop_requested:
            st.info("Run is stopped by human override. Click Reset Session to resume.")

    with col_state:
        active_agent = (
            st.session_state.run_log.agent_name
            if st.session_state.run_log
            else "KBQueryAgent"
        )
        st.subheader("🤖 Active Agent")
        st.info(active_agent)

        st.subheader("State Machine")
        states = [s.value for s in AgentState]
        current = st.session_state.run_log.state_transitions[-1].next_state if (
            st.session_state.run_log and st.session_state.run_log.state_transitions
        ) else "IDLE"

        for s in states:
            if s == current:
                st.markdown(f"🟢 **{s}** ← current")
            else:
                st.markdown(f"⚪ {s}")

    if run_btn and query:
        st.session_state.stop_requested = False
        agent = KBQueryAgent(
            kb_path=KB_PATH,
            top_k=top_k,
            similarity_threshold=threshold,
            seed=seed,
            max_steps=config["max_steps_per_run"],
            tool_timeout=config["tool_timeout_seconds"],
        )

        with st.spinner("Agent running…"):
            run_log = agent.run(query, should_stop=lambda: st.session_state.stop_requested)
            logger.save_run(run_log)
            st.session_state.run_log = run_log

        st.rerun()

    # ── Display results ───────────────────────────────────────────────────
    if st.session_state.run_log:
        log = st.session_state.run_log
        st.markdown("---")

        # Answer
        st.subheader("📝 Answer")
        if log.final_answer:
            st.success(log.final_answer)
        else:
            st.warning("No matching answer found.")

        # State transitions
        st.subheader("🔄 State Transitions")
        for t in log.state_transitions:
            st.write(f"`{t.previous_state}` → **{t.event}** → `{t.next_state}`")

        # Agent messages / transcript
        st.subheader("💬 Agent Transcript")
        for msg in log.messages:
            role = msg["role"]
            content = msg["content"]
            if role == "user":
                st.chat_message("user").write(content)
            else:
                st.chat_message("assistant").write(content)

        # Tool calls
        st.subheader("🔧 Tool Calls")
        for tc in log.tool_calls:
            with st.expander(f"{tc.tool_name} ({'✅' if tc.success else '❌'}) — {tc.elapsed_ms:.1f}ms"):
                st.json({"input": tc.input_data})
                if tc.success:
                    st.json({"output": tc.output_data})
                else:
                    st.error(tc.error)

        # Run metrics
        st.subheader("📊 Run Metrics")
        m = log.metrics
        cols = st.columns(4)
        cols[0].metric("Results Found", m.get("results_returned", 0))
        cols[1].metric("Top Score", f"{m.get('top_score', 0):.4f}")
        cols[2].metric("Search Time", f"{m.get('search_elapsed_ms', 0):.1f}ms")
        cols[3].metric("Answer Found", "Yes" if m.get("answer_found") else "No")

        st.caption(f"Run ID: {log.run_id} | Seed: {log.seed} | Active Agent: {log.agent_name}")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2: Evaluation
# ═══════════════════════════════════════════════════════════════════════════════
with tab_eval:
    st.subheader("📊 Evaluation Harness")
    st.write(f"**{len(TEST_SCENARIOS)} test scenarios** — Agent (TF-IDF) vs Baseline (Random)")

    col1, col2 = st.columns(2)
    with col1:
        eval_seed = st.number_input("Evaluation Seed", min_value=0, value=seed, key="eval_seed")
    with col2:
        eval_top_k = st.slider("Eval Top-K", 1, 10, top_k, key="eval_top_k")

    if st.button("▶️ Run Evaluation", type="primary"):
        with st.spinner("Running evaluation harness…"):
            results = run_evaluation(kb_path=KB_PATH, top_k=eval_top_k, seed=eval_seed)
            st.session_state.eval_results = results

    if st.session_state.eval_results:
        res = st.session_state.eval_results

        st.markdown("---")

        # Aggregate comparison
        st.subheader("Aggregate Metrics Comparison")
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**🤖 Agent (TF-IDF)**")
            for k, v in res["agent"]["aggregate"].items():
                st.metric(k.replace("_", " ").title(), f"{v:.4f}")
        with col_b:
            st.markdown("**🎲 Baseline (Random)**")
            for k, v in res["baseline"]["aggregate"].items():
                st.metric(k.replace("_", " ").title(), f"{v:.4f}")

        # Per-scenario
        st.subheader("Per-Scenario Results")
        for i, scenario in enumerate(res["agent"]["per_scenario"]):
            base = res["baseline"]["per_scenario"][i]
            with st.expander(f"{scenario['scenario_id']}: {scenario['query']}"):
                c1, c2 = st.columns(2)
                c1.markdown("**Agent**")
                c1.write(f"Retrieved: {scenario['retrieved_ids']}")
                c1.write(f"P@K: {scenario['precision_at_k']:.4f}")
                c1.write(f"RR: {scenario['reciprocal_rank']:.4f}")
                c1.write(f"Acc: {scenario['retrieval_accuracy']:.1f}")

                c2.markdown("**Baseline**")
                c2.write(f"Retrieved: {base['retrieved_ids']}")
                c2.write(f"P@K: {base['precision_at_k']:.4f}")
                c2.write(f"RR: {base['reciprocal_rank']:.4f}")
                c2.write(f"Acc: {base['retrieval_accuracy']:.1f}")

        # Reproducibility
        st.markdown("---")
        st.subheader("🔁 Reproducibility Test")
        if st.button("Run Reproducibility Check"):
            repro = test_reproducibility(kb_path=KB_PATH, seed=eval_seed)
            if repro["reproducible"] and repro["answers_match"]:
                st.success(f"✅ Same seed ({repro['seed']}) → identical outputs")
            else:
                st.error("❌ Outputs differ — check determinism")
            st.json(repro)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3: Architecture
# ═══════════════════════════════════════════════════════════════════════════════
with tab_arch:
    st.subheader("🏗️ Architecture Diagram")

    st.markdown("""
    ```
    ┌─────────────────────────────────────────────────────────┐
    │                    Streamlit UI                          │
    │  ┌─────────┐  ┌───────────┐  ┌──────────┐  ┌────────┐ │
    │  │  Query   │  │  State    │  │  Tool    │  │Metrics │ │
    │  │  Input   │  │  Display  │  │  I/O Log │  │Dashboard│ │
    │  └────┬────┘  └───────────┘  └──────────┘  └────────┘ │
    └───────┼─────────────────────────────────────────────────┘
            │
            ▼
    ┌───────────────────────────────┐
    │       KBQueryAgent            │
    │  ┌─────────────────────────┐  │
    │  │     State Machine       │  │
    │  │  IDLE → QUERY_RECEIVED  │  │
    │  │  → SEARCHING → RANKING  │  │
    │  │  → ANSWER_READY/NO_RES  │  │
    │  │  → COMPLETED            │  │
    │  └────────────┬────────────┘  │
    │               │               │
    │  ┌────────────▼────────────┐  │
    │  │   Tool Orchestration    │  │
    │  │  - Allowlist check      │  │
    │  │  - Timeout enforcement  │  │
    │  │  - I/O logging          │  │
    │  └────────────┬────────────┘  │
    └───────────────┼───────────────┘
                    │
                    ▼
    ┌───────────────────────────────┐
    │      JSON Search Tool         │
    │  ┌─────────────────────────┐  │
    │  │   TF-IDF Ranker         │  │
    │  │  - Tokenization         │  │
    │  │  - IDF computation      │  │
    │  │  - Cosine similarity    │  │
    │  └────────────┬────────────┘  │
    │               │               │
    │  ┌────────────▼────────────┐  │
    │  │  knowledge_base.json    │  │
    │  │  (30 entries)           │  │
    │  └─────────────────────────┘  │
    └───────────────────────────────┘
                    │
                    ▼
    ┌───────────────────────────────┐
    │    RunLogger (Observability)  │
    │  - Run ID tracking            │
    │  - JSONL log storage          │
    │  - State transition logs      │
    │  - Tool I/O logs              │
    └───────────────────────────────┘
    ```
    """)

    st.subheader("State Machine Diagram")
    st.markdown("""
    ```
    ┌──────┐    user_query    ┌────────────────┐
    │ IDLE │ ───────────────► │ QUERY_RECEIVED │
    └──────┘                  └───────┬────────┘
       ▲                              │ begin_search
       │                              ▼
       │                      ┌──────────────┐
       │                      │  SEARCHING   │
       │                      └──────┬───────┘
       │                             │ search_completed
       │                             ▼
       │                      ┌──────────────┐
       │                      │   RANKING    │
       │                      └──┬───────┬───┘
       │              answer_found│       │no_match
       │                         ▼       ▼
       │              ┌──────────────┐ ┌───────────┐
       │              │ ANSWER_READY │ │ NO_RESULT │
       │              └──────┬───────┘ └─────┬─────┘
       │                     │               │
       │                     ▼               ▼
       │              ┌─────────────────────────┐
       └──────────────│       COMPLETED         │
                      └─────────────────────────┘

       * Any active state can transition to ERROR → COMPLETED on exception
    ```
    """)

    st.subheader("Tool Schemas")
    for name, info in TOOL_REGISTRY.items():
        with st.expander(f"🔧 {name}"):
            st.write(info["description"])
            st.json({"input_schema": info["input_schema"], "output_schema": info["output_schema"]})


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4: Run Logs
# ═══════════════════════════════════════════════════════════════════════════════
with tab_logs:
    st.subheader("📜 Previous Runs")
    runs = logger.list_runs()
    if not runs:
        st.info("No runs logged yet. Submit a query to create your first run.")
    else:
        for r in reversed(runs):
            with st.expander(f"Run {r['run_id'][:8]}… | Query: {r['query']} | Score: {r['top_score']:.4f}"):
                full = logger.load_run(r["run_id"])
                if full:
                    st.json(full)
