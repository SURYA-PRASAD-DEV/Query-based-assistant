"""
State machine and agent logic for the Knowledge Base Query Assistant.

States: IDLE → QUERY_RECEIVED → SEARCHING → RANKING → ANSWER_READY → COMPLETED
                                                                    ↘ NO_RESULT → COMPLETED
On error from any active state → ERROR → COMPLETED
"""

import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from tools import TOOL_REGISTRY, search_knowledge_base


# ── State definitions ─────────────────────────────────────────────────────────

class AgentState(str, Enum):
    IDLE = "IDLE"
    QUERY_RECEIVED = "QUERY_RECEIVED"
    SEARCHING = "SEARCHING"
    RANKING = "RANKING"
    ANSWER_READY = "ANSWER_READY"
    NO_RESULT = "NO_RESULT"
    COMPLETED = "COMPLETED"
    ERROR = "ERROR"


# Valid transitions: current_state → set of allowed next states
TRANSITIONS: dict[AgentState, set[AgentState]] = {
    AgentState.IDLE:           {AgentState.QUERY_RECEIVED},
    AgentState.QUERY_RECEIVED: {AgentState.SEARCHING, AgentState.ERROR},
    AgentState.SEARCHING:      {AgentState.RANKING, AgentState.ERROR},
    AgentState.RANKING:        {AgentState.ANSWER_READY, AgentState.NO_RESULT, AgentState.ERROR},
    AgentState.ANSWER_READY:   {AgentState.COMPLETED},
    AgentState.NO_RESULT:      {AgentState.COMPLETED},
    AgentState.ERROR:          {AgentState.COMPLETED},
    AgentState.COMPLETED:      {AgentState.IDLE},  # reset for next query
}


# ── Event / log models ────────────────────────────────────────────────────────

class StateTransition(BaseModel):
    timestamp: float
    previous_state: str
    event: str
    next_state: str

class ToolCall(BaseModel):
    timestamp: float
    tool_name: str
    input_data: dict
    output_data: Any
    elapsed_ms: float
    success: bool
    error: str | None = None

class RunLog(BaseModel):
    run_id: str
    seed: int
    query: str
    scenario: str
    parameters: dict = Field(default_factory=dict)
    agent_name: str = "KBQueryAgent"
    state_transitions: list[StateTransition] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    messages: list[dict] = Field(default_factory=list)
    final_answer: str | None = None
    metrics: dict = Field(default_factory=dict)
    start_time: float = 0.0
    end_time: float = 0.0


# ── Agent ─────────────────────────────────────────────────────────────────────

class KBQueryAgent:
    """
    Single-agent that queries a JSON knowledge base using TF-IDF ranking.
    Operates via an explicit state machine with full observability.
    """

    TOOL_ALLOWLIST = {"search_knowledge_base", "get_all_categories", "get_entry_by_id"}

    def __init__(
        self,
        kb_path: str = "knowledge_base.json",
        top_k: int = 3,
        similarity_threshold: float = 0.05,
        max_steps: int = 20,
        tool_timeout: float = 10.0,
        seed: int = 42,
    ):
        self.kb_path = kb_path
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        self.max_steps = max_steps
        self.tool_timeout = tool_timeout
        self.seed = seed

        self._state = AgentState.IDLE
        self._step_count = 0
        self._log: RunLog | None = None

    @property
    def state(self) -> AgentState:
        return self._state

    @property
    def run_log(self) -> RunLog | None:
        return self._log

    # ── state helpers ─────────────────────────────────────────────────────

    def _transition(self, next_state: AgentState, event: str) -> None:
        allowed = TRANSITIONS.get(self._state, set())
        if next_state not in allowed:
            raise ValueError(
                f"Invalid transition: {self._state.value} → {next_state.value} "
                f"(event={event}). Allowed: {[s.value for s in allowed]}"
            )
        prev = self._state
        self._state = next_state
        if self._log:
            self._log.state_transitions.append(StateTransition(
                timestamp=time.time(),
                previous_state=prev.value,
                event=event,
                next_state=next_state.value,
            ))

    def _add_message(self, role: str, content: str) -> None:
        if self._log:
            self._log.messages.append({
                "timestamp": time.time(),
                "role": role,
                "content": content,
            })

    def _call_tool(self, tool_name: str, **kwargs) -> Any:
        """Call a tool from the allowlist with timeout and logging."""
        if tool_name not in self.TOOL_ALLOWLIST:
            raise PermissionError(f"Tool '{tool_name}' is not in the allowlist")
        if tool_name not in TOOL_REGISTRY:
            raise KeyError(f"Tool '{tool_name}' not found in registry")

        self._step_count += 1
        if self._step_count > self.max_steps:
            raise RuntimeError(f"Max steps ({self.max_steps}) exceeded")

        fn = TOOL_REGISTRY[tool_name]["function"]
        start = time.perf_counter()
        error_msg = None
        success = True
        result = None

        try:
            # Enforce hard timeout on tool execution as a required guardrail.
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(fn, **kwargs)
                result = future.result(timeout=self.tool_timeout)
        except FuturesTimeoutError as e:
            success = False
            error_msg = f"Tool '{tool_name}' timed out after {self.tool_timeout}s"
            raise TimeoutError(error_msg) from e
        except Exception as e:
            success = False
            error_msg = str(e)
            raise
        finally:
            elapsed = (time.perf_counter() - start) * 1000
            if self._log:
                self._log.tool_calls.append(ToolCall(
                    timestamp=time.time(),
                    tool_name=tool_name,
                    input_data=kwargs,
                    output_data=result if success else None,
                    elapsed_ms=round(elapsed, 2),
                    success=success,
                    error=error_msg,
                ))
        return result

    # ── main run ──────────────────────────────────────────────────────────

    def run(self, query: str, should_stop=None) -> RunLog:
        """Execute a full query run through the state machine."""
        # Reset
        self._state = AgentState.IDLE
        self._step_count = 0
        self._log = RunLog(
            run_id=str(uuid.uuid4()),
            seed=self.seed,
            query=query,
            scenario=query,
            parameters={
                "top_k": self.top_k,
                "similarity_threshold": self.similarity_threshold,
                "max_steps": self.max_steps,
                "tool_timeout": self.tool_timeout,
            },
            start_time=time.time(),
        )

        def _is_stopped() -> bool:
            return bool(should_stop()) if callable(should_stop) else False

        try:
            # IDLE → QUERY_RECEIVED
            self._transition(AgentState.QUERY_RECEIVED, event="user_query")
            self._add_message("user", query)
            self._add_message("agent", f"Received query: '{query}'. Starting search…")

            if _is_stopped():
                raise InterruptedError("Run stopped by human override")

            # QUERY_RECEIVED → SEARCHING
            self._transition(AgentState.SEARCHING, event="begin_search")
            self._add_message("agent", f"Searching knowledge base (top_k={self.top_k})…")

            if _is_stopped():
                raise InterruptedError("Run stopped by human override")

            # Call the search tool
            search_result = self._call_tool(
                "search_knowledge_base",
                query=query,
                top_k=self.top_k,
                threshold=self.similarity_threshold,
                kb_path=self.kb_path,
            )

            if _is_stopped():
                raise InterruptedError("Run stopped by human override")

            # SEARCHING → RANKING
            self._transition(AgentState.RANKING, event="search_completed")
            results = search_result.get("results", [])
            self._add_message(
                "agent",
                f"Search returned {len(results)} candidates. Ranking…",
            )

            if results:
                best = results[0]
                answer = best["answer"]
                score = best["score"]

                # RANKING → ANSWER_READY
                self._transition(AgentState.ANSWER_READY, event="answer_found")
                self._add_message(
                    "agent",
                    f"Best match (score={score:.4f}): {best['question']}"
                )
                self._log.final_answer = answer

                # ANSWER_READY → COMPLETED
                self._transition(AgentState.COMPLETED, event="answer_delivered")
                self._add_message("agent", f"Answer: {answer}")
            else:
                # RANKING → NO_RESULT
                self._transition(AgentState.NO_RESULT, event="no_match")
                self._add_message("agent", "No matching entries found in the knowledge base.")
                self._log.final_answer = None

                # NO_RESULT → COMPLETED
                self._transition(AgentState.COMPLETED, event="run_finished")

            # Compute metrics
            self._log.metrics = {
                "total_candidates": search_result.get("total_candidates", 0),
                "results_returned": len(results),
                "top_score": results[0]["score"] if results else 0.0,
                "search_elapsed_ms": search_result.get("elapsed_ms", 0.0),
                "answer_found": bool(results),
            }

        except Exception as e:
            # Transition to ERROR if possible
            try:
                self._transition(AgentState.ERROR, event=f"error: {e}")
            except ValueError:
                # Cannot transition; force state
                self._state = AgentState.ERROR
                if self._log:
                    self._log.state_transitions.append(StateTransition(
                        timestamp=time.time(),
                        previous_state=self._state.value,
                        event=f"forced_error: {e}",
                        next_state=AgentState.ERROR.value,
                    ))
            self._add_message("agent", f"Error: {e}")
            self._log.final_answer = None
            try:
                self._transition(AgentState.COMPLETED, event="error_resolved")
            except ValueError:
                self._state = AgentState.COMPLETED

        self._log.end_time = time.time()

        # Reset to IDLE for next query
        self._state = AgentState.IDLE

        return self._log
