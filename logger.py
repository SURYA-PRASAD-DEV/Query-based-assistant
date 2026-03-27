"""
Structured logging and observability for the Knowledge Base Query Assistant.
- Run ID tracking
- JSON Lines log storage
- State transition logging
- Tool I/O logging
"""

import json
import os
import time
from pathlib import Path
from typing import Any

from agent import RunLog


class RunLogger:
    """Persists RunLog entries as JSON Lines files for full observability."""

    def __init__(self, log_dir: str = "logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def save_run(self, run_log: RunLog) -> Path:
        """Save a single run log to a JSONL file and the aggregate file."""
        # Individual run file
        run_file = self.log_dir / f"{run_log.run_id}.json"
        run_file.write_text(
            json.dumps(run_log.model_dump(), indent=2, default=str),
            encoding="utf-8",
        )

        # Per-run config artifact (seed + parameters + scenario) for reproducibility.
        run_config_file = self.log_dir / f"{run_log.run_id}.config.json"
        run_config_file.write_text(
            json.dumps({
                "run_id": run_log.run_id,
                "seed": run_log.seed,
                "scenario": run_log.scenario,
                "parameters": run_log.parameters,
            }, indent=2, default=str),
            encoding="utf-8",
        )

        # Append to aggregate JSONL
        aggregate = self.log_dir / "all_runs.jsonl"
        with open(aggregate, "a", encoding="utf-8") as f:
            f.write(json.dumps(run_log.model_dump(), default=str) + "\n")

        return run_file

    def load_run(self, run_id: str) -> dict | None:
        """Load a specific run log by ID."""
        run_file = self.log_dir / f"{run_id}.json"
        if run_file.exists():
            return json.loads(run_file.read_text(encoding="utf-8"))
        return None

    def list_runs(self) -> list[dict]:
        """List all run summaries (id, query, seed, answer_found, timestamp)."""
        aggregate = self.log_dir / "all_runs.jsonl"
        if not aggregate.exists():
            return []
        runs = []
        for line in aggregate.read_text(encoding="utf-8").strip().split("\n"):
            if not line.strip():
                continue
            data = json.loads(line)
            runs.append({
                "run_id": data["run_id"],
                "query": data["query"],
                "seed": data["seed"],
                "answer_found": data.get("metrics", {}).get("answer_found", False),
                "top_score": data.get("metrics", {}).get("top_score", 0.0),
                "start_time": data.get("start_time", 0),
            })
        return runs

    def clear_logs(self) -> None:
        """Remove all log files."""
        for f in self.log_dir.iterdir():
            if f.is_file():
                f.unlink()
