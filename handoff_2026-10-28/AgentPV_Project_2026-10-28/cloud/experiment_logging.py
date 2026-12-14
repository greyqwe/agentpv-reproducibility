"""Append-only JSONL logging for controlled AgentPV experiments."""
from __future__ import annotations

import json
import os
from pathlib import Path
import threading
from typing import Any, Mapping


class ExperimentLogger:
    _lock = threading.Lock()

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path or os.getenv("AGENT_EXPERIMENT_LOG", "reports/phase1/claim_audit_runs.jsonl"))

    def write(self, record: Mapping[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(record), ensure_ascii=False, sort_keys=True, default=str) + "\n")
