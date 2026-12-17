"""Append-only JSONL log of every LLM call and SymPy verdict (feeds the README test-case table)."""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

_DEFAULT = Path(__file__).resolve().parent.parent / "logs" / "run.jsonl"
_LOCK = threading.Lock()   # background LLM calls log from other threads


def log_path() -> Path:
    # Read at call time so tests can redirect it with the TUTOR_LOG env var.
    return Path(os.environ.get("TUTOR_LOG", _DEFAULT))


def log_event(event: str, **data) -> None:
    path = log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"ts": datetime.now(timezone.utc).isoformat(), "event": event, **data}
    line = json.dumps(record, default=str, ensure_ascii=False) + "\n"
    with _LOCK, path.open("a", encoding="utf-8") as f:
        f.write(line)
