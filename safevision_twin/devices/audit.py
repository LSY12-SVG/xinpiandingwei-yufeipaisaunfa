from __future__ import annotations

import json
import os
from threading import Lock
from typing import Dict, List

from .contracts import now_timestamp


class AuditLog:
    def __init__(self, path: str) -> None:
        self.path = path
        self._lock = Lock()

    def append(self, actor: str, role: str, action: str, outcome: str, details: Dict[str, object] | None = None) -> None:
        record = {
            "timestamp": now_timestamp(),
            "actor": actor,
            "role": role,
            "action": action,
            "outcome": outcome,
            "details": details or {},
        }
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with self._lock, open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def recent(self, limit: int = 100) -> List[Dict[str, object]]:
        if not os.path.exists(self.path):
            return []
        with self._lock, open(self.path, "r", encoding="utf-8") as handle:
            lines = handle.readlines()[-max(1, min(limit, 500)) :]
        records = []
        for line in lines:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return records
