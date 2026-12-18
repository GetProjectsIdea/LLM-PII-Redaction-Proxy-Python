"""Structured audit logger that records masked prompts and counts, never raw PII."""

from __future__ import annotations

import json
import threading
from collections import deque
from pathlib import Path
from typing import Any

from llm_pii_proxy.detector import PIIDetector
from llm_pii_proxy.models import AuditEvent


class AuditLogger:
    """Thread-safe JSONL audit logger with in-memory metrics aggregation."""

    def __init__(
        self,
        log_path: str | Path | None = None,
        *,
        max_memory_events: int = 500,
        max_preview_chars: int = 240,
    ) -> None:
        self.log_path = Path(log_path) if log_path else None
        self.max_preview_chars = max_preview_chars
        self._lock = threading.RLock()
        self._events: deque[dict[str, Any]] = deque(maxlen=max_memory_events)
        self._total_requests = 0
        self._total_entities = 0
        self._total_placeholders = 0
        self._total_redacted = 0
        self._latency_sum_ms = 0.0
        self._entity_totals: dict[str, int] = {}

    def truncate_preview(self, masked_text: str) -> str:
        compact = " ".join(masked_text.split())
        if len(compact) <= self.max_preview_chars:
            return compact
        return compact[: self.max_preview_chars - 3] + "..."

    def record(self, event: AuditEvent) -> dict[str, Any]:
        payload = event.to_dict()
        with self._lock:
            self._events.append(payload)
            self._total_requests += 1
            self._total_entities += event.total_entities
            self._total_placeholders += event.placeholder_count
            self._total_redacted += event.redacted_count
            self._latency_sum_ms += event.latency_ms
            for etype, count in event.entity_counts.items():
                self._entity_totals[etype] = self._entity_totals.get(etype, 0) + count

            if self.log_path is not None:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return payload

    def recent_events(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._events)[-limit:]

    def metrics(self) -> dict[str, Any]:
        with self._lock:
            avg_ms = (
                round(self._latency_sum_ms / self._total_requests, 2)
                if self._total_requests
                else 0.0
            )
            return {
                "total_requests": self._total_requests,
                "total_entities_detected": self._total_entities,
                "total_placeholders_issued": self._total_placeholders,
                "total_irreversibly_redacted": self._total_redacted,
                "entities_by_type": dict(self._entity_totals),
                "avg_latency_ms": avg_ms,
            }


def scan_audit_log_for_pii(
    log_path: str | Path,
    detector: PIIDetector | None = None,
) -> list[dict[str, Any]]:
    """Scan a JSONL audit log file and return any raw PII findings (should be empty)."""
    det = detector or PIIDetector()
    findings: list[dict[str, Any]] = []
    path = Path(log_path)
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            matches = det.detect(stripped)
            for m in matches:
                findings.append(
                    {
                        "line": lineno,
                        "entity_type": m.entity_type.value,
                        "rule_name": m.rule_name,
                        "length": m.length,
                    }
                )
    return findings
