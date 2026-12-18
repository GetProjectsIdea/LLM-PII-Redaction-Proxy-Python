"""Session-scoped, TTL-bounded reversible placeholder vault."""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from llm_pii_proxy.detector import PIIDetector
from llm_pii_proxy.models import EntityMatch, EntityType, PolicyAction, PolicyConfig

PLACEHOLDER_RE = re.compile(r"\[([A-Z][A-Z0-9_]{1,24}_\d{1,5})\]")


@dataclass
class MaskResult:
    """Outcome of masking a single text string."""

    masked_text: str
    matches: list[EntityMatch]
    entity_counts: dict[str, int]
    placeholder_count: int
    redacted_count: int

    @property
    def total_entities(self) -> int:
        return sum(self.entity_counts.values())


@dataclass
class _SessionState:
    expires_at: float
    raw_to_placeholder: dict[tuple[EntityType, str], str] = field(default_factory=dict)
    placeholder_to_raw: dict[str, str] = field(default_factory=dict)
    type_counters: dict[EntityType, int] = field(default_factory=dict)


class PlaceholderVault:
    """In-memory session-isolated vault for deterministic reversible PII placeholders."""

    def __init__(
        self,
        *,
        ttl_seconds: float = 900.0,
        max_sessions: int = 10_000,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        if max_sessions <= 0:
            raise ValueError("max_sessions must be positive")
        self.ttl_seconds = ttl_seconds
        self.max_sessions = max_sessions
        self._clock = clock or time.monotonic
        self._lock = threading.RLock()
        self._sessions: dict[str, _SessionState] = {}

    def _now(self) -> float:
        return self._clock()

    def purge_expired(self) -> int:
        """Remove all expired sessions and return the number purged."""
        now = self._now()
        with self._lock:
            expired = [sid for sid, st in self._sessions.items() if st.expires_at <= now]
            for sid in expired:
                del self._sessions[sid]
            return len(expired)

    def active_session_count(self) -> int:
        self.purge_expired()
        with self._lock:
            return len(self._sessions)

    def clear_session(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def _get_or_create_session(self, session_id: str) -> _SessionState:
        now = self._now()
        st = self._sessions.get(session_id)
        if st is not None:
            if st.expires_at <= now:
                del self._sessions[session_id]
            else:
                st.expires_at = now + self.ttl_seconds
                return st

        self.purge_expired()
        if len(self._sessions) >= self.max_sessions:
            oldest_sid = min(self._sessions, key=lambda sid: self._sessions[sid].expires_at)
            del self._sessions[oldest_sid]

        st = _SessionState(expires_at=now + self.ttl_seconds)
        self._sessions[session_id] = st
        return st

    def _get_live_session(self, session_id: str) -> _SessionState | None:
        now = self._now()
        st = self._sessions.get(session_id)
        if st is None:
            return None
        if st.expires_at <= now:
            del self._sessions[session_id]
            return None
        return st

    def get_or_assign_placeholder(
        self, session_id: str, entity_type: EntityType, raw_value: str
    ) -> str:
        """Return the deterministic placeholder for (session_id, entity_type, raw_value)."""
        with self._lock:
            st = self._get_or_create_session(session_id)
            key = (entity_type, raw_value)
            existing = st.raw_to_placeholder.get(key)
            if existing is not None:
                return existing

            next_idx = st.type_counters.get(entity_type, 0) + 1
            st.type_counters[entity_type] = next_idx
            token = f"[{entity_type.value}_{next_idx}]"
            st.raw_to_placeholder[key] = token
            st.placeholder_to_raw[token] = raw_value
            return token

    def lookup_placeholder(self, session_id: str, token: str) -> str | None:
        """Look up the raw value for a placeholder token within a single session."""
        with self._lock:
            st = self._get_live_session(session_id)
            if st is None:
                return None
            return st.placeholder_to_raw.get(token)

    def mask_text(
        self,
        text: str,
        session_id: str,
        detector: PIIDetector,
        policy: PolicyConfig | None = None,
    ) -> MaskResult:
        """Detect PII in text and replace spans according to policy."""
        pol = policy or PolicyConfig.preset("balanced")
        matches = detector.detect(text)
        if not matches:
            return MaskResult(
                masked_text=text,
                matches=[],
                entity_counts={},
                placeholder_count=0,
                redacted_count=0,
            )

        out_parts: list[str] = []
        cursor = 0
        counts: dict[str, int] = {}
        placeholder_count = 0
        redacted_count = 0
        applied: list[EntityMatch] = []

        for m in matches:
            action = pol.action_for(m.entity_type)
            if action == PolicyAction.ALLOW:
                continue

            out_parts.append(text[cursor : m.start])
            if action == PolicyAction.PLACEHOLDER:
                replacement = self.get_or_assign_placeholder(session_id, m.entity_type, m.text)
                placeholder_count += 1
            else:
                replacement = f"[REDACTED_{m.entity_type.value}]"
                redacted_count += 1

            out_parts.append(replacement)
            cursor = m.end
            counts[m.entity_type.value] = counts.get(m.entity_type.value, 0) + 1
            applied.append(m)

        out_parts.append(text[cursor:])
        return MaskResult(
            masked_text="".join(out_parts),
            matches=applied,
            entity_counts=counts,
            placeholder_count=placeholder_count,
            redacted_count=redacted_count,
        )

    def restore_text(self, text: str, session_id: str) -> str:
        """Replace known session placeholders in text with their original values."""
        if not text or "[" not in text:
            return text
        with self._lock:
            st = self._get_live_session(session_id)
            if st is None or not st.placeholder_to_raw:
                return text
            mapping = dict(st.placeholder_to_raw)

        def _replace(match: re.Match[str]) -> str:
            token = match.group(0)
            return mapping.get(token, token)

        return PLACEHOLDER_RE.sub(_replace, text)
