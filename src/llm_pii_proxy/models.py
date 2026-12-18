"""Core data models and policy definitions for the LLM PII Redaction Proxy."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class EntityType(str, Enum):
    """Supported sensitive entity types."""

    EMAIL = "EMAIL"
    PHONE = "PHONE"
    SSN = "SSN"
    CREDIT_CARD = "CREDIT_CARD"
    IBAN = "IBAN"
    IPV4 = "IPV4"
    IPV6 = "IPV6"
    API_KEY = "API_KEY"
    PASSPORT = "PASSPORT"
    CUSTOM = "CUSTOM"


class PolicyAction(str, Enum):
    """How a detected entity should be handled before leaving the proxy."""

    PLACEHOLDER = "placeholder"  # Reversible session-scoped token, e.g. [EMAIL_1]
    REDACT = "redact"  # Irreversible mask, e.g. [REDACTED_API_KEY]
    ALLOW = "allow"  # Leave unchanged


@dataclass(frozen=True)
class EntityMatch:
    """A single validated PII span detected in text."""

    entity_type: EntityType
    start: int
    end: int
    text: str
    rule_name: str
    priority: int = 50
    confidence: float = 0.95

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass
class PolicyConfig:
    """Per-entity redaction policy configuration."""

    actions: dict[EntityType, PolicyAction] = field(default_factory=dict)
    default_action: PolicyAction = PolicyAction.PLACEHOLDER

    def action_for(self, entity_type: EntityType) -> PolicyAction:
        return self.actions.get(entity_type, self.default_action)

    @classmethod
    def preset(cls, name: str) -> PolicyConfig:
        """Return a named policy preset: balanced, strict, or reversible."""
        key = name.strip().lower()
        if key == "balanced":
            return cls(
                actions={
                    EntityType.API_KEY: PolicyAction.REDACT,
                    EntityType.CREDIT_CARD: PolicyAction.PLACEHOLDER,
                    EntityType.SSN: PolicyAction.PLACEHOLDER,
                    EntityType.IBAN: PolicyAction.PLACEHOLDER,
                    EntityType.EMAIL: PolicyAction.PLACEHOLDER,
                    EntityType.PHONE: PolicyAction.PLACEHOLDER,
                    EntityType.IPV4: PolicyAction.PLACEHOLDER,
                    EntityType.IPV6: PolicyAction.PLACEHOLDER,
                    EntityType.PASSPORT: PolicyAction.PLACEHOLDER,
                    EntityType.CUSTOM: PolicyAction.PLACEHOLDER,
                },
                default_action=PolicyAction.PLACEHOLDER,
            )
        if key == "strict":
            return cls(
                actions={
                    EntityType.API_KEY: PolicyAction.REDACT,
                    EntityType.CREDIT_CARD: PolicyAction.REDACT,
                    EntityType.SSN: PolicyAction.REDACT,
                    EntityType.IBAN: PolicyAction.REDACT,
                    EntityType.PASSPORT: PolicyAction.REDACT,
                    EntityType.EMAIL: PolicyAction.PLACEHOLDER,
                    EntityType.PHONE: PolicyAction.PLACEHOLDER,
                    EntityType.IPV4: PolicyAction.PLACEHOLDER,
                    EntityType.IPV6: PolicyAction.PLACEHOLDER,
                    EntityType.CUSTOM: PolicyAction.PLACEHOLDER,
                },
                default_action=PolicyAction.PLACEHOLDER,
            )
        if key == "reversible":
            return cls(
                actions={et: PolicyAction.PLACEHOLDER for et in EntityType},
                default_action=PolicyAction.PLACEHOLDER,
            )
        raise ValueError(f"Unknown policy preset: {name!r}. Choose balanced, strict, or reversible.")


@dataclass
class AuditEvent:
    """Structured audit log entry that never stores raw PII values."""

    request_id: str
    session_id: str
    endpoint: str
    masked_prompt_preview: str
    entity_counts: dict[str, int]
    total_entities: int
    placeholder_count: int
    redacted_count: int
    stream: bool
    latency_ms: float
    upstream_mode: str
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "request_id": self.request_id,
            "session_id": self.session_id,
            "endpoint": self.endpoint,
            "masked_prompt_preview": self.masked_prompt_preview,
            "entity_counts": self.entity_counts,
            "total_entities": self.total_entities,
            "placeholder_count": self.placeholder_count,
            "redacted_count": self.redacted_count,
            "stream": self.stream,
            "latency_ms": round(self.latency_ms, 2),
            "upstream_mode": self.upstream_mode,
        }
