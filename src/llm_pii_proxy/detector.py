"""Rule- and validator-backed PII detector with overlap resolution and allowlists."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from llm_pii_proxy.models import EntityMatch, EntityType
from llm_pii_proxy.validators import (
    is_valid_iban,
    is_valid_ipv4,
    is_valid_ipv6,
    is_valid_luhn,
    is_valid_phone,
    is_valid_ssn,
    is_valid_uk_nino,
)

# Priority order: secrets & strongly validated financial/national IDs beat generic numbers.
_PRIORITY = {
    EntityType.API_KEY: 100,
    EntityType.CREDIT_CARD: 90,
    EntityType.IBAN: 90,
    EntityType.SSN: 85,
    EntityType.PASSPORT: 80,
    EntityType.EMAIL: 75,
    EntityType.IPV6: 70,
    EntityType.IPV4: 65,
    EntityType.PHONE: 60,
    EntityType.CUSTOM: 85,
}

_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]+\.[A-Za-z]{2,24}(?![A-Za-z0-9_%+-]|\.[A-Za-z0-9])"
)

_API_KEY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_key", re.compile(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}\b")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("jwt_token", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    ("bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{20,}\b")),
)

_CREDIT_CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")

_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}(?:[ -]?[A-Z0-9]{4}){2,7}(?:[ -]?[A-Z0-9]{1,4})?\b")

_SSN_RE = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")

_PHONE_RE = re.compile(
    r"(?<!\w)(?:"
    r"\+\d{1,3}[\s.-]?(?:\(0\)|\(\d{1,4}\)|\d{1,4})(?:[\s.-]?\d{2,5}){2,4}"
    r"|\(\d{3}\)\s?\d{3}[\s.-]\d{4}"
    r"|\b\d{3}[-.]\d{3}[-.]\d{4}\b"
    r"|\b07\d{3}[\s-]?\d{6}\b"
    r"|(?<!\d[\s-])\b0\d{2,4}[\s-]\d{3,4}[\s-]\d{3,4}\b"
    r")(?!\w)"
)

_IPV4_RE = re.compile(r"(?<![A-Za-z0-9.])(?:\d{1,3}\.){3}\d{1,3}(?![A-Za-z0-9]|\.\d)")

_IPV6_RE = re.compile(r"(?<![A-Za-z0-9:])(?:[0-9a-fA-F]{0,4}:){2,7}[0-9a-fA-F]{0,4}(?![A-Za-z0-9:])")

_UK_NINO_RE = re.compile(r"\b[A-CEGHJ-PR-TW-Z]{2}[\s-]?\d{2}[\s-]?\d{2}[\s-]?\d{2}[\s-]?[A-D]\b")

_PASSPORT_CONTEXT_RE = re.compile(
    r"(?i)(?:passport(?:\s+(?:no\.?|number|#))?\s*[:#-]?\s*)([A-Z0-9]{6,12})\b"
)

_VERSION_PREFIX_RE = re.compile(r"(?i)(?:version|ver|v|release|rfc)\s*[:=#-]?\s*$")


@dataclass(frozen=True)
class CustomRule:
    """User-defined regex rule for domain-specific sensitive identifiers."""

    name: str
    pattern: re.Pattern[str]
    entity_type: EntityType = EntityType.CUSTOM
    priority: int = 85

    @classmethod
    def from_regex(
        cls,
        name: str,
        regex: str,
        entity_type: EntityType = EntityType.CUSTOM,
        priority: int = 85,
        flags: int = 0,
    ) -> CustomRule:
        return cls(
            name=name,
            pattern=re.compile(regex, flags),
            entity_type=entity_type,
            priority=priority,
        )


class PIIDetector:
    """Detects validated PII and secrets in text with overlap resolution and allowlists."""

    def __init__(
        self,
        *,
        enabled_types: Iterable[EntityType] | None = None,
        allowlist_values: Iterable[str] | None = None,
        allowlist_domains: Iterable[str] | None = None,
        allowlist_patterns: Iterable[str | re.Pattern[str]] | None = None,
        custom_rules: Iterable[CustomRule] | None = None,
        detect_loopback_ips: bool = False,
    ) -> None:
        self.enabled_types: set[EntityType] = (
            set(enabled_types) if enabled_types is not None else set(EntityType)
        )
        self.allowlist_values: set[str] = {v.lower() for v in (allowlist_values or ())}
        self.allowlist_domains: set[str] = {
            d.lower().lstrip("@") for d in (allowlist_domains or ())
        }
        self.allowlist_patterns: list[re.Pattern[str]] = [
            p if isinstance(p, re.Pattern) else re.compile(p)
            for p in (allowlist_patterns or ())
        ]
        self.custom_rules: list[CustomRule] = list(custom_rules or ())
        self.detect_loopback_ips = detect_loopback_ips

    def _is_allowlisted(self, entity_type: EntityType, value: str) -> bool:
        lower = value.lower()
        if lower in self.allowlist_values:
            return True
        if entity_type == EntityType.EMAIL and "@" in lower:
            domain = lower.rsplit("@", 1)[1]
            if domain in self.allowlist_domains:
                return True
        for pat in self.allowlist_patterns:
            if pat.fullmatch(value) or pat.search(value):
                return True
        return False

    def detect(self, text: str) -> list[EntityMatch]:
        """Return non-overlapping validated EntityMatch spans ordered by start index."""
        if not text:
            return []

        candidates: list[EntityMatch] = []

        if EntityType.API_KEY in self.enabled_types:
            for rule_name, pat in _API_KEY_PATTERNS:
                for m in pat.finditer(text):
                    val = m.group(0)
                    if not self._is_allowlisted(EntityType.API_KEY, val):
                        candidates.append(
                            EntityMatch(
                                entity_type=EntityType.API_KEY,
                                start=m.start(),
                                end=m.end(),
                                text=val,
                                rule_name=rule_name,
                                priority=_PRIORITY[EntityType.API_KEY],
                                confidence=0.99,
                            )
                        )

        if EntityType.CREDIT_CARD in self.enabled_types:
            for m in _CREDIT_CARD_RE.finditer(text):
                raw = m.group(0).strip(" -")
                if not raw:
                    continue
                start = m.start() + m.group(0).find(raw)
                end = start + len(raw)
                if is_valid_luhn(raw) and not self._is_allowlisted(EntityType.CREDIT_CARD, raw):
                    candidates.append(
                        EntityMatch(
                            entity_type=EntityType.CREDIT_CARD,
                            start=start,
                            end=end,
                            text=raw,
                            rule_name="luhn_card",
                            priority=_PRIORITY[EntityType.CREDIT_CARD],
                            confidence=0.98,
                        )
                    )

        if EntityType.IBAN in self.enabled_types:
            for m in _IBAN_RE.finditer(text):
                val = m.group(0).strip()
                if is_valid_iban(val) and not self._is_allowlisted(EntityType.IBAN, val):
                    candidates.append(
                        EntityMatch(
                            entity_type=EntityType.IBAN,
                            start=m.start(),
                            end=m.start() + len(val),
                            text=val,
                            rule_name="iso13616_iban",
                            priority=_PRIORITY[EntityType.IBAN],
                            confidence=0.99,
                        )
                    )

        if EntityType.SSN in self.enabled_types:
            for m in _SSN_RE.finditer(text):
                val = m.group(0)
                if is_valid_ssn(val) and not self._is_allowlisted(EntityType.SSN, val):
                    candidates.append(
                        EntityMatch(
                            entity_type=EntityType.SSN,
                            start=m.start(),
                            end=m.end(),
                            text=val,
                            rule_name="us_ssn",
                            priority=_PRIORITY[EntityType.SSN],
                            confidence=0.95,
                        )
                    )

        if EntityType.EMAIL in self.enabled_types:
            for m in _EMAIL_RE.finditer(text):
                val = m.group(0)
                if not self._is_allowlisted(EntityType.EMAIL, val):
                    candidates.append(
                        EntityMatch(
                            entity_type=EntityType.EMAIL,
                            start=m.start(),
                            end=m.end(),
                            text=val,
                            rule_name="email",
                            priority=_PRIORITY[EntityType.EMAIL],
                            confidence=0.97,
                        )
                    )

        if EntityType.PASSPORT in self.enabled_types:
            for m in _UK_NINO_RE.finditer(text):
                val = m.group(0)
                if is_valid_uk_nino(val) and not self._is_allowlisted(EntityType.PASSPORT, val):
                    candidates.append(
                        EntityMatch(
                            entity_type=EntityType.PASSPORT,
                            start=m.start(),
                            end=m.end(),
                            text=val,
                            rule_name="uk_nino",
                            priority=_PRIORITY[EntityType.PASSPORT],
                            confidence=0.95,
                        )
                    )
            for m in _PASSPORT_CONTEXT_RE.finditer(text):
                val = m.group(1)
                if any(ch.isdigit() for ch in val) and not self._is_allowlisted(
                    EntityType.PASSPORT, val
                ):
                    candidates.append(
                        EntityMatch(
                            entity_type=EntityType.PASSPORT,
                            start=m.start(1),
                            end=m.end(1),
                            text=val,
                            rule_name="passport_number",
                            priority=_PRIORITY[EntityType.PASSPORT],
                            confidence=0.92,
                        )
                    )

        if EntityType.IPV6 in self.enabled_types:
            for m in _IPV6_RE.finditer(text):
                val = m.group(0)
                if is_valid_ipv6(val, allow_loopback=self.detect_loopback_ips) and not (
                    self._is_allowlisted(EntityType.IPV6, val)
                ):
                    candidates.append(
                        EntityMatch(
                            entity_type=EntityType.IPV6,
                            start=m.start(),
                            end=m.end(),
                            text=val,
                            rule_name="ipv6",
                            priority=_PRIORITY[EntityType.IPV6],
                            confidence=0.94,
                        )
                    )

        if EntityType.IPV4 in self.enabled_types:
            for m in _IPV4_RE.finditer(text):
                val = m.group(0)
                prefix = text[max(0, m.start() - 16) : m.start()]
                if _VERSION_PREFIX_RE.search(prefix):
                    continue
                if is_valid_ipv4(val, allow_loopback=self.detect_loopback_ips) and not (
                    self._is_allowlisted(EntityType.IPV4, val)
                ):
                    candidates.append(
                        EntityMatch(
                            entity_type=EntityType.IPV4,
                            start=m.start(),
                            end=m.end(),
                            text=val,
                            rule_name="ipv4",
                            priority=_PRIORITY[EntityType.IPV4],
                            confidence=0.93,
                        )
                    )

        if EntityType.PHONE in self.enabled_types:
            for m in _PHONE_RE.finditer(text):
                val = m.group(0).strip()
                if is_valid_phone(val) and not self._is_allowlisted(EntityType.PHONE, val):
                    candidates.append(
                        EntityMatch(
                            entity_type=EntityType.PHONE,
                            start=m.start(),
                            end=m.start() + len(val),
                            text=val,
                            rule_name="phone",
                            priority=_PRIORITY[EntityType.PHONE],
                            confidence=0.90,
                        )
                    )

        for rule in self.custom_rules:
            if rule.entity_type not in self.enabled_types:
                continue
            for m in rule.pattern.finditer(text):
                val = m.group(0)
                if val and not self._is_allowlisted(rule.entity_type, val):
                    candidates.append(
                        EntityMatch(
                            entity_type=rule.entity_type,
                            start=m.start(),
                            end=m.end(),
                            text=val,
                            rule_name=rule.name,
                            priority=rule.priority,
                            confidence=0.95,
                        )
                    )

        return self._resolve_overlaps(candidates)

    @staticmethod
    def _resolve_overlaps(candidates: list[EntityMatch]) -> list[EntityMatch]:
        """Resolve overlapping spans: higher priority wins, then longest span, then earliest start."""
        if not candidates:
            return []
        ranked = sorted(candidates, key=lambda m: (-m.priority, -m.length, m.start))
        selected: list[EntityMatch] = []
        for cand in ranked:
            overlaps = any(
                not (cand.end <= existing.start or cand.start >= existing.end)
                for existing in selected
            )
            if not overlaps:
                selected.append(cand)
        selected.sort(key=lambda m: m.start)
        return selected
