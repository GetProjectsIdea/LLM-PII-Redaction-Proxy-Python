"""Tests for PIIDetector rules, overlap resolution, allowlists, and custom rules."""

import pytest

from llm_pii_proxy.detector import CustomRule, PIIDetector
from llm_pii_proxy.models import EntityType


@pytest.mark.parametrize(
    ("text", "expected_type", "expected_value"),
    [
        ("Contact alice.smith@example.com today.", EntityType.EMAIL, "alice.smith@example.com"),
        ("Send copy to billing+eu@acme-corp.co.uk!", EntityType.EMAIL, "billing+eu@acme-corp.co.uk"),
        ("User ops_01@sub.domain.org logged in.", EntityType.EMAIL, "ops_01@sub.domain.org"),
        ("Call +1 (415) 555-0199 asap.", EntityType.PHONE, "+1 (415) 555-0199"),
        ("US phone 415-555-0199.", EntityType.PHONE, "415-555-0199"),
        ("UK mobile: +44 7700 900123.", EntityType.PHONE, "+44 7700 900123"),
        ("Local UK: 07700 900123.", EntityType.PHONE, "07700 900123"),
        ("EU office: +49 30 901820.", EntityType.PHONE, "+49 30 901820"),
        ("French line: +33 1 42 68 53 00.", EntityType.PHONE, "+33 1 42 68 53 00"),
        ("SSN on file: 123-45-6789.", EntityType.SSN, "123-45-6789"),
        ("Card 4532 0151 1283 0366 charged.", EntityType.CREDIT_CARD, "4532 0151 1283 0366"),
        ("Amex 3782 822463 10005 charged.", EntityType.CREDIT_CARD, "3782 822463 10005"),
        (
            "IBAN GB82 WEST 1234 5698 7654 32 verified.",
            EntityType.IBAN,
            "GB82 WEST 1234 5698 7654 32",
        ),
        ("German IBAN DE89 3704 0044 0532 0130 00.", EntityType.IBAN, "DE89 3704 0044 0532 0130 00"),
        (
            "French IBAN FR76 3000 6000 0112 3456 7890 189.",
            EntityType.IBAN,
            "FR76 3000 6000 0112 3456 7890 189",
        ),
        ("Client IP 203.0.113.42 connected.", EntityType.IPV4, "203.0.113.42"),
        ("Private IP 10.24.8.15.", EntityType.IPV4, "10.24.8.15"),
        (
            "IPv6 source 2001:0db8:85a3:0000:0000:8a2e:0370:7334.",
            EntityType.IPV6,
            "2001:0db8:85a3:0000:0000:8a2e:0370:7334",
        ),
        ("Short IPv6 2001:db8::1.", EntityType.IPV6, "2001:db8::1"),
        (
            "Key sk-proj-999988887777666655554444 leaked.",
            EntityType.API_KEY,
            "sk-proj-999988887777666655554444",
        ),
        (
            "Legacy key sk-1234567890abcdefghij1234.",
            EntityType.API_KEY,
            "sk-1234567890abcdefghij1234",
        ),
        ("AWS key AKIAIOSFODNN7EXAMPLE in env.", EntityType.API_KEY, "AKIAIOSFODNN7EXAMPLE"),
        (
            "GH token ghp_1234567890abcdefghij1234567890.",
            EntityType.API_KEY,
            "ghp_1234567890abcdefghij1234567890",
        ),
        (
            "PAT github_pat_11AAAAAA0123456789_abcdefghijklmnop.",
            EntityType.API_KEY,
            "github_pat_11AAAAAA0123456789_abcdefghijklmnop",
        ),
        (
            "Auth: Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NSJ9.signature123456",
            EntityType.API_KEY,
            "Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NSJ9.signature123456",
        ),
        ("UK NINO AB123456C submitted.", EntityType.PASSPORT, "AB123456C"),
        ("Passport number: P88442211 confirmed.", EntityType.PASSPORT, "P88442211"),
    ],
)
def test_detect_each_entity_type(text: str, expected_type: EntityType, expected_value: str) -> None:
    det = PIIDetector()
    matches = det.detect(text)
    assert any(m.entity_type == expected_type and m.text == expected_value for m in matches), matches


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Release version 1.2.3.4 deployed on 2026-12-18.",
        "v2.4.1.0 is the latest release.",
        "Loopback 127.0.0.1 and ::1 are local only.",
        "Unspecified 0.0.0.0 and :: are ignored.",
        "Invalid card 4532 0151 1283 0367 should not match.",
        "Invalid IBAN GB83 WEST 1234 5698 7654 32 fails mod-97.",
        "Invalid SSN 666-12-3456 and 000-12-3456 are ignored.",
        "Order ID 0123456789 is a keyboard sequence, not a phone.",
        "Normal prose with [brackets] and numbers 42 and 1000.",
    ],
)
def test_false_positive_negatives(text: str) -> None:
    det = PIIDetector()
    assert det.detect(text) == []


def test_allowlist_domains_and_values() -> None:
    det = PIIDetector(
        allowlist_domains=["example.com", "test.local"],
        allowlist_values=["203.0.113.1"],
    )
    text = (
        "Safe: support@example.com, dev@test.local, 203.0.113.1. "
        "Sensitive: real@company.io, 198.51.100.9."
    )
    matches = det.detect(text)
    assert [(m.entity_type, m.text) for m in matches] == [
        (EntityType.EMAIL, "real@company.io"),
        (EntityType.IPV4, "198.51.100.9"),
    ]


def test_allowlist_regex_pattern() -> None:
    det = PIIDetector(allowlist_patterns=[r"^noreply@.*"])
    matches = det.detect("noreply@acme.io and ceo@acme.io")
    assert [m.text for m in matches] == ["ceo@acme.io"]


def test_custom_regex_rule() -> None:
    rule = CustomRule.from_regex("employee_id", r"\bEMP-\d{6}\b", EntityType.CUSTOM, priority=95)
    det = PIIDetector(custom_rules=[rule])
    matches = det.detect("Assigned ticket to EMP-482910 (alice@corp.io).")
    assert [(m.entity_type, m.text, m.rule_name) for m in matches] == [
        (EntityType.CUSTOM, "EMP-482910", "employee_id"),
        (EntityType.EMAIL, "alice@corp.io", "email"),
    ]


def test_enabled_types_filter() -> None:
    det = PIIDetector(enabled_types=[EntityType.EMAIL])
    matches = det.detect("alice@corp.io 123-45-6789 4532 0151 1283 0366")
    assert len(matches) == 1
    assert matches[0].entity_type == EntityType.EMAIL


def test_overlap_resolution_prefers_higher_priority_and_longer_span() -> None:
    det = PIIDetector()
    token = "Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcdef1234567890"
    matches = det.detect(f"Header: {token}")
    assert len(matches) == 1
    assert matches[0].entity_type == EntityType.API_KEY
    assert matches[0].text == token


def test_multiple_entities_ordered_by_start_offset() -> None:
    det = PIIDetector()
    text = "Email a@b.co, SSN 123-45-6789, IP 198.51.100.7, card 4532015112830366."
    matches = det.detect(text)
    starts = [m.start for m in matches]
    assert starts == sorted(starts)
    assert [m.entity_type for m in matches] == [
        EntityType.EMAIL,
        EntityType.SSN,
        EntityType.IPV4,
        EntityType.CREDIT_CARD,
    ]
