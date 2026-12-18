"""Tests for PlaceholderVault determinism, policy modes, TTL, and session isolation."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from llm_pii_proxy.detector import PIIDetector
from llm_pii_proxy.models import EntityType, PolicyAction, PolicyConfig
from llm_pii_proxy.vault import PlaceholderVault


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_deterministic_repeated_placeholders() -> None:
    det = PIIDetector()
    vault = PlaceholderVault()
    text = "Email alice@example.com and cc bob@example.com, then reply to alice@example.com."
    res = vault.mask_text(text, "s1", det)
    assert res.masked_text == "Email [EMAIL_1] and cc [EMAIL_2], then reply to [EMAIL_1]."
    assert res.entity_counts == {"EMAIL": 3}
    assert res.placeholder_count == 3
    assert res.redacted_count == 0
    assert vault.restore_text(res.masked_text, "s1") == text


def test_multi_turn_session_consistency() -> None:
    det = PIIDetector()
    vault = PlaceholderVault()
    turn1 = vault.mask_text("My email is alice@example.com.", "chat-1", det)
    turn2 = vault.mask_text("Also send the receipt to alice@example.com and bob@example.com.", "chat-1", det)
    assert turn1.masked_text == "My email is [EMAIL_1]."
    assert turn2.masked_text == "Also send the receipt to [EMAIL_1] and [EMAIL_2]."


def test_session_isolation() -> None:
    det = PIIDetector()
    vault = PlaceholderVault()
    vault.mask_text("Contact alice@example.com", "session-a", det)
    vault.mask_text("Contact bob@example.com", "session-b", det)

    assert vault.restore_text("Hi [EMAIL_1]", "session-a") == "Hi alice@example.com"
    assert vault.restore_text("Hi [EMAIL_1]", "session-b") == "Hi bob@example.com"
    assert vault.restore_text("Hi [EMAIL_1]", "session-c") == "Hi [EMAIL_1]"


def test_ttl_expiration_and_purge() -> None:
    clock = FakeClock(100.0)
    det = PIIDetector()
    vault = PlaceholderVault(ttl_seconds=30.0, clock=clock)

    vault.mask_text("alice@example.com", "s1", det)
    assert vault.active_session_count() == 1
    assert vault.restore_text("[EMAIL_1]", "s1") == "alice@example.com"

    clock.advance(31.0)
    assert vault.restore_text("[EMAIL_1]", "s1") == "[EMAIL_1]"
    assert vault.active_session_count() == 0


def test_max_sessions_eviction() -> None:
    clock = FakeClock(10.0)
    det = PIIDetector()
    vault = PlaceholderVault(ttl_seconds=60.0, max_sessions=2, clock=clock)

    vault.mask_text("a@example.com", "s1", det)
    clock.advance(5.0)
    vault.mask_text("b@example.com", "s2", det)
    clock.advance(5.0)
    vault.mask_text("c@example.com", "s3", det)

    assert vault.active_session_count() == 2
    assert vault.lookup_placeholder("s1", "[EMAIL_1]") is None
    assert vault.lookup_placeholder("s2", "[EMAIL_1]") == "b@example.com"
    assert vault.lookup_placeholder("s3", "[EMAIL_1]") == "c@example.com"


def test_policy_presets() -> None:
    det = PIIDetector()
    text = (
        "Email alice@example.com, SSN 123-45-6789, card 4532 0151 1283 0366, "
        "key sk-proj-999988887777666655554444."
    )

    v_bal = PlaceholderVault()
    r_bal = v_bal.mask_text(text, "s", det, PolicyConfig.preset("balanced"))
    assert "[EMAIL_1]" in r_bal.masked_text
    assert "[SSN_1]" in r_bal.masked_text
    assert "[CREDIT_CARD_1]" in r_bal.masked_text
    assert "[REDACTED_API_KEY]" in r_bal.masked_text
    assert r_bal.redacted_count == 1
    assert r_bal.placeholder_count == 3

    v_strict = PlaceholderVault()
    r_strict = v_strict.mask_text(text, "s", det, PolicyConfig.preset("strict"))
    assert "[EMAIL_1]" in r_strict.masked_text
    assert "[REDACTED_SSN]" in r_strict.masked_text
    assert "[REDACTED_CREDIT_CARD]" in r_strict.masked_text
    assert "[REDACTED_API_KEY]" in r_strict.masked_text
    restored = v_strict.restore_text(r_strict.masked_text, "s")
    assert "alice@example.com" in restored
    assert "123-45-6789" not in restored
    assert "4532 0151 1283 0366" not in restored
    assert "sk-proj-999988887777666655554444" not in restored

    v_rev = PlaceholderVault()
    r_rev = v_rev.mask_text(text, "s", det, PolicyConfig.preset("reversible"))
    assert "[API_KEY_1]" in r_rev.masked_text
    assert v_rev.restore_text(r_rev.masked_text, "s") == text


def test_policy_allow_action() -> None:
    det = PIIDetector()
    vault = PlaceholderVault()
    policy = PolicyConfig(
        actions={EntityType.IPV4: PolicyAction.ALLOW, EntityType.EMAIL: PolicyAction.PLACEHOLDER}
    )
    res = vault.mask_text("Host 198.51.100.4 owned by ops@corp.io", "s1", det, policy)
    assert res.masked_text == "Host 198.51.100.4 owned by [EMAIL_1]"
    assert res.entity_counts == {"EMAIL": 1}


@pytest.mark.parametrize("bad_ttl", [0, -1, -0.5])
def test_invalid_ttl_raises(bad_ttl: float) -> None:
    with pytest.raises(ValueError, match="ttl_seconds"):
        PlaceholderVault(ttl_seconds=bad_ttl)


def test_unknown_policy_preset_raises() -> None:
    with pytest.raises(ValueError, match="Unknown policy preset"):
        PolicyConfig.preset("invalid-mode")


def test_clear_session() -> None:
    det = PIIDetector()
    vault = PlaceholderVault()
    vault.mask_text("alice@example.com", "s1", det)
    assert vault.clear_session("s1") is True
    assert vault.clear_session("s1") is False
    assert vault.restore_text("[EMAIL_1]", "s1") == "[EMAIL_1]"


def test_vault_thread_safety() -> None:
    det = PIIDetector()
    vault = PlaceholderVault()

    def worker(idx: int) -> str:
        sid = f"worker-{idx % 5}"
        res = vault.mask_text(f"user{idx}@example.com", sid, det)
        return vault.restore_text(res.masked_text, sid)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, range(50)))

    assert results == [f"user{i}@example.com" for i in range(50)]
