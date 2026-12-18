"""Checksum and structural validators to keep PII detection precision high."""

from __future__ import annotations

import ipaddress
import re

# ISO 13616 IBAN lengths for major countries (EU, UK, EEA, and common international codes).
IBAN_LENGTHS: dict[str, int] = {
    "AL": 28, "AD": 24, "AT": 20, "AZ": 28, "BH": 22, "BE": 16, "BA": 20,
    "BR": 29, "BG": 22, "CR": 22, "HR": 21, "CY": 28, "CZ": 24, "DK": 18,
    "DO": 28, "EE": 20, "FO": 18, "FI": 18, "FR": 27, "GE": 22, "DE": 22,
    "GI": 23, "GR": 27, "GL": 18, "GT": 28, "HU": 28, "IS": 26, "IE": 22,
    "IL": 23, "IT": 27, "JO": 30, "KZ": 20, "XK": 20, "KW": 30, "LV": 21,
    "LB": 28, "LI": 21, "LT": 20, "LU": 20, "MT": 31, "MR": 27, "MU": 30,
    "MC": 27, "MD": 24, "ME": 22, "NL": 18, "MK": 19, "NO": 15, "PK": 24,
    "PS": 29, "PL": 28, "PT": 25, "QA": 29, "RO": 24, "SM": 27, "SA": 24,
    "RS": 22, "SK": 24, "SI": 19, "ES": 24, "SE": 24, "CH": 21, "TN": 24,
    "TR": 26, "AE": 23, "GB": 22, "UA": 29, "VA": 22, "VG": 24,
}

# HMRC banned UK National Insurance number prefixes.
BANNED_NINO_PREFIXES = frozenset({"BG", "GB", "NK", "KN", "TN", "NT", "ZZ"})
BANNED_NINO_FIRST = frozenset("DFIQUV")
BANNED_NINO_SECOND = frozenset("DFIOQUV")

_DATE_LIKE_RE = re.compile(r"^(?:19|20)\d{2}[-/.]\d{2}[-/.]\d{2}$")


def digits_only(value: str) -> str:
    return "".join(ch for ch in value if ch.isdigit())


def is_valid_luhn(candidate: str) -> bool:
    """Validate a payment card number with the Luhn checksum (13-19 digits)."""
    digits = digits_only(candidate)
    if not (13 <= len(digits) <= 19):
        return False
    if len(set(digits)) == 1:
        return False

    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def is_valid_iban(candidate: str) -> bool:
    """Validate an IBAN using country length rules and ISO 13616 mod-97."""
    compact = re.sub(r"[\s-]+", "", candidate).upper()
    if len(compact) < 15 or len(compact) > 34:
        return False
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]+", compact):
        return False

    country = compact[:2]
    expected_len = IBAN_LENGTHS.get(country)
    if expected_len is not None and len(compact) != expected_len:
        return False

    rearranged = compact[4:] + compact[:4]
    expanded = "".join(str(ord(ch) - 55) if ch.isalpha() else ch for ch in rearranged)
    remainder = 0
    for ch in expanded:
        remainder = (remainder * 10 + int(ch)) % 97
    return remainder == 1


def is_valid_ssn(candidate: str) -> bool:
    """Validate US SSN format and SSA non-issued number ranges."""
    digits = digits_only(candidate)
    if len(digits) != 9:
        return False
    area = int(digits[:3])
    group = int(digits[3:5])
    serial = int(digits[5:])
    if area == 0 or area == 666 or area >= 900:
        return False
    if group == 0 or serial == 0:
        return False
    return True


def is_valid_uk_nino(candidate: str) -> bool:
    """Validate UK National Insurance number structure and HMRC prefix rules."""
    compact = re.sub(r"[\s-]+", "", candidate).upper()
    if not re.fullmatch(r"[A-Z]{2}\d{6}[A-D]", compact):
        return False
    if compact[:2] in BANNED_NINO_PREFIXES:
        return False
    if compact[0] in BANNED_NINO_FIRST or compact[1] in BANNED_NINO_SECOND:
        return False
    return True


def is_valid_phone(candidate: str) -> bool:
    """Validate phone number candidates while rejecting dates and trivial runs."""
    stripped = candidate.strip()
    if _DATE_LIKE_RE.match(stripped):
        return False
    digits = digits_only(stripped)
    if not (10 <= len(digits) <= 15):
        return False
    if len(set(digits)) == 1:
        return False
    if digits in ("0123456789", "1234567890", "9876543210"):
        return False
    return True


def is_valid_ipv4(candidate: str, *, allow_loopback: bool = False) -> bool:
    """Validate an IPv4 address, optionally skipping loopback/unspecified addresses."""
    try:
        addr = ipaddress.IPv4Address(candidate)
    except ValueError:
        return False
    if not allow_loopback and (addr.is_loopback or addr.is_unspecified):
        return False
    return True


def is_valid_ipv6(candidate: str, *, allow_loopback: bool = False) -> bool:
    """Validate an IPv6 address, optionally skipping loopback/unspecified addresses."""
    if ":" not in candidate:
        return False
    try:
        addr = ipaddress.IPv6Address(candidate)
    except ValueError:
        return False
    if not allow_loopback and (addr.is_loopback or addr.is_unspecified):
        return False
    return True
