"""Tests for checksum and structural PII validators."""

import pytest

from llm_pii_proxy.validators import (
    is_valid_iban,
    is_valid_ipv4,
    is_valid_ipv6,
    is_valid_luhn,
    is_valid_phone,
    is_valid_ssn,
    is_valid_uk_nino,
)


@pytest.mark.parametrize(
    "card",
    [
        "4532 0151 1283 0366",
        "4532-0151-1283-0366",
        "4532015112830366",
        "5425 2334 3010 9903",
        "3782 822463 10005",
        "6011 1111 1111 1117",
        "4111111111111111",
        "5500 0000 0000 0004",
        "3400 000000 00009",
        "3530 1113 3330 0000",
    ],
)
def test_luhn_valid_cards(card: str) -> None:
    assert is_valid_luhn(card) is True


@pytest.mark.parametrize(
    "card",
    [
        "4532 0151 1283 0367",
        "4111111111111112",
        "0000 0000 0000 0000",
        "1111 1111 1111 1111",
        "9999 9999 9999 9999",
        "123456789012",
        "453201511283036612345",
        "not-a-card-number",
        "",
    ],
)
def test_luhn_invalid_cards(card: str) -> None:
    assert is_valid_luhn(card) is False


@pytest.mark.parametrize(
    "iban",
    [
        "GB82 WEST 1234 5698 7654 32",
        "GB82WEST12345698765432",
        "DE89 3704 0044 0532 0130 00",
        "FR76 3000 6000 0112 3456 7890 189",
        "NL91 ABNA 0417 1643 00",
        "ES91 2100 0418 4502 0005 1332",
        "IT60 X054 2811 1010 0000 0123 456",
        "IE29 AIBK 9311 5212 3456 78",
        "BE68 5390 0754 7034",
        "AT61 1904 3002 3457 3201",
        "CH93 0076 2011 6238 5295 7",
        "SE45 5000 0000 0583 9825 7466",
    ],
)
def test_iban_valid(iban: str) -> None:
    assert is_valid_iban(iban) is True


@pytest.mark.parametrize(
    "iban",
    [
        "GB83 WEST 1234 5698 7654 32",
        "DE89 3704 0044 0532 0130 01",
        "GB82 WEST 1234 5698 7654",
        "FR76 3000 6000 0112 3456 7890 188",
        "US82 WEST 1234 5698 7654 32",
        "12345678901234567890",
        "GB82",
        "GB82-WEST-1234-5698-7654-33",
    ],
)
def test_iban_invalid(iban: str) -> None:
    assert is_valid_iban(iban) is False


@pytest.mark.parametrize(
    "ssn",
    ["123-45-6789", "234-56-7890", "899-99-9999", "001-01-0001", "555-12-3456", "700-11-2222"],
)
def test_ssn_valid(ssn: str) -> None:
    assert is_valid_ssn(ssn) is True


@pytest.mark.parametrize(
    "ssn",
    [
        "000-45-6789",
        "666-45-6789",
        "900-45-6789",
        "999-45-6789",
        "123-00-6789",
        "123-45-0000",
        "123-45-678",
        "1234-56-7890",
    ],
)
def test_ssn_invalid(ssn: str) -> None:
    assert is_valid_ssn(ssn) is False


@pytest.mark.parametrize("nino", ["AB123456C", "AB 12 34 56 C", "JH123456A", "CE998877D", "AA000000B"])
def test_uk_nino_valid(nino: str) -> None:
    assert is_valid_uk_nino(nino) is True


@pytest.mark.parametrize(
    "nino",
    [
        "BG123456C",
        "GB123456C",
        "NK123456C",
        "KN123456C",
        "TN123456C",
        "NT123456C",
        "ZZ123456C",
        "DA123456C",
        "FA123456C",
        "IA123456C",
        "QA123456C",
        "UA123456C",
        "VA123456C",
        "AO123456C",
        "AB123456E",
    ],
)
def test_uk_nino_invalid(nino: str) -> None:
    assert is_valid_uk_nino(nino) is False


@pytest.mark.parametrize(
    "phone",
    [
        "+1 (415) 555-0199",
        "(415) 555-0199",
        "415-555-0199",
        "+44 7700 900123",
        "07700 900123",
        "+49 30 901820",
        "+33 1 42 68 53 00",
        "+31 20 794 0800",
    ],
)
def test_phone_valid(phone: str) -> None:
    assert is_valid_phone(phone) is True


@pytest.mark.parametrize(
    "phone",
    [
        "2026-12-18",
        "1999.01.05",
        "0000000000",
        "111-111-1111",
        "0123456789",
        "1234567890",
        "9876543210",
        "12345",
        "123456789012345678",
    ],
)
def test_phone_invalid(phone: str) -> None:
    assert is_valid_phone(phone) is False


@pytest.mark.parametrize("ip", ["192.168.1.42", "10.0.0.5", "203.0.113.19", "8.8.8.8", "172.16.0.1"])
def test_ipv4_valid(ip: str) -> None:
    assert is_valid_ipv4(ip) is True


@pytest.mark.parametrize("ip", ["127.0.0.1", "0.0.0.0", "999.1.2.3", "1.2.3", "256.0.0.1"])
def test_ipv4_invalid_or_loopback(ip: str) -> None:
    assert is_valid_ipv4(ip) is False


def test_ipv4_allow_loopback_flag() -> None:
    assert is_valid_ipv4("127.0.0.1", allow_loopback=True) is True


@pytest.mark.parametrize(
    "ip",
    [
        "2001:0db8:85a3:0000:0000:8a2e:0370:7334",
        "2001:db8::1",
        "fe80::1ff:fe23:4567:890a",
        "2606:4700:4700::1111",
    ],
)
def test_ipv6_valid(ip: str) -> None:
    assert is_valid_ipv6(ip) is True


@pytest.mark.parametrize("ip", ["::1", "::", "not-ipv6", "2001:db8:::1", "192.168.1.1"])
def test_ipv6_invalid_or_loopback(ip: str) -> None:
    assert is_valid_ipv6(ip) is False
