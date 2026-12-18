"""Tests for StreamingRestorer and SSE chunk-splitting edge cases."""

import json
from collections.abc import AsyncIterator

import pytest

from llm_pii_proxy.detector import PIIDetector
from llm_pii_proxy.stream import StreamingRestorer, restore_sse_stream
from llm_pii_proxy.vault import PlaceholderVault


def _setup_vault() -> PlaceholderVault:
    det = PIIDetector()
    vault = PlaceholderVault()
    vault.mask_text(
        "Email alice@example.com, phone +44 7700 900123, card 4532 0151 1283 0366.",
        "sess",
        det,
    )
    return vault


def test_char_by_char_streaming_restoration() -> None:
    vault = _setup_vault()
    restorer = StreamingRestorer(vault, "sess")
    source = "Hello [EMAIL_1], we called [PHONE_1] about [CREDIT_CARD_1] and [EMAIL_1]."
    out = "".join(restorer.feed(ch) for ch in source) + restorer.flush()
    assert out == (
        "Hello alice@example.com, we called +44 7700 900123 "
        "about 4532 0151 1283 0366 and alice@example.com."
    )


@pytest.mark.parametrize("split_at", range(1, 22))
def test_every_possible_two_chunk_split_boundary(split_at: int) -> None:
    vault = _setup_vault()
    restorer = StreamingRestorer(vault, "sess")
    source = "Reply to [EMAIL_1] soon."
    if split_at >= len(source):
        return
    out = restorer.feed(source[:split_at]) + restorer.feed(source[split_at:]) + restorer.flush()
    assert out == "Reply to alice@example.com soon."


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 4, 5, 6, 7, 9, 11, 15])
def test_adjacent_placeholders_across_chunk_sizes(chunk_size: int) -> None:
    vault = _setup_vault()
    restorer = StreamingRestorer(vault, "sess")
    source = "[EMAIL_1][PHONE_1][CREDIT_CARD_1]"
    parts = [source[i : i + chunk_size] for i in range(0, len(source), chunk_size)]
    out = "".join(restorer.feed(p) for p in parts) + restorer.flush()
    assert out == "alice@example.com+44 7700 9001234532 0151 1283 0366"


@pytest.mark.parametrize(
    "text",
    [
        "Array [1, 2, 3] stays intact.",
        "Markdown [click here](https://example.org) is untouched.",
        "Nested [[EMAIL_1]] resolves inner placeholder.",
        "Unknown [EMAIL_99] passes through unchanged.",
        "Unclosed [EMAIL_1 without closing bracket flushes safely.",
        "Long bracket [" + "A" * 50 + "] exceeds holdback bound cleanly.",
        "Empty brackets [] stay untouched.",
        "Double open [[text] stays untouched.",
    ],
)
def test_non_placeholder_brackets_and_edge_cases(text: str) -> None:
    vault = _setup_vault()
    restorer = StreamingRestorer(vault, "sess")
    out = "".join(restorer.feed(ch) for ch in text) + restorer.flush()
    expected = text.replace("[EMAIL_1]", "alice@example.com") if "[EMAIL_1]" in text else text
    assert out == expected


def test_holdback_buffer_never_leaks_partial_placeholder() -> None:
    vault = _setup_vault()
    restorer = StreamingRestorer(vault, "sess")
    part1 = restorer.feed("Send to [EMA")
    assert part1 == "Send to "
    assert restorer.pending == "[EMA"
    part2 = restorer.feed("IL_1] now")
    assert part2 == "alice@example.com now"
    assert restorer.pending == ""


@pytest.mark.asyncio
async def test_restore_sse_stream_splits_placeholders() -> None:
    vault = _setup_vault()
    pieces = ["Send ", "mail to [EM", "AIL_", "1] and ", "call [PH", "ONE_1]."]

    async def fake_sse() -> AsyncIterator[str]:
        for piece in pieces:
            chunk = {
                "id": "chatcmpl-1",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "mock-llm",
                "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(chunk)}\n"
        yield "data: [DONE]\n"

    collected: list[str] = []
    saw_done = False
    async for line in restore_sse_stream(fake_sse(), "sess", vault):
        stripped = line.strip()
        if stripped == "data: [DONE]":
            saw_done = True
            continue
        assert stripped.startswith("data: ")
        obj = json.loads(stripped[6:])
        content = obj["choices"][0]["delta"].get("content", "")
        assert "[EM" not in content
        assert "[PH" not in content
        collected.append(content)

    assert saw_done is True
    assert "".join(collected) == "Send mail to alice@example.com and call +44 7700 900123."


@pytest.mark.asyncio
async def test_restore_sse_stream_flushes_on_eof_without_done() -> None:
    vault = _setup_vault()

    async def incomplete_sse() -> AsyncIterator[str]:
        chunk = {
            "id": "chatcmpl-2",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "mock-llm",
            "choices": [
                {"index": 0, "delta": {"content": "Trailing [PARTIAL"}, "finish_reason": None}
            ],
        }
        yield f"data: {json.dumps(chunk)}\n"

    collected: list[str] = []
    async for line in restore_sse_stream(incomplete_sse(), "sess", vault):
        if line.startswith("data: "):
            obj = json.loads(line[6:])
            collected.append(obj["choices"][0]["delta"].get("content", ""))

    assert "".join(collected) == "Trailing [PARTIAL"
