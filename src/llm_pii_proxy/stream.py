"""Streaming-safe placeholder restorer for arbitrary chunk and SSE boundaries."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator

from llm_pii_proxy.vault import PLACEHOLDER_RE, PlaceholderVault

MAX_PLACEHOLDER_LEN = 36
_ALLOWED_INNER_RE = re.compile(r"^[A-Z0-9_]*$")


class StreamingRestorer:
    """Incrementally restores placeholders across arbitrarily split text chunks."""

    def __init__(self, vault: PlaceholderVault, session_id: str) -> None:
        self._vault = vault
        self._session_id = session_id
        self._buffer: str = ""

    @property
    def pending(self) -> str:
        """Currently buffered incomplete candidate prefix."""
        return self._buffer

    def feed(self, chunk: str) -> str:
        """Consume the next text chunk and return all safe-to-emit restored text."""
        if not chunk:
            return ""

        data = self._buffer + chunk
        self._buffer = ""
        out: list[str] = []
        pos = 0
        length = len(data)

        while pos < length:
            bracket = data.find("[", pos)
            if bracket == -1:
                out.append(data[pos:])
                break

            if bracket > pos:
                out.append(data[pos:bracket])

            close = data.find("]", bracket + 1, min(length, bracket + MAX_PLACEHOLDER_LEN))
            if close != -1:
                candidate = data[bracket : close + 1]
                nested = data.find("[", bracket + 1, close)
                if nested != -1:
                    out.append(data[bracket:nested])
                    pos = nested
                    continue

                if PLACEHOLDER_RE.fullmatch(candidate):
                    restored = self._vault.lookup_placeholder(self._session_id, candidate)
                    out.append(restored if restored is not None else candidate)
                else:
                    out.append(candidate)
                pos = close + 1
                continue

            tail = data[bracket + 1 :]
            nested = tail.find("[")
            if nested != -1:
                out.append(data[bracket : bracket + 1 + nested])
                pos = bracket + 1 + nested
                continue

            if len(tail) < MAX_PLACEHOLDER_LEN - 1 and _ALLOWED_INNER_RE.fullmatch(tail):
                self._buffer = data[bracket:]
                break

            out.append("[")
            pos = bracket + 1

        return "".join(out)

    def flush(self) -> str:
        """Flush any remaining buffered text at end-of-stream."""
        if not self._buffer:
            return ""
        tail = self._buffer
        self._buffer = ""
        return self._vault.restore_text(tail, self._session_id)


async def restore_sse_stream(
    lines: AsyncIterator[str],
    session_id: str,
    vault: PlaceholderVault,
) -> AsyncIterator[str]:
    """Restore placeholders inside OpenAI-compatible Server-Sent Events (SSE) chunks."""
    restorer = StreamingRestorer(vault, session_id)
    last_meta: dict[str, object] = {
        "id": "chatcmpl-stream",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "mock-llm",
    }

    async for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        if not line:
            continue
        if not line.startswith("data:"):
            yield f"{line}\n\n"
            continue

        payload_str = line[5:].strip()
        if payload_str == "[DONE]":
            tail = restorer.flush()
            if tail:
                flush_chunk = {
                    **last_meta,
                    "choices": [
                        {"index": 0, "delta": {"content": tail}, "finish_reason": None}
                    ],
                }
                yield f"data: {json.dumps(flush_chunk)}\n\n"
            yield "data: [DONE]\n\n"
            return

        try:
            obj = json.loads(payload_str)
        except json.JSONDecodeError:
            yield f"data: {payload_str}\n\n"
            continue

        if isinstance(obj, dict):
            for key in ("id", "object", "created", "model"):
                if key in obj:
                    last_meta[key] = obj[key]

            choices = obj.get("choices")
            if isinstance(choices, list) and choices:
                choice = choices[0]
                delta = choice.get("delta") if isinstance(choice, dict) else None
                finish_reason = choice.get("finish_reason") if isinstance(choice, dict) else None

                if isinstance(delta, dict) and isinstance(delta.get("content"), str):
                    emitted = restorer.feed(delta["content"])
                    if finish_reason is not None:
                        emitted += restorer.flush()
                    if not emitted and finish_reason is None:
                        continue
                    new_delta = dict(delta)
                    new_delta["content"] = emitted
                    new_choice = dict(choice)
                    new_choice["delta"] = new_delta
                    new_obj = dict(obj)
                    new_obj["choices"] = [new_choice, *choices[1:]]
                    yield f"data: {json.dumps(new_obj)}\n\n"
                    continue

                if finish_reason is not None:
                    tail = restorer.flush()
                    if tail:
                        flush_chunk = {
                            **last_meta,
                            "choices": [
                                {"index": 0, "delta": {"content": tail}, "finish_reason": None}
                            ],
                        }
                        yield f"data: {json.dumps(flush_chunk)}\n\n"

        yield f"data: {json.dumps(obj)}\n\n"

    tail = restorer.flush()
    if tail:
        flush_chunk = {
            **last_meta,
            "choices": [{"index": 0, "delta": {"content": tail}, "finish_reason": None}],
        }
        yield f"data: {json.dumps(flush_chunk)}\n\n"
