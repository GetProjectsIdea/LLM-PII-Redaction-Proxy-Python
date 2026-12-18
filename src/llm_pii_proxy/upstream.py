"""Mock and OpenAI-compatible HTTP upstream LLM backends."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any, Protocol

import httpx

from llm_pii_proxy.vault import PLACEHOLDER_RE


class UpstreamBackend(Protocol):
    mode: str

    async def complete(self, payload: dict[str, Any]) -> dict[str, Any]: ...

    async def stream(self, payload: dict[str, Any]) -> AsyncIterator[str]: ...


def _extract_last_user_text(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                parts = [
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                ]
                return " ".join(parts)
    return ""


class MockLLMBackend:
    """Deterministic zero-API-key LLM backend for local demos and automated tests."""

    mode = "mock"

    def __init__(self, *, chunk_size: int = 5) -> None:
        self.chunk_size = max(1, chunk_size)

    def _build_reply(self, payload: dict[str, Any]) -> str:
        messages = payload.get("messages", [])
        user_text = _extract_last_user_text(messages)
        placeholders = list(dict.fromkeys(m.group(0) for m in PLACEHOLDER_RE.finditer(user_text)))
        redacted_tags = [
            tag
            for tag in (
                "[REDACTED_API_KEY]",
                "[REDACTED_CREDIT_CARD]",
                "[REDACTED_SSN]",
                "[REDACTED_IBAN]",
                "[REDACTED_PASSPORT]",
            )
            if tag in user_text
        ]

        if placeholders:
            joined = ", ".join(placeholders)
            reply = (
                f"Draft response prepared using masked context. "
                f"Confirmed contact and account references: {joined}."
            )
            if redacted_tags:
                reply += (
                    f" Sensitive credentials ({', '.join(redacted_tags)}) remained redacted "
                    f"and were never sent to the model."
                )
            return reply

        if redacted_tags:
            return (
                f"Processed request safely. Irreversibly redacted fields "
                f"({', '.join(redacted_tags)}) were withheld from the model."
            )

        return f"Processed request with no personal data detected: {user_text[:120]}"

    async def complete(self, payload: dict[str, Any]) -> dict[str, Any]:
        reply = self._build_reply(payload)
        model = str(payload.get("model", "mock-llm"))
        prompt_text = _extract_last_user_text(payload.get("messages", []))
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": reply},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": max(1, len(prompt_text.split())),
                "completion_tokens": max(1, len(reply.split())),
                "total_tokens": max(2, len(reply.split()) + len(prompt_text.split())),
            },
        }

    async def stream(self, payload: dict[str, Any]) -> AsyncIterator[str]:
        reply = self._build_reply(payload)
        model = str(payload.get("model", "mock-llm"))
        cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        first = {
            "id": cmpl_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
        }
        yield f"data: {json.dumps(first)}\n\n"

        step = self.chunk_size
        for i in range(0, len(reply), step):
            piece = reply[i : i + step]
            chunk = {
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(chunk)}\n\n"

        final = {
            "id": cmpl_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        yield f"data: {json.dumps(final)}\n\n"
        yield "data: [DONE]\n\n"


class HTTPUpstreamBackend:
    """Forwards masked OpenAI-compatible requests to OpenAI, Ollama, vLLM, or LiteLLM."""

    mode = "http"

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        timeout: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self._external_client = client

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/chat/completions"
        return f"{self.base_url}/v1/chat/completions"

    async def complete(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._external_client is not None:
            resp = await self._external_client.post(
                self._endpoint(), json=payload, headers=self._headers(), timeout=self.timeout
            )
            resp.raise_for_status()
            return resp.json()

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(self._endpoint(), json=payload, headers=self._headers())
            resp.raise_for_status()
            return resp.json()

    async def stream(self, payload: dict[str, Any]) -> AsyncIterator[str]:
        if self._external_client is not None:
            async with self._external_client.stream(
                "POST", self._endpoint(), json=payload, headers=self._headers(), timeout=self.timeout
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    yield line
            return

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream(
                "POST", self._endpoint(), json=payload, headers=self._headers()
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    yield line
