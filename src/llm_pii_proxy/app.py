"""FastAPI OpenAI-compatible PII redaction and restoration proxy."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from llm_pii_proxy.audit import AuditLogger
from llm_pii_proxy.detector import PIIDetector
from llm_pii_proxy.models import AuditEvent, PolicyConfig
from llm_pii_proxy.stream import restore_sse_stream
from llm_pii_proxy.upstream import HTTPUpstreamBackend, MockLLMBackend, UpstreamBackend
from llm_pii_proxy.vault import PlaceholderVault


@dataclass
class ProxyConfig:
    """Configuration for the FastAPI LLM PII Redaction Proxy."""

    policy: PolicyConfig = field(default_factory=lambda: PolicyConfig.preset("balanced"))
    detector: PIIDetector = field(default_factory=PIIDetector)
    ttl_seconds: float = 900.0
    max_sessions: int = 10_000
    upstream_url: str | None = None
    upstream_api_key: str | None = None
    audit_log_path: str | Path | None = None
    upstream_backend: UpstreamBackend | None = None
    mock_chunk_size: int = 5


class RedactRequest(BaseModel):
    text: str
    session_id: str | None = None


class RestoreRequest(BaseModel):
    text: str
    session_id: str


class ChatMessage(BaseModel):
    role: str
    content: str | list[dict[str, Any]] = ""


class ChatCompletionRequest(BaseModel):
    model: str = "mock-llm"
    messages: list[ChatMessage] = Field(..., min_length=1)
    stream: bool = False
    user: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None

    model_config = {"extra": "allow"}


def _mask_messages(
    messages: list[dict[str, Any]],
    session_id: str,
    vault: PlaceholderVault,
    detector: PIIDetector,
    policy: PolicyConfig,
) -> tuple[list[dict[str, Any]], dict[str, int], int, int, str]:
    masked_messages: list[dict[str, Any]] = []
    agg_counts: dict[str, int] = {}
    placeholder_total = 0
    redacted_total = 0
    masked_previews: list[str] = []

    for msg in messages:
        new_msg = dict(msg)
        content = msg.get("content", "")
        if isinstance(content, str):
            res = vault.mask_text(content, session_id, detector, policy)
            new_msg["content"] = res.masked_text
            placeholder_total += res.placeholder_count
            redacted_total += res.redacted_count
            for k, v in res.entity_counts.items():
                agg_counts[k] = agg_counts.get(k, 0) + v
            if msg.get("role") == "user":
                masked_previews.append(res.masked_text)
        elif isinstance(content, list):
            new_parts: list[dict[str, Any]] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text" and isinstance(
                    part.get("text"), str
                ):
                    res = vault.mask_text(part["text"], session_id, detector, policy)
                    new_part = dict(part)
                    new_part["text"] = res.masked_text
                    new_parts.append(new_part)
                    placeholder_total += res.placeholder_count
                    redacted_total += res.redacted_count
                    for k, v in res.entity_counts.items():
                        agg_counts[k] = agg_counts.get(k, 0) + v
                    if msg.get("role") == "user":
                        masked_previews.append(res.masked_text)
                else:
                    new_parts.append(part)
            new_msg["content"] = new_parts
        masked_messages.append(new_msg)

    return (
        masked_messages,
        agg_counts,
        placeholder_total,
        redacted_total,
        " | ".join(masked_previews),
    )


def _restore_completion_payload(
    response_payload: dict[str, Any],
    session_id: str,
    vault: PlaceholderVault,
) -> dict[str, Any]:
    restored = dict(response_payload)
    choices = restored.get("choices")
    if isinstance(choices, list):
        new_choices = []
        for choice in choices:
            if not isinstance(choice, dict):
                new_choices.append(choice)
                continue
            new_choice = dict(choice)
            msg = new_choice.get("message")
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                new_msg = dict(msg)
                new_msg["content"] = vault.restore_text(msg["content"], session_id)
                new_choice["message"] = new_msg
            new_choices.append(new_choice)
        restored["choices"] = new_choices
    return restored


def create_app(config: ProxyConfig | None = None) -> FastAPI:
    """Create and wire a configured FastAPI PII redaction proxy instance."""
    cfg = config or ProxyConfig()
    vault = PlaceholderVault(ttl_seconds=cfg.ttl_seconds, max_sessions=cfg.max_sessions)
    audit = AuditLogger(cfg.audit_log_path)

    if cfg.upstream_backend is not None:
        upstream: UpstreamBackend = cfg.upstream_backend
    elif cfg.upstream_url:
        upstream = HTTPUpstreamBackend(cfg.upstream_url, api_key=cfg.upstream_api_key)
    else:
        upstream = MockLLMBackend(chunk_size=cfg.mock_chunk_size)

    app = FastAPI(
        title="LLM PII Redaction Proxy",
        version="1.0.0",
        description="Masks PII before prompts reach an LLM and restores reversible placeholders after.",
    )
    app.state.vault = vault
    app.state.audit = audit
    app.state.detector = cfg.detector
    app.state.policy = cfg.policy
    app.state.upstream = upstream

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "1.0.0",
            "upstream_mode": upstream.mode,
            "active_sessions": vault.active_session_count(),
        }

    @app.get("/metrics")
    async def metrics() -> dict[str, Any]:
        data = audit.metrics()
        data["active_sessions"] = vault.active_session_count()
        data["upstream_mode"] = upstream.mode
        return data

    @app.post("/v1/redact")
    async def redact_endpoint(
        body: RedactRequest,
        x_session_id: str | None = Header(default=None),
    ) -> dict[str, Any]:
        started = time.perf_counter()
        sid = body.session_id or x_session_id or f"sess-{uuid.uuid4().hex[:12]}"
        res = vault.mask_text(body.text, sid, cfg.detector, cfg.policy)
        latency_ms = (time.perf_counter() - started) * 1000.0
        audit.record(
            AuditEvent(
                request_id=f"req-{uuid.uuid4().hex[:10]}",
                session_id=sid,
                endpoint="/v1/redact",
                masked_prompt_preview=audit.truncate_preview(res.masked_text),
                entity_counts=res.entity_counts,
                total_entities=res.total_entities,
                placeholder_count=res.placeholder_count,
                redacted_count=res.redacted_count,
                stream=False,
                latency_ms=latency_ms,
                upstream_mode=upstream.mode,
            )
        )
        return {
            "session_id": sid,
            "masked_text": res.masked_text,
            "entity_counts": res.entity_counts,
            "total_entities": res.total_entities,
            "placeholder_count": res.placeholder_count,
            "redacted_count": res.redacted_count,
            "entities": [
                {
                    "entity_type": m.entity_type.value,
                    "rule_name": m.rule_name,
                    "start": m.start,
                    "end": m.end,
                    "action": cfg.policy.action_for(m.entity_type).value,
                }
                for m in res.matches
            ],
        }

    @app.post("/v1/restore")
    async def restore_endpoint(body: RestoreRequest) -> dict[str, Any]:
        restored = vault.restore_text(body.text, body.session_id)
        return {"session_id": body.session_id, "restored_text": restored}

    @app.post("/v1/chat/completions")
    async def chat_completions(
        body: ChatCompletionRequest,
        x_session_id: str | None = Header(default=None),
    ) -> Any:
        started = time.perf_counter()
        request_id = f"req-{uuid.uuid4().hex[:10]}"
        session_id = x_session_id or body.user or f"sess-{uuid.uuid4().hex[:12]}"

        raw_payload = body.model_dump(exclude_none=True)
        masked_msgs, counts, ph_count, red_count, masked_preview = _mask_messages(
            raw_payload["messages"], session_id, vault, cfg.detector, cfg.policy
        )
        upstream_payload = dict(raw_payload)
        upstream_payload["messages"] = masked_msgs

        total_entities = sum(counts.values())
        response_headers = {
            "X-Session-ID": session_id,
            "X-Request-ID": request_id,
            "X-PII-Redacted-Count": str(total_entities),
        }

        if body.stream:
            latency_ms = (time.perf_counter() - started) * 1000.0
            audit.record(
                AuditEvent(
                    request_id=request_id,
                    session_id=session_id,
                    endpoint="/v1/chat/completions",
                    masked_prompt_preview=audit.truncate_preview(masked_preview),
                    entity_counts=counts,
                    total_entities=total_entities,
                    placeholder_count=ph_count,
                    redacted_count=red_count,
                    stream=True,
                    latency_ms=latency_ms,
                    upstream_mode=upstream.mode,
                )
            )
            raw_stream = upstream.stream(upstream_payload)
            restored_stream = restore_sse_stream(raw_stream, session_id, vault)
            return StreamingResponse(
                restored_stream,
                media_type="text/event-stream",
                headers=response_headers,
            )

        try:
            upstream_resp = await upstream.complete(upstream_payload)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Upstream error: {exc}") from exc

        restored_resp = _restore_completion_payload(upstream_resp, session_id, vault)
        latency_ms = (time.perf_counter() - started) * 1000.0
        audit.record(
            AuditEvent(
                request_id=request_id,
                session_id=session_id,
                endpoint="/v1/chat/completions",
                masked_prompt_preview=audit.truncate_preview(masked_preview),
                entity_counts=counts,
                total_entities=total_entities,
                placeholder_count=ph_count,
                redacted_count=red_count,
                stream=False,
                latency_ms=latency_ms,
                upstream_mode=upstream.mode,
            )
        )
        return JSONResponse(content=restored_resp, headers=response_headers)

    return app
