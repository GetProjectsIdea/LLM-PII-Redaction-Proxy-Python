"""End-to-end tests for FastAPI proxy endpoints, audit logs, HTTP upstream, and CLI."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from llm_pii_proxy.app import ProxyConfig, create_app
from llm_pii_proxy.audit import scan_audit_log_for_pii
from llm_pii_proxy.cli import main as cli_main
from llm_pii_proxy.models import PolicyConfig
from llm_pii_proxy.upstream import HTTPUpstreamBackend


@pytest.mark.asyncio
async def test_health_and_metrics_endpoints() -> None:
    app = create_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        h = await client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        assert h.json()["upstream_mode"] == "mock"

        m = await client.get("/metrics")
        assert m.status_code == 200
        assert m.json()["total_requests"] == 0


@pytest.mark.asyncio
async def test_redact_and_restore_endpoints() -> None:
    app = create_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r1 = await client.post(
            "/v1/redact",
            json={
                "text": "Email alice@example.com and key sk-proj-999988887777666655554444",
                "session_id": "s-100",
            },
        )
        assert r1.status_code == 200
        body = r1.json()
        assert body["session_id"] == "s-100"
        assert "[EMAIL_1]" in body["masked_text"]
        assert "[REDACTED_API_KEY]" in body["masked_text"]
        assert "alice@example.com" not in body["masked_text"]
        assert body["total_entities"] == 2

        r2 = await client.post(
            "/v1/restore",
            json={"text": "Reply to [EMAIL_1] (key [REDACTED_API_KEY])", "session_id": "s-100"},
        )
        assert r2.status_code == 200
        assert r2.json()["restored_text"] == "Reply to alice@example.com (key [REDACTED_API_KEY])"


@pytest.mark.asyncio
async def test_chat_completions_non_streaming_round_trip(tmp_path: Path) -> None:
    log_file = tmp_path / "audit.jsonl"
    app = create_app(ProxyConfig(audit_log_path=log_file))
    transport = httpx.ASGITransport(app=app)

    prompt = (
        "Please email alice@example.com or call +44 7700 900123 regarding IBAN "
        "GB82 WEST 1234 5698 7654 32 and revoked token sk-proj-999988887777666655554444."
    )
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers={"X-Session-ID": "sess-e2e"},
            json={"model": "mock-llm", "messages": [{"role": "user", "content": prompt}]},
        )
        assert resp.status_code == 200
        assert resp.headers["X-Session-ID"] == "sess-e2e"
        assert int(resp.headers["X-PII-Redacted-Count"]) == 4

        reply = resp.json()["choices"][0]["message"]["content"]
        assert "alice@example.com" in reply
        assert "+44 7700 900123" in reply
        assert "GB82 WEST 1234 5698 7654 32" in reply
        assert "[REDACTED_API_KEY]" in reply
        assert "sk-proj-999988887777666655554444" not in reply

        metrics = (await client.get("/metrics")).json()
        assert metrics["total_requests"] == 1
        assert metrics["total_entities_detected"] == 4

    raw_log = log_file.read_text(encoding="utf-8")
    for secret in (
        "alice@example.com",
        "+44 7700 900123",
        "GB82 WEST 1234 5698 7654 32",
        "sk-proj-999988887777666655554444",
    ):
        assert secret not in raw_log
    assert scan_audit_log_for_pii(log_file) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("chunk_size", [1, 2, 3, 5, 8])
async def test_chat_completions_streaming_sse_round_trip(tmp_path: Path, chunk_size: int) -> None:
    log_file = tmp_path / f"stream-audit-{chunk_size}.jsonl"
    app = create_app(ProxyConfig(audit_log_path=log_file, mock_chunk_size=chunk_size))
    transport = httpx.ASGITransport(app=app)

    prompt = "Confirm alice@example.com and SSN 123-45-6789."
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        chunks: list[str] = []
        async with client.stream(
            "POST",
            "/v1/chat/completions",
            headers={"X-Session-ID": f"sess-stream-{chunk_size}"},
            json={
                "model": "mock-llm",
                "stream": True,
                "messages": [{"role": "user", "content": prompt}],
            },
        ) as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                obj = json.loads(payload)
                delta = obj["choices"][0].get("delta", {})
                if "content" in delta:
                    chunks.append(delta["content"])

        full = "".join(chunks)
        assert "alice@example.com" in full
        assert "123-45-6789" in full
        assert "[EMAIL_1]" not in full
        assert "[SSN_1]" not in full

    assert scan_audit_log_for_pii(log_file) == []


@pytest.mark.asyncio
async def test_multimodal_list_content_masking() -> None:
    app = create_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "mock-llm",
                "user": "user-42",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Notify bob@example.com right away."},
                            {"type": "image_url", "image_url": {"url": "https://example.org/a.png"}},
                        ],
                    }
                ],
            },
        )
        assert resp.status_code == 200
        assert "bob@example.com" in resp.json()["choices"][0]["message"]["content"]


@pytest.mark.asyncio
async def test_http_upstream_receives_only_masked_prompt() -> None:
    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-upstream",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "gpt-test",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Will follow up with [EMAIL_1] on [PHONE_1].",
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    backend = HTTPUpstreamBackend("https://upstream.local/v1", api_key="test-key", client=mock_client)
    app = create_app(ProxyConfig(upstream_backend=backend, policy=PolicyConfig.preset("balanced")))

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-test",
                "messages": [
                    {"role": "user", "content": "Reach jane@corp.io at +1 (415) 555-0199."}
                ],
            },
        )
        assert resp.status_code == 200
        assert resp.json()["choices"][0]["message"]["content"] == (
            "Will follow up with jane@corp.io on +1 (415) 555-0199."
        )

    await mock_client.aclose()
    assert len(captured_payloads) == 1
    sent_text = captured_payloads[0]["messages"][0]["content"]
    assert "jane@corp.io" not in sent_text
    assert "+1 (415) 555-0199" not in sent_text
    assert "[EMAIL_1]" in sent_text
    assert "[PHONE_1]" in sent_text


@pytest.mark.asyncio
async def test_upstream_failure_returns_502() -> None:
    def failing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="upstream down")

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(failing_handler))
    backend = HTTPUpstreamBackend("https://upstream.local/v1", client=mock_client)
    app = create_app(ProxyConfig(upstream_backend=backend))

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={"model": "gpt-test", "messages": [{"role": "user", "content": "Hello"}]},
        )
        assert resp.status_code == 502
    await mock_client.aclose()


def test_scan_audit_log_catches_leaked_pii(tmp_path: Path) -> None:
    bad_log = tmp_path / "bad.jsonl"
    bad_log.write_text(
        json.dumps({"masked_prompt_preview": "oops leaked real@company.io"}) + "\n",
        encoding="utf-8",
    )
    findings = scan_audit_log_for_pii(bad_log)
    assert len(findings) == 1
    assert findings[0]["entity_type"] == "EMAIL"


def test_cli_demo_and_check_logs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    audit_path = tmp_path / "cli-audit.jsonl"
    rc = cli_main(["demo", "--audit-log", str(audit_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "[EMAIL_1]" in out
    assert "[REDACTED_API_KEY]" in out
    assert "alice.smith@example.com" in out

    rc_check = cli_main(["check-logs", str(audit_path)])
    assert rc_check == 0
    assert "OK: Zero raw PII detected" in capsys.readouterr().out


def test_cli_demo_streaming(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["demo", "--stream"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Restored Streaming SSE Response" in out
    assert "alice.smith@example.com" in out


def test_cli_redact_file_and_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "prompt.txt"
    src.write_text("Contact ops@corp.io from 203.0.113.55", encoding="utf-8")
    rc = cli_main(["redact", str(src), "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["masked_text"] == "Contact [EMAIL_1] from [IPV4_1]"
    assert data["total_entities"] == 2
