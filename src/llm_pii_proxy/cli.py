"""Command-line interface for llm-pii-proxy."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import httpx
import uvicorn

from llm_pii_proxy.app import ProxyConfig, create_app
from llm_pii_proxy.audit import scan_audit_log_for_pii
from llm_pii_proxy.detector import PIIDetector
from llm_pii_proxy.models import PolicyConfig
from llm_pii_proxy.vault import PlaceholderVault

SYNTHETIC_DEMO_PROMPT = (
    "Draft a refund confirmation for alice.smith@example.com "
    "(phone +44 7700 900123, IBAN GB82 WEST 1234 5698 7654 32). "
    "Also note the support ticket referenced a leaked token sk-proj-999988887777666655554444 "
    "and follow up with alice.smith@example.com once cleared."
)


def _cmd_serve(args: argparse.Namespace) -> int:
    cfg = ProxyConfig(
        policy=PolicyConfig.preset(args.policy),
        ttl_seconds=args.ttl,
        upstream_url=args.upstream,
        upstream_api_key=os.environ.get("LLM_UPSTREAM_API_KEY") or os.environ.get("OPENAI_API_KEY"),
        audit_log_path=args.audit_log,
    )
    app = create_app(cfg)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


async def _run_demo(args: argparse.Namespace) -> int:
    cfg = ProxyConfig(
        policy=PolicyConfig.preset(args.policy),
        audit_log_path=args.audit_log,
    )
    app = create_app(cfg)
    session_id = "demo-session-01"

    # Show what gets masked before reaching the model
    detector = app.state.detector
    preview_vault = PlaceholderVault()
    preview_mask = preview_vault.mask_text(SYNTHETIC_DEMO_PROMPT, session_id, detector, cfg.policy)

    print("=== 1. Original User Prompt (Synthetic Data) ===")
    print(SYNTHETIC_DEMO_PROMPT)
    print()
    print("=== 2. Masked Prompt Sent Upstream to LLM ===")
    print(preview_mask.masked_text)
    print(f"Entities: {preview_mask.entity_counts} "
          f"(placeholders={preview_mask.placeholder_count}, redacted={preview_mask.redacted_count})")
    print()

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        payload = {
            "model": "mock-llm",
            "stream": args.stream,
            "messages": [{"role": "user", "content": SYNTHETIC_DEMO_PROMPT}],
        }
        headers = {"X-Session-ID": session_id}

        if args.stream:
            print("=== 3. Restored Streaming SSE Response Returned to Client ===")
            chunks: list[str] = []
            async with client.stream(
                "POST", "/v1/chat/completions", json=payload, headers=headers
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    obj = json.loads(data_str)
                    delta = obj["choices"][0].get("delta", {})
                    if "content" in delta:
                        chunks.append(delta["content"])
            print("".join(chunks))
        else:
            resp = await client.post("/v1/chat/completions", json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
            print("=== 3. Restored Response Returned to Client ===")
            print(data["choices"][0]["message"]["content"])

    print()
    print("=== 4. Structured Audit Log Entry (Zero Raw PII) ===")
    events = app.state.audit.recent_events(1)
    if events:
        print(json.dumps(events[-1], indent=2))
    return 0


def _cmd_redact(args: argparse.Namespace) -> int:
    if args.input and args.input != "-":
        text = Path(args.input).read_text(encoding="utf-8")
    else:
        text = sys.stdin.read()

    detector = PIIDetector()
    vault = PlaceholderVault()
    policy = PolicyConfig.preset(args.policy)
    res = vault.mask_text(text, args.session_id, detector, policy)

    if args.json:
        print(
            json.dumps(
                {
                    "session_id": args.session_id,
                    "masked_text": res.masked_text,
                    "entity_counts": res.entity_counts,
                    "total_entities": res.total_entities,
                },
                indent=2,
            )
        )
    else:
        print(res.masked_text)
    return 0


def _cmd_check_logs(args: argparse.Namespace) -> int:
    findings = scan_audit_log_for_pii(args.logfile)
    if findings:
        print(f"FAIL: Found {len(findings)} raw PII finding(s) in {args.logfile}:")
        for f in findings:
            print(f"  line {f['line']}: {f['entity_type']} ({f['rule_name']})")
        return 1
    print(f"OK: Zero raw PII detected in {args.logfile}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-pii-proxy",
        description="LLM PII Redaction Proxy: mask personal data before an LLM and restore it after.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Run the FastAPI OpenAI-compatible proxy server.")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8080)
    p_serve.add_argument("--upstream", default=None, help="Upstream OpenAI-compatible base URL.")
    p_serve.add_argument(
        "--policy", choices=("balanced", "strict", "reversible"), default="balanced"
    )
    p_serve.add_argument("--ttl", type=float, default=900.0, help="Session vault TTL in seconds.")
    p_serve.add_argument("--audit-log", default=None, help="Path to write JSONL audit logs.")

    p_demo = sub.add_parser("demo", help="Run a zero-API-key end-to-end local proxy demo.")
    p_demo.add_argument("--stream", action="store_true", help="Stream tokens over SSE.")
    p_demo.add_argument(
        "--policy", choices=("balanced", "strict", "reversible"), default="balanced"
    )
    p_demo.add_argument("--audit-log", default=None, help="Optional JSONL audit log path.")

    p_redact = sub.add_parser("redact", help="Mask PII in a file or stdin.")
    p_redact.add_argument("input", nargs="?", default="-", help="Input file path or '-' for stdin.")
    p_redact.add_argument(
        "--policy", choices=("balanced", "strict", "reversible"), default="balanced"
    )
    p_redact.add_argument("--session-id", default="cli-session")
    p_redact.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_check = sub.add_parser("check-logs", help="Verify an audit JSONL log contains zero raw PII.")
    p_check.add_argument("logfile", help="Path to JSONL audit log file.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "serve":
        return _cmd_serve(args)
    if args.command == "demo":
        return asyncio.run(_run_demo(args))
    if args.command == "redact":
        return _cmd_redact(args)
    if args.command == "check-logs":
        return _cmd_check_logs(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
