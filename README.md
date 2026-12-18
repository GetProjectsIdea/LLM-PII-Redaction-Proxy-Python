# LLM PII Redaction Proxy in Python

[![CI](https://github.com/GetProjectsIdea/LLM-PII-Redaction-Proxy-Python/actions/workflows/ci.yml/badge.svg)](https://github.com/GetProjectsIdea/LLM-PII-Redaction-Proxy-Python/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An OpenAI-compatible **FastAPI PII redaction proxy** in Python that detects and masks personal data and secrets before prompts reach an AI model, and restores reversible session-scoped placeholders in both standard JSON and **streaming Server-Sent Events (SSE)** responses.

Includes a built-in deterministic **Mock LLM** backend so you can run, test, and inspect the complete end-to-end proxy locally with zero API keys, plus a pluggable HTTP upstream for OpenAI, Ollama, vLLM, or LiteLLM.

## Architecture

```
Client App
   │  POST /v1/chat/completions (raw prompt with PII)
   ▼
┌──────────────────────────────────────────────────────────┐
│                  LLM PII Redaction Proxy                 │
│                                                          │
│  1. PIIDetector (Regex + Luhn + ISO 13616 mod-97 + SSN)  │
│  2. Policy Engine (placeholder | redact | allow)         │
│  3. PlaceholderVault (session-scoped, TTL-bounded RAM)   │
│  4. AuditLogger (masked prompt preview + counts ONLY)    │
└──────────────┬────────────────────────────▲──────────────┘
               │ Masked prompt ([EMAIL_1])  │ Reply with [EMAIL_1]
               ▼                            │ (JSON or SSE stream)
      Upstream LLM / Local Ollama / Built-in Mock LLM
                                            │
               ┌────────────────────────────┴──────────────┐
               │ StreamingRestorer (bounded holdback buf)  │
               └────────────────────────────┬──────────────┘
                                            ▼
                                 Restored Response to Client
```

## Key Features

- **Validated PII & Secret Detection**: Emails, US/UK/EU phone numbers, US SSNs (SSA range checks), payment cards (Luhn checksum), IBANs (ISO 13616 mod-97 + country lengths), IPv4/IPv6 addresses, API keys & tokens (OpenAI, AWS, GitHub, JWT, Bearer), UK National Insurance / passport numbers, plus custom regex rules and allowlists.
- **Deterministic Reversible Placeholder Vault**: Repeated values in the same session map to the same token (`[EMAIL_1]`), preserving conversational coherence for the model. Strictly session-isolated and TTL-bounded in memory.
- **Per-Entity Redaction Policies**: Choose `placeholder` (reversible), `redact` (irreversible, e.g., `[REDACTED_API_KEY]`), or `allow` per entity type, with `balanced`, `strict`, and `reversible` presets.
- **Streaming-Safe SSE Restorer**: Uses a bounded holdback buffer so placeholders split across arbitrary SSE token boundaries (even 1 character per chunk) are reassembled and restored without leaking partial tags.
- **Zero-PII Audit Logging & Verification**: Structured JSONL audit logs store only masked prompt previews, entity counts, types, and latency. Includes `llm-pii-proxy check-logs` to verify zero raw PII appears in logs.

## Quickstart

```bash
git clone https://github.com/GetProjectsIdea/LLM-PII-Redaction-Proxy-Python.git
cd LLM-PII-Redaction-Proxy-Python
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run the built-in zero-API-key end-to-end demo
llm-pii-proxy demo

# Run the streaming SSE demo
llm-pii-proxy demo --stream --audit-log audit.jsonl

# Verify the audit log contains zero raw PII
llm-pii-proxy check-logs audit.jsonl

# Run the full test suite (224 tests)
pytest -q
```

## Starting the Proxy Server

Run locally against the built-in Mock LLM (no API key required):

```bash
llm-pii-proxy serve --host 127.0.0.1 --port 8080 --policy balanced --audit-log proxy-audit.jsonl
```

Point to a local Ollama or OpenAI-compatible upstream:

```bash
# Local Ollama
llm-pii-proxy serve --upstream http://127.0.0.1:11434/v1 --policy strict

# OpenAI-compatible API
export OPENAI_API_KEY="your-key"
llm-pii-proxy serve --upstream https://api.openai.com/v1 --policy balanced
```

## API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/v1/chat/completions` | `POST` | OpenAI-compatible chat completions (`stream: false` and `stream: true` SSE) |
| `/v1/redact` | `POST` | Mask text and return placeholders + entity metadata |
| `/v1/restore` | `POST` | Restore placeholders for a given `session_id` |
| `/health` | `GET` | Health status, upstream mode, and active vault sessions |
| `/metrics` | `GET` | Request count, masked/redacted entity totals by type, and latency |

### Example Request

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-Session-ID: ticket-409" \
  -d '{
    "model": "mock-llm",
    "messages": [
      {"role": "user", "content": "Email alice.smith@example.com about IBAN GB82 WEST 1234 5698 7654 32."}
    ]
  }'
```

## Security Model & Responsible Use

This project is a **defensive privacy guardrail** designed to reduce accidental exposure of personal data and credentials to third-party or self-hosted LLM endpoints:

- Pattern and checksum detectors reliably catch structured identifiers (emails, phones, cards, IBANs, SSNs, keys), but cannot detect every unstructured name or indirect identifier in free prose. Pair this proxy with NER models (such as spaCy or Microsoft Presidio) when high recall on free-text names and addresses is required.
- Keep session TTLs short, run the proxy over TLS inside a trusted network boundary, and treat the in-memory vault process as sensitive infrastructure.
- Only process data you are authorized to handle, and consult legal/compliance guidance for GDPR, UK GDPR, HIPAA, or PCI-DSS obligations.

## License

Released under the [MIT License](LICENSE).
