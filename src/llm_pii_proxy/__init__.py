"""LLM PII Redaction Proxy: mask personal data before an LLM sees it and restore it after."""

from llm_pii_proxy.app import ProxyConfig, create_app
from llm_pii_proxy.audit import AuditLogger
from llm_pii_proxy.detector import CustomRule, PIIDetector
from llm_pii_proxy.models import AuditEvent, EntityMatch, EntityType, PolicyAction, PolicyConfig
from llm_pii_proxy.stream import StreamingRestorer, restore_sse_stream
from llm_pii_proxy.vault import MaskResult, PlaceholderVault

__version__ = "1.0.0"

__all__ = [
    "AuditEvent",
    "AuditLogger",
    "CustomRule",
    "EntityMatch",
    "EntityType",
    "MaskResult",
    "PIIDetector",
    "PlaceholderVault",
    "PolicyAction",
    "PolicyConfig",
    "ProxyConfig",
    "StreamingRestorer",
    "__version__",
    "create_app",
    "restore_sse_stream",
]
