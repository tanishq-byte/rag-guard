"""Core dataclasses shared across rag-guard."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class GuardConfig:
    """Configuration for Guard. All fields have safe defaults."""

    threshold: float = 0.7
    """Injection score at/above which inbound text is blocked."""

    fail_closed: bool = True
    """On internal error: True = block, False = log warning and allow."""

    model_name: Optional[str] = None
    """Injection classifier model. Overrides RAG_GUARD_MODEL env var; falls back to default."""

    canary: Optional[str] = None
    """Secret canary token planted in the system prompt; its appearance in output blocks."""

    log_db_path: str = "rag_guard_audit.db"
    """SQLite audit log path. Empty string disables logging."""


@dataclass
class ScanResult:
    """Verdict for one scan (input or output)."""

    allowed: bool
    score: float
    reason: str
    sanitized_text: str = ""
    latency_ms: float = 0.0
    error: Optional[str] = None
    """Set when an internal error occurred (fail-open or fail-closed)."""


@dataclass
class ChunkFilterResult:
    """Verdict for a batch of retrieved chunks."""

    allowed: bool
    reason: str
    chunks: list[str] = field(default_factory=list)
    """Chunks that passed (clean chunks wrapped in spotlighting tags when wrapping was on)."""

    blocked: list[tuple[int, str]] = field(default_factory=list)
    """(index, reason) for chunks that were dropped or caused the batch to fail."""

    latency_ms: float = 0.0
    """Wall time for the filter pass, in milliseconds."""


@dataclass
class RunResult:
    """End-to-end result of Guard.run()."""

    output: Optional[str] = None
    """Final LLM output after outbound scrubbing. None if blocked before/at the LLM call."""

    blocked: bool = False
    reason: str = ""
    input_scan: Optional[ScanResult] = None
    chunk_filter: Optional[ChunkFilterResult] = None
    output_scan: Optional[ScanResult] = None

    def on_block(self, fallback: str = "Request blocked by rag-guard.") -> str:
        """Convenience for callers: what to show the user."""
        return fallback if self.output is None else self.output


LLMFn = Callable[..., str]
"""Your LLM callable. Receives ``prompt`` as first positional/kwarg, returns a string."""
