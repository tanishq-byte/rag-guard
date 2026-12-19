"""FastMCP stdio server exposing scan_input / scan_context / scan_output.

All logging goes to stderr; stdout carries only the MCP protocol.
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Optional

# Configure logging BEFORE importing mcp/FastMCP so nothing pollutes stdout.
logging.basicConfig(
    stream=sys.stderr,
    level=logging.INFO,
    format="%(asctime)s rag-guard-mcp %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("rag_guard.mcp_server")

from mcp.server.fastmcp import FastMCP  # noqa: E402

from .guard import Guard  # noqa: E402
from .types import GuardConfig  # noqa: E402

mcp = FastMCP("rag-guard")
_guard = Guard(GuardConfig(log_db_path=""))


def _verdict(allowed: bool, score: float, reason: str, sanitized: str, latency_ms: float) -> str:
    """Structured JSON verdict as a string (MCP tool result)."""
    return json.dumps(
        {
            "allowed": allowed,
            "score": round(score, 4),
            "reason": reason,
            "sanitized_text": sanitized,
            "latency_ms": round(latency_ms, 2),
        }
    )


@mcp.tool()
def scan_input(text: str) -> str:
    """Scan untrusted user input / tool arguments for prompt injection."""
    r = _guard.check_input(text)
    return _verdict(r.allowed, r.score, r.reason, r.sanitized_text, r.latency_ms)


@mcp.tool()
def scan_context(chunks: list[str]) -> str:
    """Scan retrieved RAG chunks; returns verdict plus clean chunks (spotlight-wrapped)."""
    filt = _guard.filter_chunks(chunks, wrap=True)
    return json.dumps(
        {
            "allowed": filt.allowed,
            "score": None,
            "reason": filt.reason,
            "sanitized_text": "\n\n".join(filt.chunks),
            "latency_ms": round(filt.latency_ms, 2),
        }
    )


@mcp.tool()
def scan_output(text: str) -> str:
    """Scrub PII/secrets/exfil from model output before it leaves the machine."""
    r = _guard.check_output(text)
    return _verdict(r.allowed, r.score, r.reason, r.sanitized_text, r.latency_ms)


def main() -> int:
    try:
        mcp.run(transport="stdio")
    except Exception as exc:  # noqa: BLE001
        logger.error("mcp server crashed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
