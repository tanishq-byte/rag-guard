"""rag-guard: local, bidirectional security firewall for AI agents and RAG pipelines."""

from .guard import Guard
from .types import ChunkFilterResult, GuardConfig, RunResult, ScanResult

__all__ = ["Guard", "GuardConfig", "ScanResult", "ChunkFilterResult", "RunResult"]
__version__ = "0.1.0"
