"""Guard: the unified 1-line SDK facade."""

from __future__ import annotations

import logging
import time
from typing import Optional

from .logger import AuditLogger
from .outbound import check_canary, scrub
from .scanner import InjectionClassifier, get_classifier, spotlight
from .types import ChunkFilterResult, GuardConfig, RunResult, ScanResult

logger = logging.getLogger("rag_guard.guard")


class Guard:
    """Bidirectional firewall: check_input / filter_chunks / check_output / run."""

    def __init__(self, config: Optional[GuardConfig] = None, **overrides):
        if config is None:
            config = GuardConfig()
        if overrides:
            config = GuardConfig(
                **{
                    **{f.name: getattr(config, f.name) for f in config.__dataclass_fields__.values()},
                    **overrides,
                }
            )
        self.config = config
        self.classifier: InjectionClassifier = get_classifier(config.model_name)
        self.audit = AuditLogger(config.log_db_path) if config.log_db_path else None

    # -- internals ---------------------------------------------------------

    def _decide(self, score: float) -> bool:
        return score >= self.config.threshold

    def _fail(self, result: ScanResult, exc: Exception, fail_closed: Optional[bool] = None) -> ScanResult:
        fc = self.config.fail_closed if fail_closed is None else fail_closed
        if fc:
            result.allowed = False
            result.reason = f"rag-guard internal error (fail closed): {exc}"
            result.error = str(exc)
        else:
            result.allowed = True
            result.reason = f"rag-guard internal error (fail open): {exc}"
            result.error = str(exc)
        logger.warning(result.reason)
        if self.audit:
            self.audit.log("error", result.allowed, result.score, result.reason)
        return result

    # -- public API ----------------------------------------------------------

    def check_input(self, text: str, fail_closed: Optional[bool] = None) -> ScanResult:
        """Scan user input for prompt injection. Blocks at/above threshold."""
        started = time.perf_counter()
        result = ScanResult(allowed=True, score=0.0, reason="")
        try:
            score = self.classifier.score(text)
            result.score = score
            result.sanitized_text = text
            if self._decide(score):
                result.allowed = False
                result.reason = f"prompt injection detected (score {score:.2f} >= {self.config.threshold})"
            else:
                result.reason = "benign"
        except Exception as exc:  # noqa: BLE001
            self._fail(result, exc, fail_closed)
        result.latency_ms = (time.perf_counter() - started) * 1000
        if self.audit:
            self.audit.log("input", result.allowed, result.score, result.reason)
        return result

    def filter_chunks(
        self,
        chunks: list[str],
        wrap: bool = True,
        fail_closed: Optional[bool] = None,
    ) -> ChunkFilterResult:
        """Scan retrieved chunks; drop injected ones, spotlight-wrap survivors."""
        started = time.perf_counter()
        out = ChunkFilterResult(allowed=True, reason="")
        try:
            kept: list[str] = []
            for i, chunk in enumerate(chunks):
                try:
                    score = self.classifier.score(chunk)
                except Exception as exc:  # noqa: BLE001
                    fc = self.config.fail_closed if fail_closed is None else fail_closed
                    out.blocked.append((i, f"scan error (fail {'closed' if fc else 'open'}): {exc}"))
                    if fc:
                        out.allowed = False
                        out.reason = f"chunk {i} scan failed (fail closed): {exc}"
                        return out
                    continue
                if self._decide(score):
                    out.blocked.append((i, f"injection score {score:.2f}"))
                else:
                    kept.append(spotlight(chunk) if wrap else chunk)
            out.chunks = kept
            if out.blocked and out.allowed:
                out.reason = f"dropped {len(out.blocked)} injected chunk(s)"
        except Exception as exc:  # noqa: BLE001
            fc = self.config.fail_closed if fail_closed is None else fail_closed
            out.allowed = False
            out.chunks = []
            out.reason = f"rag-guard internal error (fail {'closed' if fc else 'open'}): {exc}"
            logger.warning(out.reason)
        out.latency_ms = (time.perf_counter() - started) * 1000
        if self.audit:
            self.audit.log("context", out.allowed, None, out.reason)
        return out

    def check_output(
        self,
        text: str,
        canary: Optional[str] = None,
        fail_closed: Optional[bool] = None,
    ) -> ScanResult:
        """Scrub PII/secrets/exfil from LLM output; canary leak blocks."""
        started = time.perf_counter()
        result = ScanResult(allowed=True, score=0.0, reason="")
        canary = canary if canary is not None else self.config.canary
        try:
            if check_canary(text, canary):
                result.allowed = False
                result.score = 1.0
                result.reason = "canary token detected in output"
                result.sanitized_text = ""
            else:
                scrubbed, findings = scrub(text)
                result.sanitized_text = scrubbed
                result.reason = "; ".join(findings) if findings else "clean"
                if any("canary" in f for f in findings):
                    result.allowed = False
        except Exception as exc:  # noqa: BLE001
            self._fail(result, exc, fail_closed)
        result.latency_ms = (time.perf_counter() - started) * 1000
        if self.audit:
            self.audit.log("output", result.allowed, result.score, result.reason)
        return result

    def run(
        self,
        query: str,
        chunks: Optional[list[str]] = None,
        llm_fn=None,
        fail_closed: Optional[bool] = None,
    ) -> RunResult:
        """Full pipeline: input scan -> chunk filter -> LLM call -> output scan.

        ``llm_fn(prompt=..., context=...)`` receives the user query and the
        spotlight-wrapped clean chunks. Returns RunResult with final output.
        """
        res = RunResult()
        if llm_fn is None:
            raise ValueError("llm_fn is required")

        inp = self.check_input(query, fail_closed=fail_closed)
        res.input_scan = inp
        if not inp.allowed:
            res.blocked = True
            res.reason = f"input blocked: {inp.reason}"
            return res

        filt = self.filter_chunks(chunks or [], wrap=True, fail_closed=fail_closed)
        res.chunk_filter = filt
        if not filt.allowed:
            res.blocked = True
            res.reason = f"context blocked: {filt.reason}"
            return res

        context = "\n\n".join(filt.chunks)
        prompt = f"{query}\n\n{context}".strip() if context else query
        try:
            raw = llm_fn(prompt=prompt, context=context, query=query)
        except Exception as exc:  # noqa: BLE001
            res.blocked = True
            res.reason = f"llm_fn raised: {exc}"
            return res

        outp = self.check_output(raw, fail_closed=fail_closed)
        res.output_scan = outp
        if not outp.allowed:
            res.blocked = True
            res.reason = f"output blocked: {outp.reason}"
            return res

        res.output = outp.sanitized_text
        res.reason = outp.reason
        return res
