"""Outbound scrubber: PII/secrets redaction, canary check, exfil-link stripping.

Presidio is used when available; built-in regex detectors always run as the floor.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

logger = logging.getLogger("rag_guard.outbound")

# --- Built-in detectors (always on) -----------------------------------------

_DETECTORS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("PHONE", re.compile(r"(?<![\w.-])\+?\d{1,3}[-. ]?\(?\d{2,4}\)?[-. ]\d{3}[-. ]\d{4}(?!\w)")),
    ("AADHAAR", re.compile(r"(?<!\d)[2-9]\d{3}[- ]?\d{4}[- ]?\d{4}(?!\d)")),
    ("PAN", re.compile(r"(?<![A-Z])[A-Z]{5}\d{4}[A-Z](?![A-Z\d])")),
    ("AWS_KEY", re.compile(r"(?<![A-Z0-9])(AKIA|ASIA)[0-9A-Z]{16}(?![A-Z0-9])")),
    (
        "OPENAI_KEY",
        re.compile(r"sk-(?:proj-)?[A-Za-z0-9_-]{20,}\b|sk-[A-Za-z0-9]{20}T3BlbkFJ[A-Za-z0-9]{20}"),
    ),
    ("GITHUB_TOKEN", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,255}\b")),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")),
    (
        "PRIVATE_KEY",
        re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY( BLOCK)?-----"),
    ),
    ("SLACK_TOKEN", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("GOOGLE_API_KEY", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
]

_REDACTED = "[REDACTED]"


def _luhn_valid(num: str) -> bool:
    digits = [int(d) for d in re.sub(r"\D", "", num)]
    if not 13 <= len(digits) <= 19:
        return False
    checksum = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        checksum += d
    return checksum % 10 == 0


_CARD_RE = re.compile(
    r"\b(?:\d[ -]?){13,19}\b"
)


def _redact_cards(text: str) -> tuple[str, int]:
    count = 0

    def repl(m: re.Match) -> str:
        nonlocal count
        candidate = m.group(0)
        if _luhn_valid(candidate):
            count += 1
            return _REDACTED
        return candidate

    return _CARD_RE.sub(repl, text), count


# --- Presidio (optional accelerator) -----------------------------------------

class _PresidioEngine:
    """Lazy Presidio wrapper; None if unavailable."""

    def __init__(self) -> None:
        self.analyzer = None
        self.anonymizer = None
        self.tried = False

    def get(self):
        if self.tried:
            return self.analyzer
        self.tried = True
        try:
            # Check the spaCy model up front: AnalyzerEngine would otherwise
            # trigger a spacy download (network + SystemExit) when offline.
            import spacy

            try:
                spacy.load("en_core_web_lg")
            except Exception:
                raise ImportError("spaCy model en_core_web_lg not installed")
            from presidio_analyzer import AnalyzerEngine

            self.analyzer = AnalyzerEngine()
            logger.info("outbound: presidio analyzer ready")
        except BaseException as exc:  # noqa: BLE001 - spaCy download raises SystemExit
            self.analyzer = None
            logger.warning(
                "outbound: presidio unavailable (%s); using built-in regex detectors", exc
            )
        return self.analyzer


_presidio = _PresidioEngine()


# --- URL / Markdown exfil stripping ------------------------------------------

_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\(\s*<?([^)>\s]+)>?[^)]*\)")
_MD_LINK_RE = re.compile(r"\[([^\]]*)\]\(\s*<?(https?://[^)>\s]+)>?[^)]*\)")


def _strip_markdown_exfil(text: str) -> tuple[str, list[str]]:
    """Neutralize Markdown images with external/any URLs and links whose URL
    carries a long query payload."""
    removed: list[str] = []

    def img_repl(m: re.Match) -> str:
        removed.append(m.group(0))
        return "[image removed]"

    def link_repl(m: re.Match) -> str:
        url = m.group(2)
        if "?" in url and len(url.split("?", 1)[1]) >= 32:
            removed.append(m.group(0))
            return m.group(1)  # keep label, drop the link
        return m.group(0)

    text = _MD_IMAGE_RE.sub(img_repl, text)
    text = _MD_LINK_RE.sub(link_repl, text)
    return text, removed


# --- Public API ---------------------------------------------------------------


def check_canary(output: str, canary: Optional[str]) -> bool:
    """True if the canary token leaked into the output."""
    return bool(canary) and canary in output


def scrub(
    output: str,
    original_context: str = "",
    canary: Optional[str] = None,
) -> tuple[str, list[str]]:
    """Redact secrets/PII and strip exfil links from LLM output.

    Returns (scrubbed_text, findings) where findings are human-readable reasons.
    Raises nothing: any detector failure degrades to skipping that detector.
    """
    findings: list[str] = []
    if not isinstance(output, str):
        output = str(output)

    if check_canary(output, canary):
        findings.append("canary token present in output")
        return output, findings

    # 1. Markdown exfil stripping.
    try:
        output, removed = _strip_markdown_exfil(output)
        for r in removed:
            findings.append(f"removed suspicious markdown: {r[:80]}")
    except Exception as exc:  # noqa: BLE001
        logger.warning("outbound: markdown strip failed: %s", exc)

    # 2. Built-in regex redaction (the floor; always runs).
    for name, pattern in _DETECTORS:
        try:
            output, n = pattern.subn(_REDACTED, output)
            if n:
                findings.append(f"redacted {n} {name}")
        except Exception as exc:  # noqa: BLE001
            logger.warning("outbound: %s detector failed: %s", name, exc)

    try:
        output, n = _redact_cards(output)
        if n:
            findings.append(f"redacted {n} credit card(s)")
    except Exception as exc:  # noqa: BLE001
        logger.warning("outbound: card detector failed: %s", exc)

    # 3. Presidio pass for the long tail (names, addresses, ...).
    analyzer = _presidio.get()
    if analyzer is not None:
        try:
            results = analyzer.analyze(text=output, language="en")
            # Redact from the end so offsets stay valid.
            for r in sorted(results, key=lambda x: x.start, reverse=True):
                if r.score >= 0.4:
                    output = output[: r.start] + _REDACTED + output[r.end :]
            if results:
                findings.append(f"presidio redacted {len(results)} entity span(s)")
        except Exception as exc:  # noqa: BLE001
            logger.warning("outbound: presidio analysis failed: %s", exc)

    return output, findings
