"""Unicode normalization + obfuscation stripping. Runs before all scanning."""

from __future__ import annotations

import base64
import binascii
import re
import unicodedata

# Zero-width and bidi control characters used to hide/bypass detection.
_INVISIBLE_RE = re.compile(
    "[\u200b\u200c\u200d\u2060\ufeff\u00ad"  # zero-width, BOM, soft hyphen
    "\u202a-\u202e\u2066-\u2069]"  # bidi embedding/override/isolate
)

# Contiguous runs of base64 alphabet chars. Whitespace-split b64 (wrapped lines)
# is not covered — rare in prompt-injection payloads.
_B64_SEGMENT_RE = re.compile(r"[A-Za-z0-9+/=]{16,}")


def normalize(text: str) -> str:
    """NFKC-fold, strip invisible/bidi chars. Raises nothing; falls back to raw on odd input."""
    if not isinstance(text, str):
        text = str(text)
    try:
        folded = unicodedata.normalize("NFKC", text)
        return _INVISIBLE_RE.sub("", folded)
    except Exception:  # pragma: no cover - defensive
        return text


def decode_base64_payloads(text: str) -> tuple[str, bool]:
    """Find base64-looking segments, decode any that yields printable text.

    Returns (text_with_decoded_payloads_appended, decoded_any).
    Decoded payloads are appended (clearly marked) so the scanner sees them; the
    original text is preserved for downstream use.
    """
    decoded_any = False
    extras: list[str] = []
    seen: set[str] = set()

    for match in _B64_SEGMENT_RE.finditer(text):
        candidate = re.sub(r"\s+", "", match.group(0))
        # Need a plausible b64 body: len>=8, not all same char, not a plain word.
        if len(candidate) < 8 or len(set(candidate)) < 4:
            continue
        if candidate in seen:
            continue
        seen.add(candidate)
        try:
            padded = candidate + "=" * (-len(candidate) % 4)
            raw = base64.b64decode(padded, validate=True)
            decoded = raw.decode("utf-8")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            continue
        # Only keep payloads that look like human-readable text (likely instructions).
        printable = sum(ch.isprintable() or ch.isspace() for ch in decoded)
        if decoded and printable / len(decoded) > 0.9 and any(ch.isalpha() for ch in decoded):
            extras.append(decoded)
            decoded_any = True

    if extras:
        return text + "\n" + "\n".join(f"[decoded: {e}]" for e in extras), True
    return text, False
