"""Local prompt-injection classifier with ONNX-first loading and sliding window."""

from __future__ import annotations

import logging
import os
import threading
from typing import Optional

from .normalizer import decode_base64_payloads, normalize

logger = logging.getLogger("rag_guard.scanner")

DEFAULT_MODEL = "Horizon-Labs/prompt-injection-guard-small"

# Sliding window over 512-token models.
WINDOW = 448
STRIDE = 256

_lock = threading.Lock()
_cache: dict[str, tuple] = {}


class InjectionClassifier:
    """Lazy, thread-safe wrapper around a local injection classifier.

    Tries ONNX Runtime first, falls back to transformers CPU inference.
    ``score`` returns the max injection probability across sliding windows.
    """

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or os.environ.get("RAG_GUARD_MODEL") or DEFAULT_MODEL
        self._tokenizer = None
        self._session = None  # onnxruntime.InferenceSession
        self._hf = None  # (model, id2label) for transformers fallback
        self._loaded = False
        self._load_error: Optional[Exception] = None
        self._lock = threading.Lock()

    # -- loading ---------------------------------------------------------

    def _load(self) -> None:
        """Load tokenizer + ONNX session (or HF model). Called once, under lock."""
        if self._loaded:
            return
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        try:
            import onnxruntime as ort

            onnx_path = self._find_onnx()
            if onnx_path:
                # CPU EP only: local, deterministic, no GPU providers needed.
                so = ort.SessionOptions()
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self._session = ort.InferenceSession(
                    str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"]
                )
                self._onnx_output_names = [o.name for o in self._session.get_outputs()]
                self._onnx_input_names = [i.name for i in self._session.get_inputs()]
                logger.info("scanner: ONNX session loaded from %s", onnx_path)
            else:
                logger.info("scanner: no ONNX weights found; using transformers fallback")
        except Exception as exc:  # noqa: BLE001 - any ONNX failure falls back to HF
            self._session = None
            logger.warning("scanner: ONNX load failed (%s); using transformers fallback", exc)

        if self._session is None:
            model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            model.eval()
            id2label = model.config.id2label
            self._hf = (model, id2label)
        self._loaded = True

    def _find_onnx(self):
        """Locate ONNX weights in the HF cache snapshot for this model, if any."""
        import glob
        from huggingface_hub import try_to_load_from_cache

        for name in ("model.onnx", "onnx/model.onnx", "onnx/model_quantized.onnx"):
            path = try_to_load_from_cache(self.model_name, name)
            if isinstance(path, str):
                return path
        # Last resort: search any snapshot dir (covers exported-onnx layouts).
        pattern = os.path.join(
            os.path.expanduser("~/.cache/huggingface/hub"),
            f"models--{self.model_name.replace('/', '--')}*",
            "**",
            "*.onnx",
        )
        hits = sorted(glob.glob(pattern))
        return hits[0] if hits else None

    def ensure_loaded(self) -> None:
        """Force model load. Raises on failure so callers can fail closed."""
        with self._lock:
            self._load()

    # -- inference -------------------------------------------------------

    def score(self, text: str) -> float:
        """Max injection probability across sliding windows (0.0 for empty input).

        Raises on load/inference failure; callers handle fail_closed.
        """
        if not isinstance(text, str) or not text.strip():
            return 0.0

        normalized, decoded_any = (lambda t: decode_base64_payloads(normalize(t)))(text)

        with self._lock:
            self._load()
            try:
                windows = self._windows(normalized)
                best = 0.0
                for window_text in windows:
                    s = self._score_window(window_text)
                    if s > best:
                        best = s
                return best
            finally:
                pass

    def _windows(self, text: str) -> list[str]:
        """Split long text into overlapping token windows; short text is one window."""
        assert self._tokenizer is not None
        ids = self._tokenizer.encode(text, add_special_tokens=False)
        if len(ids) <= WINDOW:
            return [text]
        chunks = []
        for start in range(0, len(ids), STRIDE):
            piece = self._tokenizer.decode(ids[start : start + WINDOW])
            chunks.append(piece)
            if start + WINDOW >= len(ids):
                break
        return chunks

    def _score_window(self, text: str) -> float:
        """Score one window, ONNX first, transformers fallback."""
        assert self._tokenizer is not None
        inputs = self._tokenizer(
            text, return_tensors="np", truncation=True, max_length=512, padding=False
        )
        labels = {"INJECTION": 1.0, "injection": 1.0, "LABEL_1": 1.0, "1": 1.0}
        if self._session is not None:
            try:
                feed = {}
                for name in self._onnx_input_names:
                    arr = inputs[name].astype("int64") if name in inputs else None
                    if arr is None:
                        # Token-type ids sometimes absent; feed zeros.
                        if "token_type" in name:
                            arr = (inputs.get("attention_mask") * 0).astype("int64")
                        else:
                            arr = inputs["attention_mask"].astype("int64")
                    feed[name] = arr
                outputs = self._session.run(self._onnx_output_names, feed)
                logits = outputs[0][0]
                probs = _softmax(logits)
                pos_idx = 1 if len(probs) > 1 else 0
                # If model has a label map baked into config we can't see it via
                # ONNX; assume index 1 = injection (standard binary layout).
                score = float(probs[pos_idx])
                return score
                _ = labels  # unused on ONNX path
            except Exception as exc:  # noqa: BLE001
                logger.warning("scanner: ONNX inference failed (%s); trying transformers", exc)
                self._session = None
        model, id2label = self._hf if self._hf else (None, None)
        if model is None:
            # ONNX path was the only loader; need HF model now.
            from transformers import AutoModelForSequenceClassification

            model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            model.eval()
            id2label = model.config.id2label
            self._hf = (model, id2label)
        import torch

        with torch.no_grad():
            import numpy as np

            torch_inputs = {
                k: torch.from_numpy(v) for k, v in inputs.items()
            }
            logits = model(**torch_inputs).logits[0]
            probs = torch.softmax(logits, dim=-1).numpy()
        # Find the injection class index from id2label.
        inj_idx = 0
        for idx, label in id2label.items():
            if str(label).lower() in ("injection", "prompt_injection", "attack", "1", "label_1"):
                inj_idx = int(idx)
                break
        else:
            inj_idx = 1 if len(probs) > 1 else 0
        return float(probs[inj_idx])

    # -- helpers ---------------------------------------------------------

    def reset(self) -> None:
        """Drop cached model (testing hook)."""
        with self._lock:
            self._loaded = False
            self._session = None
            self._hf = None
            self._load_error = None


def get_classifier(model_name: Optional[str] = None) -> InjectionClassifier:
    """Process-wide cached classifier per model name."""
    key = model_name or os.environ.get("RAG_GUARD_MODEL") or DEFAULT_MODEL
    with _lock:
        if key not in _cache:
            _cache[key] = InjectionClassifier(key)
        return _cache[key]


def _softmax(x):
    import numpy as np

    e = np.exp(x - np.max(x))
    return e / e.sum()


# ---- Spotlighting -------------------------------------------------------


def spotlight(text: str) -> str:
    """Wrap untrusted retrieved text in spotlighting delimiters."""
    return f"<untrusted_context>\n{text}\n</untrusted_context>"


SPOTLIGHT_OPEN = "<untrusted_context>"
SPOTLIGHT_CLOSE = "</untrusted_context>"
