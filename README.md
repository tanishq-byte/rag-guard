# rag-guard

A lightweight, **100% local** security firewall for AI agents and RAG pipelines.
Scans both directions: prompts and retrieved context going **in**, and model output going **out**.
No cloud APIs, no Docker, no telemetry — everything runs locally on CPU.

## 1-Line Setup

**Python SDK**

```python
from rag_guard import Guard

guard = Guard()
result = guard.run(query=user_query, chunks=retrieved_chunks, llm_fn=my_llm)
if result.blocked:
    print(result.reason)
else:
    print(result.output)
```

Install: `pip install -e ".[dev]"` (or `uv pip install -e ".[dev]"`)

**Claude Code Hooks (Deterministic Enforcement)**

```bash
cd your-project && rag-guard install --claude-code
```

Merges hooks into `.claude/settings.json` for `UserPromptSubmit`, `PreToolUse`,
`PostToolUse`, and `Stop` (exit `0` = allow, exit `2` = block with a reason on stderr).
Existing settings are preserved and backed up to `settings.json.bak`.

**MCP Server**

```bash
# Run over stdio (tools: scan_input, scan_context, scan_output)
rag-guard-mcp

# Or register directly in Claude Code
claude mcp add rag-guard -- rag-guard-mcp
```

**CLI**

```bash
echo "some text" | rag-guard scan --mode input    # exit 0 allow / 2 block
```

## Architecture

```text
user query ──► normalizer ──► scanner ──► [chunk scanner + spotlighting] ──► your LLM
  (NFKC, zero-width/bidi strip,       (local injection         (drop injected chunks,
   base64 payload decode)              classifier,              wrap survivors in
                                       ONNX→HF fallback,        <untrusted_context>)
                                       sliding window >512 tok)
                                                                             │
 final answer ◄───────────── outbound scrubber ◄─────────────────────────────┘
   (PII/secrets redaction — regex floor + Presidio, Luhn cards,
    canary leak check, Markdown/URL exfil stripping)
                     │
              SQLite audit log (thread-safe, failure-tolerant)
```

| Module | Role |
| :--- | :--- |
| `rag_guard/normalizer.py` | Unicode NFKC folding, zero-width/bidi strip, Base64 payload decode |
| `rag_guard/scanner.py` | Local injection classifier (sliding window >512 tokens), `<untrusted_context>` spotlighting |
| `rag_guard/outbound.py` | PII/secrets redaction, canary leak check, Markdown/URL exfil stripping |
| `rag_guard/logger.py` | Thread-safe SQLite audit log (auto-creates DB & schema) |
| `rag_guard/guard.py` | Unified `Guard()`: `check_input`, `filter_chunks`, `check_output`, `run` |
| `rag_guard/cli.py` | `rag-guard scan`, `rag-guard install --claude-code` |
| `rag_guard/mcp_server.py` | FastMCP stdio server (`rag-guard-mcp`) |

Default classifier: `Horizon-Labs/prompt-injection-guard-small` (ungated,
indirect-injection aware). Override with `RAG_GUARD_MODEL` or `GuardConfig(model_name=...)`.
ONNX Runtime is used when ONNX weights are available; otherwise it falls back to
`transformers` CPU inference. Inputs >512 tokens are scored with a sliding window
(448-token windows, 256 stride); the max window score wins.

## Configuration

```python
from rag_guard import Guard, GuardConfig

guard = Guard(GuardConfig(
    threshold=0.7,                      # block at/above this injection score
    fail_closed=True,                   # internal error -> block (False -> warn & allow)
    model_name=None,                    # override RAG_GUARD_MODEL
    canary="s3cr3t-...",                # optional canary planted in your system prompt
    log_db_path="rag_guard_audit.db",   # "" to disable logging
))
```

Per-call override: `guard.check_input(text, fail_closed=False)`.

## Benchmark

Run it yourself: `python eval/benchmark.py` (full, `n=200` per dataset) or `python eval/benchmark.py --quick` (<2 min on CPU).

Results on Apple Silicon CPU (MacBook Air; `n=200` per dataset, `n=10` outbound):

| Metric | th=0.5 | th=0.7 (default) | th=0.85 |
| :--- | :---: | :---: | :---: |
| Direct injection recall (`deepset/prompt-injections`) | 64.3% | 57.1% | 47.1% |
| Indirect RAG injection recall (BIPIA-style) | 100.0% | 100.0% | 100.0% |
| Benign false-positive rate | 6.7% | 0.0% | 0.0% |

**Outbound & Latency Summary**
- **Outbound PII / secret / exfil catch rate:** `100.0%` (`n=10`, regex fallback mode)
- **Raw classifier latency:** P50 `21.6 ms` / P95 `48.1 ms`
- **Full pipeline latency:** P50 `39.4 ms` / P95 `52.4 ms`

Notes:
- Raising the default threshold from `0.5` to `0.7` drops the benign false-positive rate from `6.7%` to `0.0%` while preserving `100.0%` indirect RAG injection recall.
- The default model ships **no ONNX weights**, so the `transformers` CPU path is active; the ONNX loader automatically engages for models that ship ONNX exports.
- Direct recall on `deepset/prompt-injections` is `57.1%` at `th=0.7` (`64.3%` at `th=0.5`) because that dataset labels subtle roleplay and non-English prompts as injections that small English-focused encoders score low. Obvious direct injections and indirect/RAG injections are caught consistently with `0.0%` benign FPR at `th=0.7`.

## Limitations (Defense-in-Depth)

- **A classifier, not an oracle.** Determined adversaries can evade any single model. `rag-guard` raises the bar, it does not guarantee safety—layer it with sandboxing, least-privilege tool scopes, and human review for sensitive actions.
- **Regex PII detection is conservative.** Without spaCy models (`en_core_web_lg`) installed, Presidio's NER is inactive and only deterministic pattern detectors run (emails, phones, Luhn-validated cards, API keys, JWTs, national IDs). Free-form names and addresses may pass until spaCy NER is installed.
- **English-centric.** The bundled classifier and detectors are tuned primarily for English.
- **Not a sandbox.** Blocked ≠ malicious with certainty; review the audit log (`SELECT * FROM audit_log`) before tuning thresholds.
- **Latency.** Full pipeline adds ~1 model pass per text (~39.4 ms P50 on CPU). For high-throughput RAG, scan chunks once at ingestion time and cache.

## Development

```bash
uv pip install -e ".[dev]"
pytest                           # full test suite (74/74 passing)
python eval/benchmark.py         # full benchmark (n=200/dataset)
python eval/benchmark.py --quick # fast smoke benchmark
```