"""CLI: ``rag-guard scan`` (hook-compatible) and ``rag-guard install --claude-code``."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

HOOK_COMMAND = "rag-guard scan"

# Hook event -> extraction key in the Claude Code hook payload.
_EVENT_KEYS = {
    "UserPromptSubmit": "prompt",
    "PreToolUse": "tool_input",
    "PostToolUse": "tool_response",
    "Stop": "last_assistant_message",
}


def _extract_text(payload: dict) -> str:
    """Pull the text field for the hook event; never raises on unknown shapes."""
    if not isinstance(payload, dict):
        return ""
    event = payload.get("hook_event_name", "")
    key = _EVENT_KEYS.get(event)
    if key:
        val = payload.get(key)
        if isinstance(val, str):
            return val
        # tool_input/tool_response may be nested objects; stringify deterministically.
        if val is not None:
            return json.dumps(val)
    # Fallback: first string field of common names.
    for k in ("prompt", "tool_input", "tool_response", "last_assistant_message", "text", "input"):
        v = payload.get(k)
        if isinstance(v, str):
            return v
    if isinstance(payload.get("tool_input"), dict):
        return json.dumps(payload["tool_input"])
    return ""


def _scan_stdin(mode: str, threshold: float, fail_closed: bool) -> int:
    raw = sys.stdin.read()
    text = raw
    try:
        payload = json.loads(raw)
        text = _extract_text(payload)
        if not text.strip():
            text = raw  # valid JSON but no recognizable text field: scan it raw
    except (json.JSONDecodeError, ValueError):
        pass  # treat as raw text
    except Exception:
        text = ""

    from .guard import Guard
    from .types import GuardConfig

    guard = Guard(
        GuardConfig(threshold=threshold, fail_closed=fail_closed, log_db_path="")
    )
    try:
        if mode == "input":
            result = guard.check_input(text)
        elif mode == "context":
            # Chunks arrive as JSON list or one big text blob split on blank lines.
            chunks = text
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    chunks = parsed
                elif isinstance(parsed, dict) and isinstance(parsed.get("chunks"), list):
                    chunks = parsed["chunks"]
            except (json.JSONDecodeError, ValueError):
                pass
            if isinstance(chunks, list):
                filt = guard.filter_chunks(chunks, wrap=False)
                # Standalone context scan: any injected chunk blocks the hook.
                # (In the Guard.run() pipeline they are merely dropped.)
                if filt.blocked or not filt.allowed:
                    print(
                        f"rag-guard: {filt.reason or f'{len(filt.blocked)} injected chunk(s)'}",
                        file=sys.stderr,
                    )
                    return 2
                print("allowed", file=sys.stderr)
                return 0
            result = guard.check_input(text)
        else:  # output
            result = guard.check_output(text)
            if result.reason and result.reason not in ("clean", "allowed"):
                print(f"rag-guard: {result.reason}", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 - hook must never crash the session
        if fail_closed:
            print(f"rag-guard: internal error, failing closed: {exc}", file=sys.stderr)
            return 2
        print(f"rag-guard: internal error, failing open: {exc}", file=sys.stderr)
        return 0

    if not result.allowed:
        print(f"rag-guard: {result.reason}", file=sys.stderr)
        return 2
    print("allowed", file=sys.stderr)
    return 0


def _install_claude_code() -> int:
    """Merge rag-guard hooks into .claude/settings.json (idempotent, with .bak)."""
    settings_path = Path.cwd() / ".claude" / "settings.json"

    settings: dict = {}
    existing_text = "{}"
    if settings_path.exists():
        existing_text = settings_path.read_text()
        try:
            parsed = json.loads(existing_text)
            if isinstance(parsed, dict):
                settings = parsed
        except (json.JSONDecodeError, ValueError):
            backup = settings_path.with_suffix(".json.bak")
            backup.write_text(existing_text)
            print(f"rag-guard: existing settings invalid; backed up to {backup}", file=sys.stderr)
            settings = {}

    # Backup whenever we're about to change a file that exists.
    if settings_path.exists():
        backup = settings_path.with_suffix(".json.bak")
        if not backup.exists():
            shutil.copy2(settings_path, backup)

    hooks = settings.setdefault("hooks", {})
    if not isinstance(hooks, dict):
        print("rag-guard: settings.json 'hooks' is not an object; aborting", file=sys.stderr)
        return 1

    matcher_pre = {"matcher": "*", "hooks": [{"type": "command", "command": f"{HOOK_COMMAND} --mode context"}]}

    event_configs = {
        "UserPromptSubmit": [{"hooks": [{"type": "command", "command": f"{HOOK_COMMAND} --mode input"}]}],
        "PreToolUse": [matcher_pre],
        "PostToolUse": [{"hooks": [{"type": "command", "command": f"{HOOK_COMMAND} --mode output"}]}],
        "Stop": [{"hooks": [{"type": "command", "command": f"{HOOK_COMMAND} --mode output"}]}],
    }

    def _entry_has_rag_guard(entry: dict) -> bool:
        """True if a hook entry (or one of its commands) already runs rag-guard."""
        if not isinstance(entry, dict):
            return False
        if HOOK_COMMAND in json.dumps(entry.get("hooks", [])):
            return True
        # Flat legacy shape: {"type": "command", "command": "rag-guard scan ..."}
        return HOOK_COMMAND in str(entry.get("command", ""))

    added = 0
    for event, new_entries in event_configs.items():
        existing = hooks.setdefault(event, [])
        if not isinstance(existing, list):
            continue
        for entry in new_entries:
            if not any(_entry_has_rag_guard(e) for e in existing):
                existing.append(entry)
                added += 1

    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(json.dumps(settings, indent=2) + "\n")
    print(f"rag-guard: installed {added} hook(s) into {settings_path}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag-guard")
    sub = parser.add_subparsers(dest="command", required=True)

    scan_p = sub.add_parser("scan", help="Scan text/hook JSON from stdin (exit 0 allow, 2 block)")
    scan_p.add_argument("--mode", choices=["input", "context", "output"], default="input")
    scan_p.add_argument("--threshold", type=float, default=0.7)
    scan_p.add_argument("--fail-open", action="store_true")

    inst_p = sub.add_parser("install", help="Install Claude Code hooks")
    inst_p.add_argument("--claude-code", action="store_true", required=True)

    args = parser.parse_args(argv)

    if args.command == "scan":
        return _scan_stdin(args.mode, args.threshold, not args.fail_open)
    if args.command == "install":
        if not args.claude_code:
            print("rag-guard: install requires --claude-code", file=sys.stderr)
            return 1
        return _install_claude_code()
    return 1


if __name__ == "__main__":
    sys.exit(main())
