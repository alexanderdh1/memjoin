"""The `LLMProvider` behind `memjoin consolidate --auto`: one `claude -p` per batch.

On the user's normal login, so no `--bare`, which accepts only an API key (owner, 2026-11-09).
Hooks, plugins, settings, MCP servers, slash commands and tools are off by flags, and nothing
is saved as a session. The batch goes on stdin: it can be far longer than a command line.

A failure is the batch's fault only if another call could end the same way for the same text:
a timeout, or no valid answer. A missing command, no login, limits and API errors are not.
"""

import json
import subprocess
from collections.abc import Callable
from importlib.resources import as_file, files
from pathlib import Path
from typing import Any

from memjoin.core.auto import PROMPT_FILE, Proposal, ProviderFailed, Usage

# Only the shape: every rule on a change is `Applier`'s, which reports each rejected one.
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "run": {"type": "string"},
        "changes": {"type": "array", "items": {"type": "object"}},
    },
    "required": ["run", "changes"],
}
TIMEOUT_MINUTES = 20  # inside the 1 h lease
_BATCH_FAULTS = frozenset({"error_max_structured_output_retries", "error_max_turns"})
_MAX_REASON = 200


class ClaudeProvider:
    model = "sonnet"  # as the consolidator agent

    def __init__(
        self,
        find_command: Callable[[str], str | None],
        run: Callable[..., subprocess.CompletedProcess[bytes]],
        cwd: Path,
    ) -> None:
        self._find = find_command
        self._run = run
        self._cwd = cwd

    def propose(self, batch_text: str, session_id: str) -> Proposal:
        claude = self._find("claude")
        if claude is None:
            raise ProviderFailed("`claude` is not on PATH", batch_fault=False)
        done = self._call(claude, batch_text, session_id)
        data = _parse(done.stdout)
        usage = _usage(data) if data is not None else None
        if done.returncode != 0 or (data is not None and data.get("is_error") is True):
            subtype = data.get("subtype") if data is not None else None
            raise ProviderFailed(
                _reason(data, done.stderr), batch_fault=subtype in _BATCH_FAULTS, usage=usage
            )
        if data is None:
            raise ProviderFailed("claude's answer was not JSON", batch_fault=True)
        change_list = data.get("structured_output")
        if not isinstance(change_list, dict):
            raise ProviderFailed("claude gave no change list", batch_fault=True, usage=usage)
        assert usage is not None
        return Proposal(json.dumps(change_list, ensure_ascii=False), usage)

    def _call(
        self, claude: str, batch_text: str, session_id: str
    ) -> subprocess.CompletedProcess[bytes]:
        with as_file(files("memjoin.core") / PROMPT_FILE) as prompt:
            argv = [
                claude,
                "-p",
                "--safe-mode",
                "--tools",
                "",
                "--strict-mcp-config",
                "--no-session-persistence",
                "--disable-slash-commands",
                "--settings",
                json.dumps({"disableAllHooks": True}),
                "--session-id",
                session_id,
                "--model",
                self.model,
                "--output-format",
                "json",
                "--json-schema",
                json.dumps(SCHEMA),
                "--system-prompt-file",
                str(prompt),
            ]
            try:
                return self._run(
                    argv,
                    input=batch_text.encode("utf-8"),
                    capture_output=True,
                    timeout=TIMEOUT_MINUTES * 60,
                    cwd=self._cwd,
                )
            except subprocess.TimeoutExpired:
                raise ProviderFailed(
                    f"claude timed out after {TIMEOUT_MINUTES} min", batch_fault=True
                ) from None
            except OSError as exc:
                raise ProviderFailed(
                    f"claude could not start ({type(exc).__name__})", batch_fault=False
                ) from None


def _parse(stdout: bytes) -> dict[str, Any] | None:
    try:
        data = json.loads(stdout.decode("utf-8"))
    except ValueError, RecursionError:
        return None
    return data if isinstance(data, dict) else None


def _count(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _usage(data: dict[str, Any]) -> Usage:
    raw = data.get("usage")
    usage = raw if isinstance(raw, dict) else {}
    cost = data.get("total_cost_usd")
    models = data.get("modelUsage")
    return Usage(
        input_tokens=_count(usage.get("input_tokens")),
        cache_created=_count(usage.get("cache_creation_input_tokens")),
        cache_read=_count(usage.get("cache_read_input_tokens")),
        output_tokens=_count(usage.get("output_tokens")),
        list_usd=float(cost) if isinstance(cost, int | float) else None,
        model="+".join(models) if isinstance(models, dict) and models else None,
    )


def _reason(data: dict[str, Any] | None, stderr: bytes) -> str:
    """One line for the owner's terminal, never the log."""
    said = data.get("result") if data is not None else None
    text = said if isinstance(said, str) and said.strip() else stderr.decode("utf-8", "replace")
    return f"claude failed: {' '.join(text.split()) or 'no reason given'}"[:_MAX_REASON]
