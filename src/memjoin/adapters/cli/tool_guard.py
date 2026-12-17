"""`memjoin-guard <agent>`: the consolidator guard's PreToolUse hook (design chunk 9, "Tools";
the rule is `memjoin.core.tool_guard`).

Claude Code blocks a call only on exit 2 (stderr is the reason the model sees); exit 0 with no
output means no decision, and any other exit is a non-blocking error, so the call goes ahead.
So this fails closed: a deny, a misconfigured hook (not exactly one agent name) and any crash
all exit 2, even if writing the reason fails. A crash can't tell callers apart, so it blocks
Bash in every session; the texts say how to get out.

Scope: the plugin's matcher is `Bash|PowerShell` (starting Python on every tool call would be
too slow), so the consolidator's other tools are limited only by its `tools: Bash` frontmatter.
Known gap: a failure before this module runs (the command isn't installed, an import error)
exits non-2 and the call is allowed. An installed script has its own folder on `sys.path`, not
the session's, so a project's own `memjoin` package can't stand in for this one.

Imports only the stdlib and the core rule: it starts on every Bash call, and touches no database.
"""

import contextlib
import sys
from typing import IO

from memjoin.core.tool_guard import guard

BLOCK = 2
INTERNAL_ERROR = (
    "memjoin guard: internal error, so this tool call was blocked. "
    "If this keeps happening, disable the memjoin plugin (/plugin)."
)
MISCONFIGURED = (
    "memjoin guard: misconfigured hook (expects one agent name), so this tool call was "
    "blocked. If this keeps happening, disable the memjoin plugin (/plugin)."
)


def main(argv: list[str], *, stdin: bytes, stderr: IO[str]) -> int:
    """Exit code for one PreToolUse call: 0 allows, 2 blocks with the reason on `stderr`."""
    if len(argv) != 1 or not argv[0]:
        reason: str | None = MISCONFIGURED
    else:
        reason = guard(stdin, argv[0])
    if reason is None:
        return 0
    stderr.write(reason + "\n")
    return BLOCK


def run() -> None:
    code = BLOCK
    try:
        try:
            stdin = sys.stdin.buffer.read()
        except Exception:  # no stdin: an empty payload, which the rule finds unreadable
            stdin = b""
        code = main(sys.argv[1:], stdin=stdin, stderr=sys.stderr)
    except BaseException:  # `code` is still BLOCK: main's return is the last step
        with contextlib.suppress(BaseException):
            sys.stderr.write(INTERNAL_ERROR + "\n")
    sys.exit(code)


if __name__ == "__main__":
    run()
