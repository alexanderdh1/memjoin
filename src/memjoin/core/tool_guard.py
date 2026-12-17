"""Which tool calls the consolidator agent may make (design chunk 9, "Tools").

A plugin agent can't be limited to some Bash commands in its settings, so a plugin PreToolUse
hook asks `guard` about every Bash call in every session. Rules (owner, 2026-11-01, narrowed
after the cycle 12 spike, 2026-11-02):
- Only a call whose `agent_type` is exactly the guarded agent is checked against the
  consolidator's list. Every other call passes, including one with an `agent_id` but no usable
  `agent_type`: the hook runs in all the user's sessions, and blocking those would break
  ordinary work. One exception (owner D-024, 2026-11-13): any caller's command that runs
  `memjoin estimate`, `stats` or `todo-time` is refused, since calibration and measured time
  stay out of Claude's context; the user runs them with `!`. Likewise `memjoin timed`
  (phase 5): hand times are the user's own clock readings, never Claude's.
  Both also when `ssh` runs them on another machine (plan 0015, slice 1).
- Input that can't be read at all (not UTF-8, not a JSON object, nested too deeply) blocks,
  because the caller can't be told apart.
- The guarded agent may use only Bash, and only three commands: `memjoin consolidate next`;
  `memjoin consolidate show r7 --page 2`, exactly as a page's footer prints it (cycle 13a:
  a batch is printed in pages); and `memjoin consolidate apply` fed by a heredoc with a
  quoted delimiter (the agent has no Write tool; a quoted delimiter means bash expands
  nothing in the body).

The grammar follows bash, not Python: lines end only at `\\n`, so every other control
character (and U+2028/U+2029) is refused; patterns are full matches. `guard` never raises,
since only a "block" exit stops a call and a crash would let it through.

Stdlib only: the hook entry point imports this on every Bash call.
"""

import json
import re
from typing import Any

UNREADABLE = (
    "memjoin guard: unreadable hook input, so this tool call was blocked. "
    "If this keeps happening, disable the memjoin plugin (/plugin)."
)
NOT_ALLOWED = (
    "memjoin guard: the consolidator may only run `memjoin consolidate next`, "
    "`memjoin consolidate show r7 --page 2` as a page's last line says, or "
    "`memjoin consolidate apply <<'EOF'` with the change list, then a last line `EOF`. "
    "Nothing else, no other tools."
)

TIME_READ = (
    "memjoin guard: calibrated estimates, the scoreboard and measured task time stay out of "
    "Claude's context, so its own estimates aren't anchored. The user can run it: type "
    "`! memjoin stats` (or the command) in the prompt."
)
HAND_TIME = (
    "memjoin guard: hand times are the user's own clock readings, so Claude doesn't note or "
    "see them. The user runs `memjoin timed t7 14:05 15:10` and `memjoin time-check` in "
    "their own terminal (a `!` command's output reaches Claude)."
)
# `memjoin estimate | stats | todo-time` (or `timed`, `time-check`) in command position: at
# the start, after `;`, `&`, `|`, `(`, `$(` or a newline, maybe after `uv run`-like wrappers
# and a path.
# A mention in text (a `git commit -m` message, a `grep` pattern, Markdown in a heredoc: a
# backtick is no command position, it blocked doc edits) passes. An accident guard, not a
# boundary: a wrapped call (`python -c`) gets through (owner D-024).
# The same over `ssh` (plan 0015): what it runs on the other machine is checked by these rules.
_POSITION = (
    r"(?:^|[;&|(\n]|\$\()[ \t]*"
    r"(?:(?:uv[ \t]+run|uvx|exec|env|time|command|sudo|nohup|nice)[ \t]+(?:-\S+[ \t]+)*)*"
    r"(?:[^\s;&|()`'\"]*[\\/])?"
)
_COMMAND_START = _POSITION + r"memjoin(?:\.exe)?[ \t]+"
_TIME_COMMAND = re.compile(_COMMAND_START + r"(?:estimate|stats|todo-time)(?![\w-])", re.I)
_HAND_COMMAND = re.compile(_COMMAND_START + r"(?:timed|time-check)(?![\w-])", re.I)
_SSH = re.compile(_POSITION + r"ssh(?:\.exe)?(?=[ \t])", re.I)
_SSH_VALUED = frozenset("BbcDEeFIiJLlmOopQRSWw")  # its options that take a value (ssh(1))
_SSH_HOPS = 5  # an ssh inside an ssh is followed this far
_SSH_MAX = 20_000  # characters read of one ssh command: the scan runs on every Bash call
_SSH_TEXTS = 50  # remote texts followed per hop: heredocs in heredocs would multiply them
_SSH_END = re.compile(r"(?<![<>])&|[;|)\n]")  # not the `&` of `2>&1`
_SHELL = re.compile(r"(?:\S*/)?(?:ba|z|da|k)?sh(?:[ \t]+-(?:s|-|l|ls|sl))*")  # reads its stdin
# A shell that another machine starts with a command in its words (`bash -lc '…'`).
_SHELL_RUNS = re.compile(
    _POSITION + r"(?:(?:ba|z|da|k)?sh|powershell(?:\.exe)?|pwsh)"
    r"(?:[ \t]+-[^\s'\"]+)*?[ \t]+-(?:[a-z]*c|command)[ \t]+",
    re.I,
)
_CONTROL = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f\u2028\u2029]")
_NEXT = re.compile(r"memjoin[ \t]+consolidate[ \t]+next")
_SHOW = re.compile(
    r"memjoin[ \t]+consolidate[ \t]+show[ \t]+r[1-9][0-9]{0,8}[ \t]+--page[ \t]+[1-9][0-9]{0,8}"
)
_APPLY = re.compile(
    r"memjoin[ \t]+consolidate[ \t]+apply[ \t]*<<[ \t]*(['\"])([A-Za-z_][A-Za-z0-9_]{0,30})\1"
)


def guard(payload: bytes, agent: str) -> str | None:
    """Deny reason for one PreToolUse payload, or None to allow. `agent` is the guarded
    `agent_type` (from the hook's args, so core doesn't hard-code the plugin's name)."""
    try:
        data = _load(payload)
    except Exception:
        return UNREADABLE
    if data.get("agent_type") != agent:
        try:
            command = _command(data.get("tool_input"))
        except Exception:
            return None  # no command to read: other tools and odd inputs pass, as before
        try:
            if reads_time(command):
                return TIME_READ
            return HAND_TIME if notes_hand_time(command) else None
        except Exception:
            return None  # an accident guard: its own bug must not block Bash in every session
    try:
        allowed = data.get("tool_name") == "Bash" and is_consolidate_command(
            _command(data.get("tool_input"))
        )
    except Exception:
        allowed = False
    return None if allowed else NOT_ALLOWED


def reads_time(command: str) -> bool:
    """Whether a Bash or PowerShell command runs one of memjoin's time reads. A heredoc's
    body is text, not commands, so it is left out (doc and commit edits write such lines).
    Known gaps, fine for an accident guard: a wrapper option with a value (`uv run --project
    . memjoin stats`), `FOO=1 memjoin stats`, a quoted path, `python -m memjoin`."""
    return _runs(_TIME_COMMAND, command)


def notes_hand_time(command: str) -> bool:
    """Whether a command runs `memjoin timed`, by the same rules as `reads_time`."""
    return _runs(_HAND_COMMAND, command)


def _runs(pattern: re.Pattern[str], command: str) -> bool:
    """Whether `pattern` is in command position, here or on a machine reached with `ssh`."""
    texts = [command]
    for _ in range(_SSH_HOPS + 1):
        if any(pattern.search(_without_quotes(_without_heredocs(text))) for text in texts):
            return True
        remote = [found for text in texts for found in _over_ssh(text)]
        texts = [*remote, *(run for text in remote for run in _in_shell(text))][:_SSH_TEXTS]
        if not texts:
            break
    return False


def _in_shell(command: str) -> list[str]:
    """What each shell in the command is told to run: one quoted word, or, since ssh drops the
    quotes of this side, the rest. Again for a shell in a shell."""
    found: list[str] = []
    waiting = [command]
    while waiting and len(found) < _SSH_HOPS:
        text = waiting.pop()[:_SSH_MAX]
        bare = _QUOTED.sub(lambda m: "'" + "_" * (len(m[0]) - 2) + "'", text)
        for match in _SHELL_RUNS.finditer(bare):
            quoted = _QUOTED.match(text, match.end())
            end = _SSH_END.search(bare, match.end())
            rest = text[match.end() : end.start() if end else len(text)]
            script = rest if quoted is None else quoted[0][1:-1].replace('\\"', '"')
            found.append(script)
            waiting.append(script)
    return found


def _over_ssh(command: str) -> list[str]:
    """What each `ssh` in the command runs on the other machine: its words after the host,
    joined with spaces as ssh does, and the body of a heredoc that a shell there reads.
    Known gaps: text piped into ssh or given as `<<<`, what a script there runs, and other ways
    to another machine (`wsl`, `docker exec`)."""
    if "ssh" not in command.lower():
        return []
    import shlex  # only here: this module is loaded for every Bash call

    text, bodies = _split_heredocs(command.replace("\\\n", "  "))  # a continued line is one
    bare = _QUOTED.sub(lambda m: "'" + "_" * (len(m[0]) - 2) + "'", text)  # offsets stay
    found = []
    for match in _SSH.finditer(bare):
        end = _SSH_END.search(bare, match.end())
        stop = min(end.start() if end else len(text), match.end() + _SSH_MAX)
        segment = text[match.end() : stop]
        try:
            words = shlex.split(segment)
        except ValueError:  # an unclosed quote: read it as well as possible
            words = segment.replace("'", " ").replace('"', " ").split()
        remote = " ".join(_remote_words(words))
        if remote:
            found.append(remote)
        if _HEREDOC.search(segment) and (not remote or _SHELL.fullmatch(remote)):
            found.append(bodies.get(text.count("\n", 0, stop), ""))
    return list(dict.fromkeys(found))


def _remote_words(words: list[str]) -> list[str]:
    """The words after ssh's own options and host, without redirections."""
    kept = []
    skip = False
    for word in words:
        if skip:
            skip = False
        elif re.match(r"\d?(?:<<-?|>>|<|>)", word):
            skip = re.fullmatch(r"\d?(?:<<-?|>>|<|>)", word) is not None  # its target follows
        else:
            kept.append(word)
    host = False
    at = 0
    while at < len(kept):
        word = kept[at]
        if word == "--":
            at += 1
            if host:
                break
        elif word.startswith("-") and len(word) > 1:
            letters = word[1:]
            valued = next((i for i, c in enumerate(letters) if c in _SSH_VALUED), None)
            # the value is the rest of the word, or the next word when nothing is left
            at += 2 if valued == len(letters) - 1 else 1
        elif host:
            break
        else:
            host = True
            at += 1
    return kept[at:]


# Quoted text, PowerShell here-strings first (they span lines): a mention there is no
# command (second re-hunt, B.R2.1: `git commit -m "… (memjoin stats …)"` was refused).
_QUOTED = re.compile(r"""@'.*?'@|@".*?"@|'[^']*'|"(?:[^"\\]|\\.)*\"""", re.DOTALL)


def _without_quotes(command: str) -> str:
    """The command with every quoted span emptied, so only unquoted words can be a command.
    A command substituted inside double quotes (`"$(memjoin stats)"`) passes too: an
    accident guard's known gap."""
    return _QUOTED.sub("''", command)


_HEREDOC = re.compile(r"<<-?[ \t]*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")


def _without_heredocs(command: str) -> str:
    """The command with every heredoc body dropped (from the line after `<<WORD` up to and
    including the line that is `WORD`; an unclosed one runs to the end)."""
    return _split_heredocs(command)[0]


def _split_heredocs(command: str) -> tuple[str, dict[int, str]]:
    """The command without its heredoc bodies, and each body by the number (from 0) of the
    kept line that opens it."""
    out: list[str] = []
    bodies: dict[int, list[str]] = {}
    ending: str | None = None
    for line in command.split("\n"):
        if ending is not None:
            if line.strip() == ending:
                ending = None
            else:
                bodies[len(out) - 1].append(line)
            continue
        out.append(line)
        match = _HEREDOC.search(line)
        if match is not None:
            ending = match[2]
            bodies[len(out) - 1] = []
    return "\n".join(out), {number: "\n".join(body) for number, body in bodies.items()}


def is_consolidate_command(command: str) -> bool:
    """True for exactly the three commands the consolidator needs (see the module doc)."""
    if _CONTROL.search(command):
        return False
    one_line = command.strip(" \t\n")
    if _NEXT.fullmatch(one_line) or _SHOW.fullmatch(one_line):
        return True
    first, *rest = command.lstrip(" \t\n").rstrip("\n").split("\n")
    match = _APPLY.fullmatch(first)
    if match is None or not rest:
        return False
    return rest.index(match[2]) == len(rest) - 1 if match[2] in rest else False


def _load(payload: bytes) -> dict[str, Any]:
    data = json.loads(payload.decode("utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("not a JSON object")
    return data


def _command(tool_input: object) -> str:
    command = tool_input.get("command") if isinstance(tool_input, dict) else None
    if not isinstance(command, str):
        raise ValueError("no command")
    return command
