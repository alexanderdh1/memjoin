"""`config.toml` in the data dir (design §10 "Setup"). Bad values fall back to defaults.

Reading never raises: problems come back as a list of short notes (no values echoed), so a
hook can log one line and carry on.

One exception fails closed (wave 2, A6.2; owner, 2026-11-12): when the file can't be read
or parsed, or `consolidate.exclude` is invalid, the excluded folders are unknown
(`exclude_known` False), and consolidation refuses until the file is fixed, so an excluded
folder is never consolidated by accident. Everything else still falls back. An unknown key
or table is a note too, and one that is most likely a misplaced exclude list pauses the same
way (wave 2, A6.13).

`[estimates] correct = false` switches the estimate correction off (D-048). Anything but a
bool there, or a file that can't be read, leaves it on: a broken file never switches it off.

`[memory] delivery = "lookup"`, the default since 0.3.2: Claude looks records up itself and the
per-prompt hook pushes only the concepts that the prompt names (decisions, 2026-12-20, item 10,
and 2026-12-22; `core.delivery`). A bad value gives it too. `"push"` sends records with each
prompt; so does a file that can't be read, which may have said so.

`[memory] documents = "titles"` or `"text"`: when Claude reads a document, what the user knows
of the concepts its titles name or its text says often, or its whole text names, is shown
(`core.late`). `"off"`, the default,
is what any other value and a file that can't be read give.
"""

import re
import tomllib
from dataclasses import dataclass
from datetime import tzinfo
from pathlib import Path

from memjoin.core.clock import local_zone
from memjoin.core.errors import InvalidOperation
from memjoin.core.paths import CONFIG_NAME, OUTBOX_NAME, parse_path
from memjoin.core.query import LANGUAGES

DEFAULT_CARD_TOKENS = 1500


@dataclass(frozen=True)
class Config:
    zone: str | None = None  # None = the operating system's zone
    card_max_tokens: int = DEFAULT_CARD_TOKENS
    exclude: tuple[str, ...] = ()  # project folders never consolidated
    languages: tuple[str, ...] = ("en",)  # stopword lists for search (design chunk 7)
    exclude_known: bool = True  # False: consolidation refuses (wave 2, A6.2)
    readable: bool = True
    sends: bool = False  # `[server]`: this PC's memory is on a server (plan 0015)
    server: str | None = None  # the server's name in `~/.ssh/config`; None: not usable
    correct: bool = True  # `[estimates] correct`: the estimate correction is on (D-048)
    lookup: bool = True  # `[memory] delivery = "lookup"`: only named concepts pushed per prompt
    documents: str = "off"  # `[memory] documents`: what of a document Claude reads counts


_KNOWN: dict[str, frozenset[str]] = {
    "time": frozenset({"zone"}),
    "card": frozenset({"max_tokens"}),
    "consolidate": frozenset({"exclude"}),
    "search": frozenset({"languages"}),
    "server": frozenset({"host"}),
    "estimates": frozenset({"correct"}),
    "memory": frozenset({"delivery", "documents"}),
}
_NAME = re.compile(r"[A-Za-z0-9_-]{1,40}")  # a key shown in a note; others aren't quoted
_HOST = re.compile(r"[A-Za-z0-9][A-Za-z0-9._@-]{0,120}")  # never an option of ssh's
MAX_UNKNOWN_NOTES = 5

UNREADABLE = "can't be read (a backslash path needs single quotes or /)"
BAD_EXCLUDE = "consolidate.exclude must be a list of absolute folder paths"
BAD_CORRECT = "estimates.correct must be true or false"
BAD_DELIVERY = 'memory.delivery must be "push" or "lookup"'
BAD_DOCUMENTS = 'memory.documents must be "off", "titles" or "text"'
PAUSED = "consolidation waits until config.toml is fixed (memjoin doctor)"


def load_config(path: Path) -> tuple[Config, list[str]]:
    """The config at `path` (missing file = defaults) and any problems found."""
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8-sig"))  # a BOM too (wave 2, A6.2)
    except FileNotFoundError:
        return Config(), []
    except OSError, UnicodeDecodeError, tomllib.TOMLDecodeError:
        # the CLI prefixes `config.toml: `; a Windows path in double quotes is the usual cause.
        # The parser's message quotes the file, so it is never passed on.
        return Config(exclude_known=False, readable=False, lookup=False), [UNREADABLE]
    problems: list[str] = []
    zone = _section(data, "time", problems).get("zone")
    if zone is not None:
        if not isinstance(zone, str):
            problems.append("time.zone is not text")
            zone = None
        else:
            try:
                local_zone(zone)
            except ValueError:
                problems.append("time.zone is not a known zone")
                zone = None
    tokens = _section(data, "card", problems).get("max_tokens", DEFAULT_CARD_TOKENS)
    if isinstance(tokens, bool) or not isinstance(tokens, int) or not 100 <= tokens <= 1500:
        problems.append("card.max_tokens must be a whole number from 100 to 1500")
        tokens = DEFAULT_CARD_TOKENS
    before = len(problems)
    exclude = _exclude(_section(data, "consolidate", problems).get("exclude", []), problems)
    known = len(problems) == before  # a bad [consolidate] table or list: unknown
    languages = _languages(_section(data, "search", problems).get("languages", ["en"]), problems)
    correct = _section(data, "estimates", problems).get("correct", True)
    if not isinstance(correct, bool):  # never 0 or "false": a bad switch leaves it on
        problems.append(BAD_CORRECT)
        correct = True
    records = _section(data, "memory", problems)
    delivery = records.get("delivery", "lookup")
    if delivery not in ("push", "lookup"):  # `in` compares: a list or a number is neither
        problems.append(BAD_DELIVERY)
        delivery = "lookup"
    documents = records.get("documents", "off")
    if not isinstance(documents, str) or documents not in ("off", "titles", "text"):
        problems.append(BAD_DOCUMENTS)
        documents = "off"
    unknown, misplaced = _unknown(data)
    sends, host = "server" in data, None
    if sends:  # also with a bad name: what happens here must not go to an old memory.db
        host = _section(data, "server", problems).get("host")
        if not isinstance(host, str) or not _HOST.fullmatch(host):
            problems.append("server.host must be a name from ~/.ssh/config")
            host = None
    config = Config(
        zone,
        tokens,
        exclude,
        languages,
        known and not misplaced,
        sends=sends,
        server=host if isinstance(host, str) else None,
        correct=correct,
        lookup=delivery == "lookup",
        documents=documents,
    )
    return config, problems + unknown


def _unknown(data: dict[str, object]) -> tuple[list[str], bool]:
    """One note per unknown table or key (sorted, capped), never its value (wave 2, A6.13:
    `excludes = [...]` was silently ignored). True when one is most likely a misplaced
    exclude list: any unknown key in `[consolidate]`, or one whose name, or a key inside it,
    holds `exclude`. The user believes those folders excluded, so consolidation waits, as for
    an unreadable list (A6.2)."""
    names: set[str] = set()
    misplaced = False
    for key, value in data.items():
        if key not in _KNOWN:
            names.add(_shown(key))
            misplaced |= _mentions_exclude(key, value)
        elif isinstance(value, dict):
            for inner, inner_value in value.items():
                if inner not in _KNOWN[key]:
                    names.add(_shown(key, inner))
                    misplaced |= key == "consolidate" or _mentions_exclude(inner, inner_value)
    notes = sorted(names)
    if len(notes) > MAX_UNKNOWN_NOTES:
        more = len(notes) - MAX_UNKNOWN_NOTES
        notes = [*notes[:MAX_UNKNOWN_NOTES], f"+{more} more unknown settings"]
    return notes, misplaced


def _shown(*parts: str) -> str:
    if all(_NAME.fullmatch(part) for part in parts):
        return f"unknown setting {'.'.join(parts)}"
    return "unknown setting (a key with odd characters)"


def _mentions_exclude(key: str, value: object) -> bool:
    if "exclude" in key.lower():
        return True
    return isinstance(value, dict) and any(_mentions_exclude(k, v) for k, v in value.items())


def _languages(value: object, problems: list[str]) -> tuple[str, ...]:
    """Known lowercase codes, duplicates dropped; anything else drops the list (one note)."""
    if isinstance(value, list) and value and all(code in LANGUAGES for code in value):
        return tuple(dict.fromkeys(value))
    problems.append(f"search.languages must be a list of: {', '.join(LANGUAGES)}")
    return ("en",)


def _exclude(value: object, problems: list[str]) -> tuple[str, ...]:
    """Absolute project folders; anything else drops the whole list (one note)."""
    if (
        isinstance(value, list)
        and all(isinstance(root, str) and root.strip() for root in value)
        and all(parse_path(root).is_absolute() for root in value)
    ):
        return tuple(value)
    problems.append(BAD_EXCLUDE)
    return ()


def _section(data: dict[str, object], name: str, problems: list[str]) -> dict[str, object]:
    section = data.get(name, {})
    if not isinstance(section, dict):
        problems.append(f"[{name}] is not a table")
        return {}
    return section


_HEADER = re.compile(r"\s*\[")
_SERVER_HEADER = re.compile(r"\s*\[\s*server\s*\]\s*(#.*)?$")
_HOST_LINE = re.compile(r"\s*host\s*=")
BY_HAND = "config.toml can't be changed by itself; change its [server] section by hand"


def with_server(text: str, host: str | None) -> str:
    """The text of `config.toml` with this server in it, or with none. All else stays as it
    was, comments too. Raises `InvalidOperation` when that isn't certain."""
    before = _parsed(text)
    if host is not None:
        if not _HOST.fullmatch(host):
            raise InvalidOperation("a server's name is letters, digits and . _ @ -")
        if "server" in before:
            raise InvalidOperation(BY_HAND)
        end = "\r\n" if "\r\n" in text else "\n"
        gap = "" if not text or text.endswith("\n") else end
        new = f'{text}{gap}{end}[server]{end}host = "{host}"{end}'
        wanted = {**before, "server": {"host": host}}
    else:
        lines, inside = [], False
        for line in text.splitlines(keepends=True):
            if _HEADER.match(line):
                inside = _SERVER_HEADER.match(line.rstrip()) is not None
                if inside:
                    continue
            if not (inside and _HOST_LINE.match(line)):
                lines.append(line)
        new = "".join(lines)
        wanted = {key: value for key, value in before.items() if key != "server"}
    if _parsed(new) != wanted:
        raise InvalidOperation(BY_HAND)
    return new


def _parsed(text: str) -> dict[str, object]:
    try:
        return tomllib.loads(text.removeprefix("\ufeff"))
    except tomllib.TOMLDecodeError:
        raise InvalidOperation(f"config.toml {UNREADABLE}") from None


def change_server(path: Path, host: str | None) -> None:
    """Change `config.toml` at once: a hook reads the old one or the new one."""
    text = path.read_bytes().decode("utf-8") if path.exists() else ""
    new = with_server(text, host)
    tmp = path.with_name(path.name + ".new")
    tmp.write_bytes(new.encode("utf-8"))
    tmp.replace(path)


def sends(home: Path, config: Config) -> bool:
    """Whether this PC sends what its hooks see to a server. With a `config.toml` that can't
    be read, the outbox tells: the hooks go on filling it."""
    return config.sends or (not config.readable and (home / OUTBOX_NAME).is_file())


def load_settings(home: Path) -> tuple[Config, tzinfo | None, list[str]]:
    """The data dir's config, its time zone (None = the OS zone) and any problems."""
    config, problems = load_config(home / CONFIG_NAME)
    return config, (local_zone(config.zone) if config.zone else None), problems
