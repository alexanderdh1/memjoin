"""`python -m memjoin.evaluation retrieval|prepare|score|lookups …` (see each command's help).

`retrieval` builds a fresh database in a temporary folder (never the data dir), seeds it, asks the
questions with a fixed clock and zone, and prints the report (also to `--out`, folders
created). Exit 0 with a report, whatever it scores (the report lists failures first); exit 2
on bad input or arguments.

`lookups FOLDER` counts the look-up trial from Claude Code's transcripts (`~/.claude/projects`):
totals only, so the report can go into the repo. `--skipped` prints the skipped questions
instead, which are the user's own words: for the screen, so it takes no `--out`.
"""

import argparse
import json
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import IO
from zoneinfo import ZoneInfo

from memjoin.core.card import build_card
from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.memory import Memory
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.paths import DB_NAME
from memjoin.core.sessions import QueueStatus
from memjoin.evaluation import lookups
from memjoin.evaluation.prepare import REFS_FILE, parse_scenarios, prepare
from memjoin.evaluation.retrieval import parse_questions, report, run
from memjoin.evaluation.score import report as score_report
from memjoin.evaluation.score import score, unattributed
from memjoin.evaluation.seed import load_seed

NOW = datetime(2026, 11, 5, 12, tzinfo=UTC)
ZONE = ZoneInfo("Europe/Berlin")
CARD_CWD = "/home/example/plot-app"  # the card as a session in the example project sees it
EMPTY_QUEUE = QueueStatus(pending=0, failed=0, oldest_pending=None)


def git_sha() -> str | None:
    try:
        done = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
    except OSError, subprocess.CalledProcessError:
        return None
    sha = done.stdout.strip()
    if not sha:
        return None
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=False,
    )
    return f"{sha}-dirty" if status.stdout.strip() else sha


def main(argv: Sequence[str], *, out: IO[str], err: IO[str], sha: Callable[[], str | None]) -> int:
    parser = argparse.ArgumentParser(prog="python -m memjoin.evaluation", exit_on_error=False)
    commands = parser.add_subparsers(dest="command", required=True)
    retrieval = commands.add_parser("retrieval", help="the deterministic retrieval eval")
    retrieval.add_argument("--seed", type=Path, default=Path("eval/seed.json"))
    retrieval.add_argument("--questions", type=Path, default=Path("eval/retrieval.toml"))
    retrieval.add_argument("--out", type=Path)
    preparing = commands.add_parser("prepare", help="a data dir for the consolidation eval")
    preparing.add_argument("dir", type=Path)
    preparing.add_argument("--seed", type=Path, default=Path("eval/seed.json"))
    preparing.add_argument(
        "--scenarios", type=Path, default=Path("eval/consolidation/scenarios.toml")
    )
    scoring = commands.add_parser("score", help="score a prepared dir after /consolidate")
    scoring.add_argument("dir", type=Path)
    scoring.add_argument(
        "--scenarios", type=Path, default=Path("eval/consolidation/scenarios.toml")
    )
    scoring.add_argument("--model", default="?", help="the consolidator agent's model")
    scoring.add_argument("--out", type=Path)
    looking = commands.add_parser("lookups", help="the look-up trial's counts, from transcripts")
    looking.add_argument("folder", type=Path, help="a Claude Code projects folder")
    looking.add_argument("--since", type=date.fromisoformat, help="first day, YYYY-MM-DD")
    looking.add_argument("--until", type=date.fromisoformat, help="last day, YYYY-MM-DD")
    looking.add_argument("--sdk", action="store_true", help="count prompts sent by a program too")
    looking.add_argument("--skipped", action="store_true", help="list the skipped questions")
    looking.add_argument("--out", type=Path)
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:  # --help (0) or a usage error argparse printed (2)
        return 0 if exc.code in (0, None) else 2
    except argparse.ArgumentError as exc:
        err.write(f"{exc}\n")
        return 2
    try:
        if args.command == "prepare":
            out.write(_prepare(args.dir, args.scenarios, args.seed))
            return 0
        if args.command == "lookups":
            if args.skipped and args.out is not None:
                raise ValueError("--skipped shows the user's own words: no --out with it")
            found = lookups.read_folder(
                args.folder, since=args.since, until=args.until, sdk=args.sdk
            )
            text = lookups.skipped(found) if args.skipped else lookups.report(found)
        elif args.command == "score":
            text = _score(args.dir, args.scenarios, args.model, sha() or "unknown")
        else:
            text = _retrieval(args.seed, args.questions, sha() or "unknown")
        if args.out is not None:  # inside: a folder here was a traceback (wave 2, A6.16)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_bytes(text.encode("utf-8"))
    except (OSError, ValueError, tomllib.TOMLDecodeError) as exc:
        err.write(f"eval: {exc}\n")
        return 2
    except (TypeError, KeyError, AttributeError) as exc:  # a wrong-typed field (A6.R3)
        err.write(f"eval: bad input ({type(exc).__name__}: {exc})\n")
        return 2
    out.write(text)
    return 0


def _prepare(home: Path, scenarios_path: Path, seed_path: Path) -> str:
    seed = json.loads(seed_path.read_text(encoding="utf-8"))
    scenarios = parse_scenarios(tomllib.loads(scenarios_path.read_text(encoding="utf-8")))
    queued = prepare(home, scenarios, seed, ZONE)
    target = home.resolve()
    plugin = Path(__file__).resolve().parents[3] / "plugin"
    return (
        f"prepared {target}: {len(queued)} sessions queued "
        f"({sum(s.held_out for s in scenarios)} held out). A second prepare needs a new folder.\n"
        "Next, from a folder outside the repo (so the consolidator can't read the answers):\n"
        # PowerShell keeps `$env:` settings for the whole window: clear it however claude exits
        f'  PowerShell: try {{ $env:MEMORY_HOME = "{target}"; claude --plugin-dir "{plugin}" }} '
        "finally { Remove-Item Env:MEMORY_HOME }\n"
        f'  bash:       MEMORY_HOME="{target}" claude --plugin-dir "{plugin}"\n'
        "  then run /memjoin:consolidate until the queue is empty, and exit.\n"
        # forward slashes: Claude Code's `!` runs Git Bash, which drops unquoted backslashes
        f"Then score it: uv run python -m memjoin.evaluation score {target.as_posix()}\n"
    )


def _score(home: Path, scenarios_path: Path, model: str, sha: str) -> str:
    scenarios = parse_scenarios(tomllib.loads(scenarios_path.read_text(encoding="utf-8")))
    refs = json.loads((home / REFS_FILE).read_text(encoding="utf-8"))
    if not (home / DB_NAME).is_file():
        raise ValueError(f"{home} has no {DB_NAME}; run prepare first")
    conn = connect(home / DB_NAME)
    try:
        scores = score(conn, scenarios, refs)
        loose = unattributed(conn, scenarios)
    except KeyError as exc:
        raise ValueError(f"seed {exc} is not in {REFS_FILE}; prepare again") from exc
    finally:
        conn.close()
    today = datetime.now(UTC).date().isoformat()  # the one non-deterministic part
    meta = {"date": today, "sha": sha, "model": model}
    return score_report(scores, meta, loose)


def _retrieval(seed_path: Path, questions_path: Path, sha: str) -> str:
    seed = json.loads(seed_path.read_text(encoding="utf-8"))
    questions_data = tomllib.loads(questions_path.read_text(encoding="utf-8"))
    clock = FixedClock(NOW)
    with tempfile.TemporaryDirectory() as folder:
        conn = connect(Path(folder) / "eval.db")
        try:
            migrate(conn, packaged_migrations(), backup_dir=None, clock=clock)
            refs = load_seed(conn, clock, ZONE, seed)
            questions = parse_questions(questions_data, list(refs))
            results = run(conn, clock, ZONE, questions, refs)
            card = build_card(Memory(conn, clock, ZONE), cwd=CARD_CWD, queue=EMPTY_QUEUE)
        finally:
            conn.close()
    today = datetime.now(UTC).date().isoformat()  # the one non-deterministic part
    meta = {"date": today, "sha": sha, "clock": NOW.date().isoformat()}
    return report(results, card_tokens=card.tokens, meta=meta)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]  # the report has `·`
    raise SystemExit(main(sys.argv[1:], out=sys.stdout, err=sys.stderr, sha=git_sha))
