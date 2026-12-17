"""`memjoin forget`: the list, the y/N question and the report around `core.forget_flow`
(design chunk 10 "forget"; slice 6 cycle 12b).

- **In a terminal** the list shows the records' own text, then `This can't be undone.
  Forget? [y/N]` (skipped with `--yes`; only `y`/`yes` proceeds).
- **Outside a terminal** (owner decision 8, e.g. Claude's Bash tool) only ids and kinds are
  printed, never record text, and `--yes` is required.
- Error lines and the report carry ids, counts and file names only, in both modes.
- `--finish` and `--abort` don't ask: the forget was confirmed when it began. `--abort`
  doesn't wait for the locks (`wait_s=0`): busy means try again.
- The export after a forget is `write_export` plus `reset_history` (one fresh commit). No
  repository or no git is fine (no history to clean); anything else keeps the pending file
  for `--finish`.
"""

import argparse
import hashlib
import json
import sqlite3
from collections.abc import Callable, Mapping
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import tzinfo
from pathlib import Path
from typing import IO

from memjoin.adapters.cli import commanding, exporting
from memjoin.adapters.cli.commanding import Place
from memjoin.adapters.cli.sending import Link, bring_lines, renew
from memjoin.core.backup_status import forget_hint, sysbackup_dir
from memjoin.core.backups import BackupBusyError
from memjoin.core.clock import Clock
from memjoin.core.config import Config
from memjoin.core.devices import Devices
from memjoin.core.errors import InvalidOperation, RecordNotFound, StorageError
from memjoin.core.forget import HasDependentsError, removal_set, removed_refs
from memjoin.core.forget_flow import ForgetReport, abort, finish, forget, pending
from memjoin.core.forget_here import in_copy, old_memory
from memjoin.core.forgotten import holders
from memjoin.core.outbox import Outbox, open_outbox

_KIND_NAMES = {
    "f": "facts",
    "e": "episodes",
    "p": "people",
    "t": "tasks",
    "c": "concepts",
    "v": "evidence",
    "l": "relations",
    "d": "domains",
    "s": "session",
}
_ALWAYS = (
    "Claude Code's own transcript in ~/.claude, until Claude Code deletes it (30 days by default)",
    "a session memjoin has no record of yet: a later `memjoin import` copies it as it is",
    "other records that mention it in their own words: recall it, then forget those too",
    "a consolidation that ran meanwhile may have reworded it: recall it again later",
    "versions whose correction link was cleared before migration 0006",
    "traces in the disk's free space",
)


def run_forget(
    conn: sqlite3.Connection,
    home: Path,
    clock: Clock,
    args: argparse.Namespace,
    *,
    tty: bool,
    stdin: IO[bytes] | None,
    out: IO[str],
    err: IO[str],
    git: str | None,
    zone: tzinfo | None,
    config: Config,
    env: Mapping[str, str] | None = None,
) -> int:
    notes: list[str] = []

    def export() -> None:
        notes.clear()
        try:
            notes.extend(
                exporting.export_after_forget(
                    conn, home, clock, zone=zone, config=config, git=git, env=env
                )
            )
        except exporting.ExportIncomplete as exc:
            notes.extend(exc.lines)
            raise

    try:
        if args.abort:
            state = abort(conn, home, wait_s=0)
            out.write(
                f"dropped the unfinished forget of {state.ref}; nothing was deleted "
                "(transcript lines already blanked stay blank)\n"
            )
            return 0
        # Q2 (owner, 2026-11-28): the off-machine history is the owner's to remove; printed,
        # never run.
        hint = _backup_hint(env)
        if args.finish:
            report = finish(conn, home, clock=clock, export=export)
            return _report(report, (), notes, out, reach=False, pcs=_pcs(conn, clock), hint=hint)
        if pending(home) is not None:
            err.write("an unfinished forget is waiting: run `memjoin forget --finish`\n")
            return 1
        rs = removal_set(
            conn, args.ref, transcripts=home / "transcripts", with_dependents=args.with_dependents
        )
        refs = tuple(sorted(removed_refs(rs)))
        listing = Listing(rs.display, refs, len(rs.events))
        if args.list:
            out.write(json.dumps(asdict(listing)) + "\n")
            return 0
        if args.shown is not None and args.shown != listing.digest():
            raise InvalidOperation("the records changed since they were shown; run it again")
        if args.shown is None and not confirmed(
            listing, yes=args.yes, tty=tty, stdin=stdin, out=out
        ):
            return 1
        report = forget(
            conn,
            home,
            args.ref,
            with_dependents=args.with_dependents,
            clock=clock,
            export=export,
            expected=refs,  # what was shown and approved (wave 2, A1.5)
        )
        return _report(report, refs, notes, out, reach=True, pcs=_pcs(conn, clock), hint=hint)
    except BackupBusyError:
        err.write("busy: a transcript copy or a backup is running; try again\n")
        return 1
    except HasDependentsError as exc:  # the flag is this adapter's word (slice 6 fix 17e)
        err.write(f"{exc} (add --with-dependents to forget them too)\n")
        return 1
    except (InvalidOperation, RecordNotFound, StorageError) as exc:
        err.write(f"{exc}\n")
        return 1
    except OSError as exc:  # a file step failed mid-way; the pending file says where
        hint = "; run `memjoin forget --finish`" if pending(home) is not None else ""
        err.write(f"forget stopped ({type(exc).__name__}){hint}\n")
        return 1


@dataclass(frozen=True)
class Listing:
    """What a forget would take."""

    display: tuple[str, ...]
    refs: tuple[str, ...]
    events: int

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self)).encode()).hexdigest()


def confirmed(
    listing: Listing, *, yes: bool, tty: bool, stdin: IO[bytes] | None, out: IO[str]
) -> bool:
    """Show what goes, and ask. Outside a terminal ids only, and `--yes` is the answer."""
    if not tty:
        out.write(f"{_grouped(listing.refs)} · {listing.events} events\n")
        if not yes:
            out.write("not a terminal: check the ids, then run again with --yes\n")
        return yes
    out.writelines(f"  {line}\n" for line in listing.display)
    out.write(f"{len(listing.refs)} records, {listing.events} events\n")
    if yes:
        return True
    out.write("This can't be undone. Forget? [y/N] ")
    out.flush()
    answer = stdin.readline().decode("utf-8", "replace") if stdin else ""
    if answer.strip().lower() not in ("y", "yes"):
        out.write("\nnothing forgotten\n")
        return False
    out.write("\n")
    return True


def forget_there(
    home: Path,
    clock: Clock,
    argv: list[str],
    args: argparse.Namespace,
    connect: Callable[[], Link],
    *,
    tty: bool,
    stdin: IO[bytes] | None,
    out: IO[str],
    err: IO[str],
) -> int:
    """`memjoin forget` typed on a PC: the server lists and forgets, this PC asks in between.
    Then it cleans up after itself (`core.forget_here`)."""
    reads, writes = commanding.Rule(Place.SERVER), commanding.rule(args)
    try:
        first = None
        if not (args.finish or args.abort):
            what = ["forget", args.ref, *(["--with-dependents"] if args.with_dependents else [])]
            listed = commanding.run_there(home, clock, [*what, "--list"], reads, connect)
            if listed.code != 0:
                out.write(listed.out)
                err.write(listed.err)
                return listed.code
            listing = _listing(listed.out)
            if not confirmed(listing, yes=args.yes, tty=tty, stdin=stdin, out=out):
                return 1
            argv, first = [*what, "--yes", "--shown", listing.digest()], bring_lines
        done = commanding.run_there(home, clock, argv, writes, connect, first=first)
    except commanding.NoResult as exc:
        err.write(f"{exc}\n")
        return 1
    if done.held:
        err.write(commanding.note_held(done.held) + "\n")
    out.write(done.out)
    err.write(done.err)
    if done.out and not args.abort:
        renew(home, clock, connect)
        out.write(_here(home, clock))
    return done.code


def _listing(text: str) -> Listing:
    try:
        data = json.loads(text)
        return Listing(tuple(data["display"]), tuple(data["refs"]), int(data["events"]))
    except (ValueError, TypeError, KeyError) as exc:
        raise commanding.NoResult(commanding.NO_ANSWER) from exc


def _here(home: Path, clock: Clock) -> str:
    forgotten, _ = in_copy(home)
    with closing(open_outbox(home, clock)) as conn:
        clean = bool(forgotten.records) and Outbox(conn, clock).forgot() == forgotten.digest()
    lines = [
        "this PC, since then: its copy and what it had sent are clean"
        if clean
        else "this PC, since then: may still hold it, until a contact that finds nothing in use"
    ]
    if old := old_memory(home):
        lines.append(
            f"this PC's old memory from before the move is untouched: {', '.join(old)} in the "
            "data folder; delete them once you no longer need them as a way back"
        )
    return "".join(f"{line}\n" for line in lines)


def _backup_hint(env: Mapping[str, str] | None) -> str | None:
    if env is None:
        return None
    try:
        return forget_hint(sysbackup_dir(env))
    except Exception:  # no home folder: no hint, the forget itself goes on
        return None


def _grouped(refs: tuple[str, ...]) -> str:
    groups: dict[str, list[str]] = {}
    for ref in refs:
        groups.setdefault(_KIND_NAMES.get(ref[0], "records"), []).append(ref)
    return " · ".join(f"{kind}: {', '.join(ids)}" for kind, ids in groups.items())


@dataclass(frozen=True)
class PCs:
    """`holding`: those that may still have it, and when each was last heard from."""

    any: bool
    holding: tuple[tuple[str, str | None], ...]


def _pcs(conn: sqlite3.Connection, clock: Clock) -> PCs:
    return PCs(bool(Devices(conn, clock).known()), tuple(holders(conn)))


def _report(
    report: ForgetReport,
    refs: tuple[str, ...],
    notes: list[str],
    out: IO[str],
    *,
    reach: bool,
    pcs: PCs,
    hint: str | None = None,
) -> int:
    if refs:
        out.write(f"forgotten: {', '.join(refs)}\n")
    t = report.transcripts
    if t.lines or t.removed_copy:
        own = "; the session's own copy removed" if t.removed_copy else ""
        lines = "1 line" if t.lines == 1 else f"{t.lines} lines"
        copies = "1 copy" if len(t.files) == 1 else f"{len(t.files)} copies"
        out.write(f"transcripts: {lines} blanked in {copies}{own}\n")
    b = report.backups
    if b.cleaned or b.deleted or b.failed:
        parts = [f"{len(b.cleaned)} cleaned"]
        if b.deleted:
            parts.append(f"removed (couldn't clean): {', '.join(b.deleted)}")
        if b.failed:
            parts.append(f"couldn't remove: {', '.join(b.failed)}")
        out.write(f"backups: {'; '.join(parts)}\n")
    out.writelines(f"{line}\n" for line in notes)
    if report.export_error:
        out.write("export: not finished; run `memjoin forget --finish`\n")
    if report.scrub_busy:
        out.write(
            "database: old pages wait for a checkpoint; close Claude Code sessions, then run "
            "`memjoin forget --finish`\n"
        )
    if pcs.holding:
        out.write("on the PCs, until the next contact of each:\n")
        out.writelines(f"- {name} (last heard {at or 'never'})\n" for name, at in pcs.holding)
        out.write(
            "what a PC hasn't sent yet comes in as it is: if it mentions this, forget it too\n"
        )
    out.write("memjoin can't reach:\n")
    items = list(_ALWAYS)
    if pcs.any:
        items.append("a backup that the server's provider makes of the whole machine")
    if reach:
        if report.unscannable:
            items.append(
                f"{report.unscannable} short text(s) under 12 characters were not searched"
            )
        if report.has_folder:
            items.append("the project folder stays in sessions' folder paths")
            if pcs.any:
                items.append("the address of its git repo stays with the PCs' folders")
        if report.open_session:
            items.append("the session is still going: what it says next is logged again")
    if b.failed:
        items.append(f"backups that couldn't be removed: {', '.join(b.failed)}")
    out.writelines(f"- {item}\n" for item in items)
    if report.done:
        if hint:
            out.write(f"{hint}\n")
        out.write("done\n")
        return 0
    return 1
