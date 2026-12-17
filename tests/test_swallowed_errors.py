"""Code that a PC's item runs through may go on after an error only if it says so: a temporary
one (a full disk, a locked file) would otherwise be stored as done (plan 0015, slice 2b)."""

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

SRC = Path(__file__).parents[1] / "src" / "memjoin"


def reached(start: Path) -> list[Path]:
    """`start` and every memjoin module it imports, directly or not."""
    found, waiting = set[Path](), [start]
    while waiting:
        path = waiting.pop()
        if path in found:
            continue
        found.add(path)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.ImportFrom) or not (node.module or "").startswith(
                "memjoin."
            ):
                continue
            module = SRC.parent.joinpath(*(node.module or "").split("."))
            options = [module.with_suffix(".py"), *(module / f"{a.name}.py" for a in node.names)]
            waiting += [option for option in options if option.is_file()]
    return sorted(found)


FILES = reached(SRC / "adapters" / "cli" / "applying.py")
BROAD = {
    "Exception",
    "BaseException",
    "OSError",
    "IOError",
    "EnvironmentError",
    "PermissionError",
    "Error",
    "DatabaseError",
    "OperationalError",
    "?",  # not a name: it may be anything
}
TELLS = {"swallowed", "failed"}
ALLOWED = {
    # this machine's own hook only, or after the commit
    ("places.py", "notice"),
    ("places.py", "clear"),
    ("places.py", "write_marker_log"),
    ("common.py", "log_error"),
    # undoing after an error, which goes on to the caller
    ("db.py", "joined"),
    ("db.py", "savepoint"),
    ("db.py", "transaction"),
    # imported with the modules above, never run by an item
    ("common.py", "quiet_backup_line"),
    ("backups.py", "held"),
    ("backups.py", "_prune"),
    ("blanking.py", "blank_lines"),
    ("config.py", "load_config"),
    ("folders.py", "find_checkout"),  # a PC reads its own repos; no item does
    ("migrate.py", "_apply"),
    ("paths.py", "_in_linked_worktree"),
    ("retention.py", "_expire"),  # `revert` asks only how old a session is
    # without an `end` it is this machine's own hook; with one it raises
    ("transcript_end.py", "read_tail"),
}


def names(node: ast.expr | None) -> set[str]:
    if node is None:
        return {"BaseException"}
    parts = node.elts if isinstance(node, ast.Tuple) else [node]
    return {p.attr if isinstance(p, ast.Attribute) else getattr(p, "id", "?") for p in parts}


def silent(tree: ast.Module) -> Iterator[str]:
    """The functions that go on after a broad error without telling."""
    for function in ast.walk(tree):
        if not isinstance(function, ast.FunctionDef):
            continue
        for node in ast.walk(function):
            if isinstance(node, ast.ExceptHandler) and names(node.type) & BROAD:
                inside = [n for part in node.body for n in ast.walk(part)]
                calls = [n.func for n in inside if isinstance(n, ast.Call)]
                told = {
                    c.attr if isinstance(c, ast.Attribute) else getattr(c, "id", "") for c in calls
                }
                if not told & TELLS and not any(isinstance(n, ast.Raise) for n in inside):
                    yield function.name
            if not isinstance(node, ast.Call) or names(node.func) != {"suppress"}:
                continue
            if any(names(arg) & BROAD for arg in node.args):
                yield function.name


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_no_error_is_swallowed_in_silence(path: Path) -> None:
    found = {(path.name, name) for name in silent(ast.parse(path.read_text(encoding="utf-8")))}
    assert found - ALLOWED == set()


def test_the_check_sees_what_it_is_for() -> None:
    code = """
def a():
    try: x()
    except Exception: pass
def b():
    with contextlib.suppress(OSError): x()
def c():
    try: x()
    except (ValueError, sqlite3.Error): y()
def d():
    try: x()
    except Exception as exc: tasks.swallowed(exc)
def e():
    try: x()
    except ValueError: pass
def f():
    try: x()
    except OSError: raise
def g():
    try: x()
    except: pass
"""
    assert set(silent(ast.parse(code))) == {"a", "b", "c", "g"}
