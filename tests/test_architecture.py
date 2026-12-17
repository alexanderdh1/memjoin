"""Architecture rules that must hold from the first commit (docs/decisions.md).

- `memjoin.core` imports neither MCP nor any adapter, so a later Agent SDK app can reuse it.
"""

import ast
import sys
from collections.abc import Iterator
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "memjoin"

# Import prefixes the core may never use.
CORE_FORBIDDEN = ("mcp", "memjoin.adapters", "memjoin.evaluation")
DYNAMIC = "dynamic import"


def imported_modules(source: str, package: str) -> Iterator[str]:
    """Every module `source` may import, as absolute names; `package` is the file's own
    package (for relative imports). `from X import n` yields X and X.n (n may be a module).
    Literal `import_module`/`__import__` calls count; a non-literal one yields `DYNAMIC`."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = _absolute(node, package)
            if base is None:
                continue
            yield base
            yield from (f"{base}.{alias.name}" for alias in node.names if alias.name != "*")
            if base == "importlib" and any(
                a.name == "import_module" and a.asname not in (None, "import_module")
                for a in node.names
            ):
                yield DYNAMIC  # a renamed import_module would hide its calls
        elif isinstance(node, ast.Call) and _is_dynamic_import(node.func):
            first = node.args[0] if node.args else None
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                yield first.value
            else:
                yield DYNAMIC


def _absolute(node: ast.ImportFrom, package: str) -> str | None:
    """The absolute module of `from ... import`; None when it climbs above the top package."""
    if node.level == 0:
        return node.module
    parts = package.split(".")
    if node.level - 1 >= len(parts):
        return None
    base = ".".join(parts[: len(parts) - (node.level - 1)])
    return f"{base}.{node.module}" if node.module else base


def _is_dynamic_import(func: ast.expr) -> bool:
    """`__import__(...)`, `import_module(...)`, or either as an attribute (`x.import_module`).
    Known limit: `getattr(importlib, "import_module")(...)` and `from importlib import *`."""
    names = ("__import__", "import_module")
    if isinstance(func, ast.Name):
        return func.id in names
    return isinstance(func, ast.Attribute) and func.attr in names


def violations(package_dir: Path, package: str, forbidden: tuple[str, ...]) -> list[str]:
    """`package_dir` holds the package named `package` (its subfolders are subpackages).
    One line per import: a module is skipped when a reported one is its prefix."""
    found = []
    for path in sorted(package_dir.rglob("*.py")):
        rel = path.relative_to(package_dir).with_suffix("").parts[:-1]
        own = ".".join((package, *rel))
        reported: list[str] = []
        for module in imported_modules(path.read_text(encoding="utf-8"), own):
            hit = module == DYNAMIC or any(_under(module, f) for f in forbidden)
            if hit and not any(_under(module, r) for r in reported):
                reported.append(module)
                found.append(f"{path.relative_to(package_dir.parent).as_posix()}: imports {module}")
    return found


def _under(module: str, prefix: str) -> bool:
    return module == prefix or module.startswith(f"{prefix}.")


def test_core_does_not_import_mcp_or_adapters() -> None:
    assert violations(SRC / "core", "memjoin.core", CORE_FORBIDDEN) == []


def write(pkg: Path, rel: str, source: str) -> None:
    path = pkg / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")


def test_checker_catches_forbidden_imports(tmp_path: Path) -> None:
    pkg = tmp_path / "core"
    write(pkg, "bad.py", "import mcp.server\nfrom memjoin.adapters import cli\nimport json\n")
    write(pkg, "fine.py", "from . import bad\nimport mcpish\n")

    assert violations(pkg, "memjoin.core", CORE_FORBIDDEN) == [
        "core/bad.py: imports mcp.server",
        "core/bad.py: imports memjoin.adapters",
    ]


def test_checker_resolves_parent_and_relative_imports(tmp_path: Path) -> None:
    pkg = tmp_path / "core"
    write(pkg, "a.py", "from memjoin import adapters\n")
    write(pkg, "b.py", "from .. import adapters\n")
    write(pkg, "c.py", "from ..adapters.cli import hook\n")
    write(pkg, "sub/__init__.py", "")
    write(pkg, "sub/d.py", "from ...adapters import cli\n")

    assert violations(pkg, "memjoin.core", CORE_FORBIDDEN) == [
        "core/a.py: imports memjoin.adapters",
        "core/b.py: imports memjoin.adapters",
        "core/c.py: imports memjoin.adapters.cli",
        "core/sub/d.py: imports memjoin.adapters",
    ]


def test_checker_catches_dynamic_imports(tmp_path: Path) -> None:
    pkg = tmp_path / "core"
    write(pkg, "a.py", 'import importlib\nimportlib.import_module("mcp")\n')
    write(pkg, "b.py", '__import__("mcp.server")\nimport builtins\nbuiltins.__import__("mcp")\n')
    write(pkg, "c.py", 'from importlib import import_module\nimport_module("mcp", package="x")\n')
    write(pkg, "d.py", "import importlib\nname = 'mcp'\nimportlib.import_module(name)\n")
    write(pkg, "e.py", "from importlib import import_module as im\nim('json')\n")

    assert violations(pkg, "memjoin.core", CORE_FORBIDDEN) == [
        "core/a.py: imports mcp",
        "core/b.py: imports mcp.server",
        "core/b.py: imports mcp",
        "core/c.py: imports mcp",
        f"core/d.py: imports {DYNAMIC}",
        f"core/e.py: imports {DYNAMIC}",
    ]


def test_checker_sees_imports_in_functions_and_type_checking_blocks(tmp_path: Path) -> None:
    pkg = tmp_path / "core"
    write(pkg, "a.py", "def f() -> None:\n    from mcp import x\n")
    write(
        pkg,
        "b.py",
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    import memjoin.adapters.mcp as m\n",
    )

    assert violations(pkg, "memjoin.core", CORE_FORBIDDEN) == [
        "core/a.py: imports mcp",
        "core/b.py: imports memjoin.adapters.mcp",
    ]


def test_checker_allows_local_modules_named_like_forbidden_ones(tmp_path: Path) -> None:
    pkg = tmp_path / "core"
    write(pkg, "mcp.py", "")
    write(pkg, "sub/__init__.py", "")
    write(pkg, "sub/mcp.py", "")
    write(pkg, "a.py", "from . import mcp\nfrom .sub import mcp as m\nfrom memjoin import core\n")
    write(pkg, "b.py", "from memjoin.core import ids\nimport mcpish\nfrom .sub.mcp import x\n")

    assert violations(pkg, "memjoin.core", CORE_FORBIDDEN) == []


def test_a_relative_import_above_the_root_does_not_crash(tmp_path: Path) -> None:
    pkg = tmp_path / "core"
    write(pkg, "a.py", "from ....x import y\n")

    assert violations(pkg, "memjoin.core", CORE_FORBIDDEN) == []


def only_stdlib_and(
    package: str, allowed: tuple[str, ...], folder: Path | None = None
) -> list[str]:
    """Imports in `package` outside the stdlib and `allowed`; `folder` defaults to the
    package's place under `src/memjoin`."""
    found = []
    if folder is None:
        folder = SRC.joinpath(*package.split(".")[1:])
    for path in sorted(folder.rglob("*.py")):
        rel = path.relative_to(folder).with_suffix("").parts[:-1]
        own = ".".join((package, *rel))
        for module in imported_modules(path.read_text(encoding="utf-8"), own):
            top = module.split(".")[0]
            if top in sys.stdlib_module_names:
                continue
            if not any(_under(module, a) for a in allowed):
                found.append(f"{path.name}: imports {module}")
    return found


def test_hook_cli_imports_only_stdlib_and_core() -> None:
    """The hook CLI starts on every Claude Code event, so it stays light (CLAUDE.md)."""
    package = "memjoin.adapters.cli"
    assert only_stdlib_and(package, ("memjoin.core", package)) == []


def test_evaluation_imports_only_stdlib_and_core() -> None:
    """eval-0 measures core the way an adapter uses it (docs/plans/eval-0.md)."""
    package = "memjoin.evaluation"
    assert only_stdlib_and(package, ("memjoin.core", package)) == []


def test_adapters_do_not_import_the_evaluation() -> None:
    assert violations(SRC / "adapters", "memjoin.adapters", ("memjoin.evaluation",)) == []


def test_the_mcp_server_does_not_import_calibration() -> None:
    """Claude never sees calibration (owner, 2026-11-05); only the CLI and other systems do.
    Direct imports only: a core module passing calibration on would not be caught."""
    forbidden = ("memjoin.core.calibration",)
    assert violations(SRC / "adapters" / "mcp", "memjoin.adapters.mcp", forbidden) == []


def test_the_mcp_server_never_reaches_hand_times() -> None:
    """Hand times and `time-check` are the owner's (phase 5 plan chunk 4)."""
    forbidden = ("memjoin.core.hand_times", "memjoin.core.time_check")
    assert violations(SRC / "adapters" / "mcp", "memjoin.adapters.mcp", forbidden) == []


def test_only_the_check_and_forget_read_hand_times_in_core() -> None:
    """Calibration and everything else in core stay independent of the hand times, so the
    check stays independent of what it checks."""
    found = violations(SRC / "core", "memjoin.core", ("memjoin.core.hand_times",))
    assert sorted(found) == [
        "core/forget_flow.py: imports memjoin.core.hand_times",
        "core/time_check.py: imports memjoin.core.hand_times",
    ]


# --- sysbackup stands alone (phase 6, design "The system backup") ---

SYSBACKUP = SRC.parent / "sysbackup"


def test_sysbackup_imports_only_the_stdlib_and_itself() -> None:
    assert SYSBACKUP.is_dir()
    assert only_stdlib_and("sysbackup", ("sysbackup",), SYSBACKUP) == []


def test_sysbackup_imports_nothing_from_memjoin() -> None:
    assert violations(SYSBACKUP, "sysbackup", ("memjoin",)) == []


def test_memjoin_imports_nothing_from_sysbackup() -> None:
    assert violations(SRC, "memjoin", ("sysbackup",)) == []


def test_the_sysbackup_checks_catch_a_memjoin_import(tmp_path: Path) -> None:
    pkg = tmp_path / "sysbackup"
    write(pkg, "a.py", "import memjoin.core\n")
    write(pkg, "b.py", "from . import a\nimport json\n")
    assert violations(pkg, "sysbackup", ("memjoin",)) == ["sysbackup/a.py: imports memjoin.core"]
    assert only_stdlib_and("sysbackup", ("sysbackup",), pkg) == ["a.py: imports memjoin.core"]


def test_only_the_screen_estimate_and_doctor_read_the_correction_switch() -> None:
    """D-048: the switch reaches what the user sees and what `estimate` hands out, never the
    hooks that measure time or store a task's predictions."""
    readers = {
        path.relative_to(SRC).as_posix()
        for path in SRC.rglob("*.py")
        if any(
            isinstance(node, ast.Attribute) and node.attr == "correct"
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        )
    }
    assert readers == {
        "adapters/cli/display.py",
        "adapters/cli/main.py",
        "core/doctor.py",
    }
