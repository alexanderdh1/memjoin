"""`memjoin import`: queue the sessions Claude Code still keeps; one summary line, plus the
batch estimate when something was queued."""

import io
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from memjoin.adapters.cli.imports import estimate_line
from memjoin.adapters.cli.main import main
from memjoin.core.db import connect

NOW = datetime(2026, 11, 2, 12, 0, tzinfo=UTC)
CWD = "/home/example/plot-app"
A = "11111111-1111-4111-8111-111111111111"
B = "22222222-2222-4222-8222-222222222222"


def cli(
    home: Path, claude: Path | None, *argv: str, cwd: str = "/x", user: str | None = None
) -> tuple[int, str, str]:
    """`user`: the user's home folder (`USERPROFILE`), for `~` in arguments."""
    out, err = io.StringIO(), io.StringIO()
    env = {"MEMORY_HOME": str(home)}
    if user is not None:
        env["USERPROFILE"] = user
    if claude is not None:
        env["CLAUDE_CONFIG_DIR"] = str(claude)
    code = main(list(argv), stdout=out, stderr=err, env=env, now=NOW, cwd=cwd, git=None, stdin=None)
    return code, out.getvalue(), err.getvalue()


def kept(claude: Path, ext_id: str, *, cwd: str = CWD, days_ago: int = 2) -> None:
    end = NOW - timedelta(days=days_ago)
    stamp = end.strftime("%Y-%m-%dT%H:%M:%S.000Z")
    entries = [
        {
            "type": "user",
            "origin": {"kind": "human"},
            "message": {"content": "I am learning Bayesian statistics"},
            "cwd": cwd,
            "timestamp": stamp,
        },
        {
            "type": "assistant",
            "message": {"content": [{"type": "text", "text": "noted"}]},
            "cwd": cwd,
            "timestamp": stamp,
        },
    ]
    folder = claude / "projects" / "-home-example-plot-app"
    folder.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(e) + "\n" for e in entries)
    (folder / f"{ext_id}.jsonl").write_bytes(data.encode("utf-8"))


@pytest.fixture
def home(tmp_path: Path) -> Path:
    home = tmp_path / "memory"
    assert cli(home, None, "init")[0] == 0
    return home


@pytest.fixture
def claude(tmp_path: Path) -> Path:
    d = tmp_path / "claude"
    (d / "projects").mkdir(parents=True)
    return d


def test_import_queues_and_estimates(home: Path, claude: Path) -> None:
    kept(claude, A, days_ago=3)
    kept(claude, B)
    code, out, err = cli(home, claude, "import")
    assert (code, err) == (0, "")
    first, second = out.splitlines()
    assert first == "found 2 transcripts · 2 queued"
    assert second.startswith("batch text ≈ ")
    assert second.endswith(
        " tokens (~1 batch of 40k); run /memjoin:consolidate (up to 5 batches each)"
    )
    code, out, _ = cli(home, claude, "consolidate", "next")
    assert code == 0
    assert "Bayesian statistics" in out


def test_an_unreadable_config_refuses_the_import(home: Path, claude: Path) -> None:
    """Wave 2, A6.2: nothing is imported while the excluded folders are unknown."""
    kept(claude, A)
    (home / "config.toml").write_text('[consolidate]\nexclude = ["relative"]\n', encoding="utf-8")
    code, out, err = cli(home, claude, "import")
    assert (code, out) == (1, "")
    assert "consolidation waits until config.toml is fixed" in err
    assert connect(home / "memory.db").execute("SELECT count(*) FROM sessions").fetchone()[0] == 0


def test_import_nothing_new(home: Path, claude: Path) -> None:
    kept(claude, A)
    cli(home, claude, "import")
    kept(claude, B, cwd="/home/example/elsewhere", days_ago=40)
    code, out, _ = cli(home, claude, "import", "--since", "2026-10-15")
    assert (code, out) == (0, "found 2 transcripts · 0 queued, 1 known, 1 filtered\n")


def test_import_since_and_project(home: Path, claude: Path, tmp_path: Path) -> None:
    project = tmp_path / "work" / "plot-app"
    kept(claude, A, cwd=str(project / "src"))
    kept(claude, B, cwd=str(tmp_path / "work" / "other"))
    code, out, _ = cli(
        home,
        claude,
        "import",
        "--since",
        "2026-10-25",
        "--project",
        "plot-app",
        cwd=str(project.parent),
    )
    assert code == 0
    assert out.splitlines()[0] == "found 2 transcripts · 1 queued, 1 filtered"


def test_import_project_takes_a_tilde_as_typed_in_powershell(
    home: Path, claude: Path, tmp_path: Path
) -> None:
    """Wave 2, A6.11: `~/plot-app` arrived unexpanded and became `<cwd>/~/plot-app`."""
    user = tmp_path / "user"
    kept(claude, A, cwd=str(user / "plot-app" / "src"))
    kept(claude, B, cwd=str(user / "other"))
    code, out, _ = cli(home, claude, "import", "--project", "~/plot-app", user=str(user))
    assert code == 0
    assert out.splitlines()[0] == "found 2 transcripts · 1 queued, 1 filtered"


def test_a_running_forget_stops_the_import_in_one_line(
    home: Path, claude: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 2, A1.10: the import now waits for the transcripts lock a forget holds."""
    from memjoin.core import importer
    from memjoin.core.backups import BackupBusyError

    def busy(path: Path) -> object:
        raise BackupBusyError("held")

    monkeypatch.setattr(importer, "backup_lock", busy)
    monkeypatch.setattr(importer, "LOCK_WAIT_S", 0.0)  # one try, no wait
    kept(claude, A)
    code, out, err = cli(home, claude, "import")
    assert (code, out) == (1, "")
    assert err.count("\n") == 1
    assert "forget" in err


@pytest.mark.parametrize("since", ["2026-13-01", "2026-10", "yesterday"])
def test_import_refuses_a_bad_since(home: Path, claude: Path, since: str) -> None:
    code, out, err = cli(home, claude, "import", "--since", since)
    assert (code, out) == (1, "")
    assert err.count("\n") == 1
    assert "YYYY-MM-DD" in err


def test_import_without_a_session_store(home: Path, tmp_path: Path) -> None:
    code, out, err = cli(home, tmp_path / "nothing", "import")
    assert (code, out) == (1, "")
    assert err == f"no Claude Code sessions at {tmp_path / 'nothing' / 'projects'}\n"


def test_import_needs_init(tmp_path: Path, claude: Path) -> None:
    code, _, err = cli(tmp_path / "fresh", claude, "import")
    assert code == 1
    assert "memjoin init" in err


def test_import_uses_the_default_claude_dir(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = tmp_path / "user"
    kept(user / ".claude", A)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: user))
    code, out, _ = cli(home, None, "import")
    assert code == 0
    assert out.startswith("found 1 transcript · 1 queued\n")


@pytest.mark.parametrize(
    ("tokens", "text"),
    [
        (0, None),
        (850, "batch text ≈ 850 tokens (~1 batch of 40k)"),
        (40_000, "batch text ≈ 40k tokens (~1 batch of 40k)"),
        (40_001, "batch text ≈ 40k tokens (~2 batches of 40k)"),
        (140_400, "batch text ≈ 140k tokens (~4 batches of 40k)"),
    ],
)
def test_estimate_line(tokens: int, text: str | None) -> None:
    line = estimate_line(tokens)
    if text is None:
        assert line is None
    else:
        assert line == f"{text}; run /memjoin:consolidate (up to 5 batches each)"
