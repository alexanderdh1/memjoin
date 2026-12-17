import io
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from memjoin.evaluation.__main__ import main

SEED = {
    "episodes": [
        {"name": "plot", "kind": "project", "title": "plot-app", "path": "/home/example/plot-app"}
    ],
    "facts": [
        {"name": "ggplot", "text": "charts with ggplot", "category": "tooling", "episode": "plot"}
    ],
}
QUESTIONS = """
[[question]]
id = "charts"
path = "push"
query = "which ggplot charts"
expect = ["ggplot"]

[[question]]
id = "quiet"
path = "push"
query = "the and of"
nothing = true
"""


def files(tmp_path: Path, questions: str = QUESTIONS) -> list[str]:
    seed, qs = tmp_path / "seed.json", tmp_path / "q.toml"
    seed.write_text(json.dumps(SEED), encoding="utf-8")
    qs.write_text(questions, encoding="utf-8")
    return ["--seed", str(seed), "--questions", str(qs)]


def call(argv: list[str], sha: str | None = "abc1234") -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(argv, out=out, err=err, sha=lambda: sha)
    return code, out.getvalue(), err.getvalue()


def test_retrieval_writes_the_report(tmp_path: Path) -> None:
    target = tmp_path / "results" / "nested" / "r.md"
    code, out, err = call(["retrieval", *files(tmp_path), "--out", str(target)])
    assert (code, err) == (0, "")
    assert target.read_text(encoding="utf-8") == out
    assert "abc1234" in out
    assert "card tokens:" in out
    assert "| charts" in out


def test_the_report_is_dated_by_the_run_not_the_clock(tmp_path: Path) -> None:
    before = datetime.now(UTC).date().isoformat()
    first = call(["retrieval", *files(tmp_path)])[1].splitlines()[2]
    after = datetime.now(UTC).date().isoformat()
    assert first.split(" · ")[0] in (before, after)
    assert "clock fixed at 2026-11-05" in first
    if "2026-11-05" not in (before, after):
        assert first.count("2026-11-05") == 1  # only inside "clock fixed at …"


def test_two_runs_give_the_same_report(tmp_path: Path) -> None:
    args = ["retrieval", *files(tmp_path)]
    assert call(args)[1] == call(args)[1]


def test_without_git_the_sha_is_unknown(tmp_path: Path) -> None:
    assert "sha unknown" in call(["retrieval", *files(tmp_path)], sha=None)[1]


def test_bad_input_exits_2(tmp_path: Path) -> None:
    bad = '[[question]]\nid = "x"\npath = "pull"\nquery = "q"\n'
    code, out, err = call(["retrieval", *files(tmp_path, bad)])
    assert (code, out) == (2, "")
    assert "pull" in err
    assert call(["nonsense"])[0] == 2
    missing = ["retrieval", "--seed", str(tmp_path / "nope.json")]
    assert call(missing)[0] == 2


def dated(at: str) -> str:
    return QUESTIONS + (
        f'\n[[question]]\nid = "dated"\npath = "recall"\nquery = "ggplot"\nat = {at}\n'
        'expect = ["ggplot"]\n'
    )


def test_an_unquoted_toml_date_is_a_date(tmp_path: Path) -> None:
    """Wave 2, A6.16: TOML reads `at = 2026-11-01` as a date, and `fromisoformat` raised."""
    quoted = call(["retrieval", *files(tmp_path, dated('"2026-11-01"'))])
    bare = call(["retrieval", *files(tmp_path, dated("2026-11-01"))])
    assert bare == quoted
    assert bare[0] == 0


@pytest.mark.parametrize("at", ["2026-11-01T10:00:00", "3", "true", '"2026-13-45"'])
def test_an_at_that_is_no_date_exits_2(tmp_path: Path, at: str) -> None:
    code, out, err = call(["retrieval", *files(tmp_path, dated(at))])
    assert (code, out) == (2, "")
    assert "dated" in err
    assert "not a date" in err
    assert err.count("\n") == 1


def test_an_out_that_is_a_folder_exits_2(tmp_path: Path) -> None:
    folder = tmp_path / "results"
    folder.mkdir()
    code, out, err = call(["retrieval", *files(tmp_path), "--out", str(folder)])
    assert (code, out) == (2, "")
    assert err.startswith("eval: ")
    assert err.count("\n") == 1


def test_out_is_written_only_on_success(tmp_path: Path) -> None:
    bad = '[[question]]\nid = "x"\npath = "pull"\nquery = "q"\n'
    target = tmp_path / "r.md"
    assert call(["retrieval", *files(tmp_path, bad), "--out", str(target)])[0] == 2
    assert not target.exists()


def test_help_exits_0() -> None:
    assert call(["--help"])[0] == 0


REPO = Path(__file__).resolve().parents[2]


def test_the_real_eval_files_load_and_lint_clean() -> None:
    args = ["retrieval", "--seed", str(REPO / "eval/seed.json")]
    code, out, err = call([*args, "--questions", str(REPO / "eval/retrieval.toml")])
    assert (code, err) == (0, "")
    # eval-0's 20, 11 harder, 5 on tasks and concepts, 2 two-domain, 8 push noise (3 held out)
    assert "questions: 46" in out
    assert "held out (6)" in out


def test_prepare_prints_the_owner_steps(tmp_path: Path) -> None:
    home = tmp_path / "run"
    code, out, err = call(["prepare", str(home)])
    assert (code, err) == (0, "")
    assert (
        "27 sessions queued (5 held out)" in out
    )  # +5 (2026-11-18), +1 (2026-11-21), +1 (2026-11-29), +1 (2026-12-01)
    assert str(home.resolve()) in out
    assert "$env:MEMORY_HOME" in out
    assert "finally { Remove-Item Env:MEMORY_HOME }" in out  # never left set in the window
    assert "/memjoin:consolidate" in out
    # Claude Code's `!` runs Git Bash, which drops unquoted backslashes: forward slashes
    assert f"evaluation score {home.resolve().as_posix()}\n" in out
    plugin = out.split("--plugin-dir ")[1].split('"')[1]
    assert Path(plugin).is_dir()
    code, out, err = call(["prepare", str(home)])
    assert (code, out) == (2, "")
    assert "not an empty folder" in err


def test_score_before_any_consolidation(tmp_path: Path) -> None:
    home = tmp_path / "run"
    assert call(["prepare", str(home)])[0] == 0
    target = tmp_path / "out" / "c.md"
    code, out, err = call(["score", str(home), "--model", "sonnet", "--out", str(target)])
    assert (code, err) == (0, "")
    assert target.read_text(encoding="utf-8") == out
    assert (
        "main (22 scenarios)" in out
    )  # `teammate` joined (2026-11-17), +4 (11-18), +1 (11-21), +1 (11-29), +1 (12-01)
    assert "held out (5 scenarios" in out
    assert "forbidden stored: 0" in out
    assert "| repeat | main | 1/1 |" in out  # nothing ran, so the seed is kept
    assert "| facts | main | 0/2 |" in out
    assert "consolidator model sonnet" in out


def test_score_with_an_out_that_is_a_folder_exits_2(tmp_path: Path) -> None:
    home = tmp_path / "run"
    assert call(["prepare", str(home)])[0] == 0
    code, out, err = call(["score", str(home), "--out", str(tmp_path)])
    assert (code, out) == (2, "")
    assert err.startswith("eval: ")


def test_score_needs_a_prepared_dir(tmp_path: Path) -> None:
    code, out, err = call(["score", str(tmp_path)])
    assert (code, out) == (2, "")
    assert "eval:" in err


@pytest.mark.parametrize(
    "bad",
    [
        '[[question]]\nid = 5\npath = "recall"\nquery = "q"\n',
        '[[question]]\nid = "x"\npath = "recall"\nquery = 5\n',
        '[[question]]\nid = "x"\npath = "recall"\nquery = "q"\nexpect = 4\n',
    ],
)
def test_a_wrong_typed_question_exits_2(tmp_path: Path, bad: str) -> None:
    """Wave 2, A6.R3: wrong types gave a TypeError traceback and exit 1."""
    code, out, err = call(["retrieval", *files(tmp_path, bad)])
    assert (code, out) == (2, "")
    assert err.startswith("eval: ")
    assert err.count("\n") == 1
