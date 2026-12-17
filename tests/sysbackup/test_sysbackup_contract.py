"""The `status.json` contract from sysbackup's side (phase 6 slice 6).

memjoin's card reads the file (`memjoin.core.backup_status`) without importing sysbackup.
Tests may import both: this one checks that the writer keeps the shape of the shared fixture
and that both sides use the same constants and the same stale rule.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

from sysbackup_fakes import FakeRunner

from memjoin.core import backup_status as memjoin_side
from sysbackup.config import DEFAULT_KEEP, BackupSet, Config
from sysbackup.paths import STATUS_NAME, Home
from sysbackup.restic import Restic
from sysbackup.run import run_sets
from sysbackup.status import SCHEMA, STALE_DAYS, read_status, states

FIXTURE = Path(__file__).parents[1] / "fixtures" / "sysbackup_status.json"
NOW = datetime(2026, 11, 28, 4, 30, tzinfo=UTC)


def test_both_sides_share_the_constants() -> None:
    assert memjoin_side.STATUS_NAME == STATUS_NAME
    assert memjoin_side.SCHEMA == SCHEMA
    assert memjoin_side.STALE_DAYS == STALE_DAYS


def test_the_writer_keeps_the_fixtures_shape(tmp_path: Path) -> None:
    folder = tmp_path / "data"
    folder.mkdir()
    (folder / "f.txt").write_bytes(b"x")
    config = Config("repo", DEFAULT_KEEP, (BackupSet("a", folder, ()),))
    home = Home(tmp_path / "sb")
    restic = Restic("restic", "repo", home.password, runner=FakeRunner(), env={})
    run_sets(config, home, restic, now=lambda: NOW)
    written = json.loads(home.status.read_text(encoding="utf-8"))
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert set(written) == set(fixture)
    assert set(written["sets"]["a"]) == set(fixture["sets"]["memjoin"])
    assert set(written["maintenance"]) == set(fixture["maintenance"])
    assert written["schema"] == fixture["schema"]


def test_both_sides_judge_the_fixture_alike(tmp_path: Path) -> None:
    sets = tuple(BackupSet(n, tmp_path / n, ()) for n in ("memjoin", "tasks", "assistant"))
    found = states(Config("r", DEFAULT_KEEP, sets), read_status(FIXTURE), NOW)
    assert [s.name for s in found if s.stale] == ["tasks"]
    (tmp_path / "status.json").write_bytes(FIXTURE.read_bytes())
    notice = memjoin_side.backup_notice(tmp_path, NOW)
    assert notice is not None
    assert "2026-11-23" in notice
