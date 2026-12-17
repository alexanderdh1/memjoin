"""The run lock: one sysbackup run at a time, held by the OS so it dies with the process."""

import subprocess
import sys
from pathlib import Path

import pytest

from sysbackup.lock import Busy, run_lock


def test_a_second_run_is_busy_while_the_first_holds_the_lock(tmp_path: Path) -> None:
    path = tmp_path / "run.lock"
    with run_lock(path), pytest.raises(Busy), run_lock(path):
        pass
    with run_lock(path):  # released
        pass


def test_a_lock_file_left_by_a_dead_process_is_taken(tmp_path: Path) -> None:
    path = tmp_path / "run.lock"
    code = (
        "import sys; sys.path.insert(0, sys.argv[2]);"
        "from sysbackup.lock import run_lock;"
        "from pathlib import Path;"
        "cm = run_lock(Path(sys.argv[1])); cm.__enter__();"
        "import os; os._exit(0)"  # dies holding it, no cleanup
    )
    src = Path(__file__).resolve().parents[2] / "src"
    subprocess.run([sys.executable, "-I", "-c", code, str(path), str(src)], check=True, timeout=30)
    assert path.exists()
    with run_lock(path):
        pass
