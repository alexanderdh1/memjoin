"""`memjoin timer`: what gets installed on each system, with a fake `run`."""

import io
import subprocess
import xml.etree.ElementTree as ET
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from memjoin.adapters.cli.main import main
from memjoin.adapters.cli.timer import NAME, System, run_timer
from memjoin.core.clock import FixedClock, local_date
from memjoin.core.db import connect
from memjoin.core.paths import AUTO_STOPPED
from memjoin.core.sessions import Sessions, StartSource
from memjoin.core.tool_guard import is_consolidate_command

NOW = datetime(2026, 11, 9, 12, 0, tzinfo=UTC)
UNIX_TOOLS = {
    "memjoin": "/home/ex/.local/bin/memjoin",
    "claude": "/opt/claude/bin/claude",
    "systemctl": "/usr/bin/systemctl",
    "loginctl": "/usr/bin/loginctl",
}
WIN_TOOLS = {
    "memjoin": r"C:\Users\Ex\.local\bin\memjoin.exe",
    "claude": r"C:\Users\Ex\AppData\claude.exe",
    "schtasks": r"C:\Windows\System32\schtasks.exe",
}


class _AnyPath(str):
    """Equal to any string: the temporary XML file's path."""

    def __eq__(self, other: object) -> bool:
        return isinstance(other, str)

    __hash__ = str.__hash__


ANY_PATH = _AnyPath()
NS = {"t": "http://schemas.microsoft.com/windows/2004/02/mit/task"}


class Machine:
    """A fake OS: records every command and answers with `codes` or `outputs` by a word in it."""

    def __init__(self, tools: dict[str, str], env: dict[str, str], platform: str) -> None:
        self.tools = dict(tools)
        self.env = env
        self.platform = platform
        self.calls: list[list[str]] = []
        self.codes: dict[str, int] = {}
        self.outputs: dict[str, bytes] = {}
        self.raises: dict[str, OSError] = {}
        self.xml: bytes | None = None

    def run(self, argv: list[str], **_: Any) -> subprocess.CompletedProcess[bytes]:
        self.calls.append(argv)
        if "/Create" in argv:
            self.xml = Path(argv[argv.index("/XML") + 1]).read_bytes()
        for word, exc in self.raises.items():
            if word in argv:
                raise exc
        nothing = "/Query" in argv and self.xml is None and "/Query" not in self.outputs
        code = next((c for w, c in self.codes.items() if w in argv), int(nothing))
        output = next((o for w, o in self.outputs.items() if w in argv), b"")
        if not output and "/Query" in argv and "/XML" in argv and self.xml is not None:
            output = self.xml.decode("utf-16").encode("cp850", "replace")  # as schtasks does
        return subprocess.CompletedProcess(argv, code, output, b"")

    def system(self) -> System:
        return System(self.platform, self.env, self.tools.get, self.run)

    def verbs(self) -> list[str]:
        return [c[2] for c in self.calls if c[0] == "systemctl"]


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The usual data folder, unless a test says otherwise."""
    h = tmp_path / "memory"
    monkeypatch.setattr("memjoin.adapters.cli.timer.default_home", lambda: h)
    h.mkdir()
    connect(h / "memory.db").close()
    return h


@pytest.fixture
def linux(tmp_path: Path) -> Machine:
    env = {"XDG_CONFIG_HOME": str(tmp_path / "cfg"), "USER": "ex"}
    machine = Machine(UNIX_TOOLS, env, "linux")
    return machine


@pytest.fixture
def windows() -> Machine:
    machine = Machine(WIN_TOOLS, {"USERDOMAIN": "PC", "USERNAME": "Ex"}, "win32")
    return machine


def timer(
    machine: Machine,
    home: Path,
    action: str = "install",
    at: str = "03:30",
    clock: FixedClock | None = None,
    os_zone: Any = UTC,
) -> tuple[int, str, str]:
    """`os_zone` stands in for the machine's own zone, which the schedulers use."""
    out, err = io.StringIO(), io.StringIO()
    code = run_timer(
        action,
        at,
        home=home,
        clock=clock or FixedClock(NOW),
        os_zone=os_zone,
        system=machine.system(),
        out=out,
        err=err,
    )
    return code, out.getvalue(), err.getvalue()


def units(machine: Machine) -> Path:
    return Path(machine.env["XDG_CONFIG_HOME"]) / "systemd" / "user"


def service(machine: Machine) -> str:
    return (units(machine) / f"{NAME}.service").read_text(encoding="utf-8")


def timer_unit(machine: Machine) -> str:
    return (units(machine) / f"{NAME}.timer").read_text(encoding="utf-8")


def task(machine: Machine) -> ET.Element:
    assert machine.xml is not None
    assert machine.xml.startswith(b"\xff\xfe")  # UTF-16 with a byte order mark
    return ET.fromstring(machine.xml.decode("utf-16"))


def text(root: ET.Element, path: str) -> str:
    found = root.find(path, NS)
    assert found is not None, path
    return found.text or ""


def arguments(machine: Machine) -> str:
    return text(task(machine), ".//t:Exec/t:Arguments")


# --- Linux ---


def test_linux_install(linux: Machine, home: Path) -> None:
    code, out, err = timer(linux, home)
    assert (code, err) == (0, "")
    assert "03:30" in out
    assert linux.verbs() == ["daemon-reload", "enable"]
    assert linux.calls[1][:4] == ["systemctl", "--user", "enable", "--now"]
    assert linux.calls[1][4] == f"{NAME}.timer"


def test_linux_unit_files_that_cant_be_written(linux: Machine, home: Path) -> None:
    units(linux).parent.mkdir(parents=True)
    units(linux).write_text("a file where the folder should be", encoding="utf-8")
    code, _, err = timer(linux, home)
    assert code == 1
    assert "could not write" in err
    assert linux.verbs() == []


def test_the_service_runs_auto_with_absolute_paths_and_no_output(
    linux: Machine, home: Path
) -> None:
    timer(linux, home)
    unit = service(linux)
    assert 'ExecStart="/home/ex/.local/bin/memjoin" consolidate --auto\n' in unit
    assert (
        'Environment="PATH=/home/ex/.local/bin:/opt/claude/bin:/usr/local/bin:/usr/bin:/bin"\n'
    ) in unit
    assert "Type=oneshot\n" in unit
    assert "StandardOutput=null\n" in unit
    assert "StandardError=null\n" in unit
    assert "MEMORY_HOME" not in unit


def test_the_service_keeps_a_custom_data_folder(
    linux: Machine, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("memjoin.adapters.cli.timer.default_home", lambda: home.parent)
    linux.env["MEMORY_HOME"] = "anything"
    timer(linux, home)
    expected = str(home.resolve()).replace("\\", "\\\\")
    assert f'Environment="MEMORY_HOME={expected}"\n' in service(linux)


def test_a_relative_data_folder_becomes_absolute(
    linux: Machine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "rel").mkdir()
    connect(tmp_path / "rel" / "memory.db").close()
    linux.env["MEMORY_HOME"] = "rel"
    timer(linux, Path("rel"))
    expected = str((tmp_path / "rel").resolve()).replace("\\", "\\\\")
    assert f'Environment="MEMORY_HOME={expected}"\n' in service(linux)


def test_a_command_found_through_a_relative_path_is_refused(linux: Machine, home: Path) -> None:
    linux.tools["claude"] = "bin/claude"
    code, _, err = timer(linux, home)
    assert code == 1
    assert "relative" in err
    assert not units(linux).exists()


def test_unit_files_that_cannot_be_written(linux: Machine, home: Path, tmp_path: Path) -> None:
    (tmp_path / "a-file").write_text("x", encoding="utf-8")
    linux.env["XDG_CONFIG_HOME"] = str(tmp_path / "a-file")
    code, out, err = timer(linux, home)
    assert (code, out) == (1, "")
    assert err.count("\n") == 1
    assert "Traceback" not in err
    assert linux.calls == []


def test_odd_characters_in_a_unit(linux: Machine, home: Path) -> None:
    linux.tools["memjoin"] = '/home/a b/100%/$x/me"m/memjoin'
    linux.tools["claude"] = "/home/æ ø/claude"
    timer(linux, home)
    unit = service(linux)
    assert r'ExecStart="/home/a b/100%%/$$x/me\"m/memjoin" consolidate --auto' in unit
    assert "/home/æ ø:" in unit
    assert r"PATH=/home/a b/100%%/$x/me\"m:" in unit  # Environment= doesn't expand `$`


def test_the_timer_unit(linux: Machine, home: Path) -> None:
    timer(linux, home, at="23:59")
    unit = timer_unit(linux)
    assert "OnCalendar=*-*-* 23:59:00\n" in unit
    assert "Persistent=true\n" in unit
    assert "WantedBy=timers.target\n" in unit


def test_installing_again_replaces_it(linux: Machine, home: Path) -> None:
    timer(linux, home, at="01:00")
    assert timer(linux, home, at="02:00")[0] == 0
    assert "OnCalendar=*-*-* 02:00:00\n" in timer_unit(linux)


def test_a_note_when_linger_is_off(linux: Machine, home: Path) -> None:
    linux.outputs["show-user"] = b"Linger=no\n"
    _, out, _ = timer(linux, home)
    assert "next login" in out
    assert "enable-linger ex" in out


@pytest.mark.parametrize("output", [b"Linger=yes\n", b"something else\n", b""])
def test_no_note_otherwise(linux: Machine, home: Path, output: bytes) -> None:
    linux.outputs["show-user"] = output
    assert "enable-linger" not in timer(linux, home)[1]


def test_no_loginctl_is_no_problem(linux: Machine, home: Path) -> None:
    del linux.tools["loginctl"]
    code, out, _ = timer(linux, home)
    assert code == 0
    assert "enable-linger" not in out


def test_no_user_name_is_no_problem(linux: Machine, home: Path) -> None:
    del linux.env["USER"]
    assert timer(linux, home)[0] == 0


@pytest.mark.parametrize(
    ("missing", "named"),
    [("claude", "claude"), ("memjoin", "memjoin"), ("systemctl", "systemd")],
)
def test_a_missing_command_installs_nothing(
    linux: Machine, home: Path, missing: str, named: str
) -> None:
    del linux.tools[missing]
    code, out, err = timer(linux, home)
    assert (code, out) == (1, "")
    assert named in err
    assert err.count("\n") == 1
    assert linux.calls == []
    assert not units(linux).exists()


def test_no_database_installs_nothing(linux: Machine, tmp_path: Path) -> None:
    code, _, err = timer(linux, tmp_path / "nowhere")
    assert code == 1
    assert "memjoin init" in err
    assert not units(linux).exists()


@pytest.mark.parametrize("step", ["enable", "daemon-reload"])
def test_a_failing_systemctl_leaves_no_half_install(linux: Machine, home: Path, step: str) -> None:
    linux.codes[step] = 1
    code, _, err = timer(linux, home)
    assert code == 1
    assert err.count("\n") == 1
    assert not (units(linux) / f"{NAME}.service").exists()
    assert not (units(linux) / f"{NAME}.timer").exists()


def test_a_systemctl_that_cannot_start(linux: Machine, home: Path) -> None:
    linux.raises["enable"] = PermissionError("no")
    code, _, err = timer(linux, home)
    assert code == 1
    assert "Traceback" not in err
    assert not (units(linux) / f"{NAME}.timer").exists()


def test_a_control_character_in_a_path_is_refused(linux: Machine, home: Path) -> None:
    linux.tools["memjoin"] = "/home/x\nExecStartPre=/bin/evil/memjoin"
    code, _, _ = timer(linux, home)
    assert code == 1
    assert not units(linux).exists()


def test_linux_status(linux: Machine, home: Path) -> None:
    assert timer(linux, home, "status") == (0, "timer: installed\n", "")
    linux.codes["is-enabled"] = 1
    assert timer(linux, home, "status") == (0, "timer: not installed\n", "")


def test_linux_remove(linux: Machine, home: Path) -> None:
    timer(linux, home)
    linux.calls.clear()
    code, out, _ = timer(linux, home, "remove")
    assert code == 0
    assert "removed" in out
    assert linux.verbs() == ["disable", "daemon-reload"]
    assert list(units(linux).iterdir()) == []


def test_removing_nothing(linux: Machine, home: Path) -> None:
    code, out, _ = timer(linux, home, "remove")
    assert code == 0
    assert "no timer" in out
    assert linux.calls == []


@pytest.mark.parametrize("left", ["service", "timer"])
def test_remove_cleans_up_a_half_install(linux: Machine, home: Path, left: str) -> None:
    units(linux).mkdir(parents=True)
    (units(linux) / f"{NAME}.{left}").write_text("x", encoding="utf-8")
    assert timer(linux, home, "remove")[0] == 0
    assert list(units(linux).iterdir()) == []


# --- what status says besides installed ---


def test_status_reports_a_stop(linux: Machine, home: Path) -> None:
    (home / AUTO_STOPPED).parent.mkdir()
    (home / AUTO_STOPPED).write_text("2026-11-09T01:00:00Z", encoding="utf-8")
    _, out, _ = timer(linux, home, "status")
    assert out.startswith("timer: installed")
    assert "stopped since 2026-11-09T01:00:00Z" in out
    assert "memjoin doctor" in out


def test_status_reports_a_command_that_moved(linux: Machine, home: Path) -> None:
    del linux.tools["claude"]
    _, out, _ = timer(linux, home, "status")
    assert "claude" in out
    assert "memjoin timer install" in out


def test_status_does_not_warn_about_a_timer_that_is_not_there(linux: Machine, home: Path) -> None:
    del linux.tools["claude"]
    linux.codes["is-enabled"] = 1
    assert timer(linux, home, "status")[1] == "timer: not installed\n"


def test_installing_while_stopped_says_so(linux: Machine, home: Path) -> None:
    (home / AUTO_STOPPED).parent.mkdir()
    (home / AUTO_STOPPED).write_text("2026-11-09T01:00:00Z", encoding="utf-8")
    code, out, _ = timer(linux, home)
    assert code == 0
    assert "--resume" in out


# --- Windows ---


def test_windows_install(windows: Machine, home: Path) -> None:
    code, out, err = timer(windows, home)
    assert (code, err) == (0, "")
    assert "first run is tomorrow at 03:30" in out
    argv = windows.calls[-1]
    assert argv[:3] == ["schtasks", "/Create", "/TN"]
    assert argv[3] == NAME
    assert "/F" in argv


def test_the_task_settings(windows: Machine, home: Path) -> None:
    timer(windows, home)
    root = task(windows)
    assert text(root, ".//t:Settings/t:StartWhenAvailable") == "true"
    assert text(root, ".//t:Settings/t:DisallowStartIfOnBatteries") == "false"
    assert text(root, ".//t:Settings/t:StopIfGoingOnBatteries") == "false"
    assert text(root, ".//t:Settings/t:RunOnlyIfNetworkAvailable") == "true"
    assert text(root, ".//t:Settings/t:MultipleInstancesPolicy") == "IgnoreNew"
    assert text(root, ".//t:Settings/t:ExecutionTimeLimit") == "PT2H"
    assert text(root, ".//t:Principal/t:LogonType") == "InteractiveToken"
    assert text(root, ".//t:Principal/t:RunLevel") == "LeastPrivilege"
    assert text(root, ".//t:Principal/t:UserId") == "PC\\Ex"


def test_the_task_runs_auto_hidden_with_no_output_file(windows: Machine, home: Path) -> None:
    timer(windows, home)
    root = task(windows)
    assert text(root, ".//t:Exec/t:Command") == "powershell.exe"
    args = arguments(windows)
    assert args.startswith("-NoProfile -NonInteractive -WindowStyle Hidden -Command ")
    assert r"& 'C:\Users\Ex\.local\bin\memjoin.exe' consolidate --auto" in args
    assert r"$env:PATH='C:\Users\Ex\.local\bin;C:\Users\Ex\AppData;'+$env:PATH" in args
    assert "MEMORY_HOME" not in args
    assert ">" not in args
    assert "Transcript" not in args


def test_the_task_keeps_a_custom_data_folder(
    windows: Machine, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("memjoin.adapters.cli.timer.default_home", lambda: home.parent)
    windows.env["MEMORY_HOME"] = "anything"
    timer(windows, home)
    assert f"$env:MEMORY_HOME='{home.resolve()}';" in arguments(windows)


def test_typographic_quotes_are_doubled_too(windows: Machine, home: Path) -> None:
    windows.tools["memjoin"] = "C:\\Users\\O\u2019Neil\\memjoin.exe"
    timer(windows, home)
    assert "& 'C:\\Users\\O\u2019\u2019Neil\\memjoin.exe'" in arguments(windows)


def test_a_temp_file_that_cannot_be_written(windows: Machine, home: Path) -> None:
    (home / f"{NAME}.xml").mkdir()
    code, _, err = timer(windows, home)
    assert code == 1
    assert "Traceback" not in err
    assert not any("/Create" in c for c in windows.calls)


def test_odd_characters_in_a_task(windows: Machine, home: Path) -> None:
    windows.tools["memjoin"] = r"C:\Users\First O'Læ & $x`y\memjoin.exe"
    timer(windows, home)
    args = arguments(windows)  # parsed, so the XML escaping round-trips
    assert r"& 'C:\Users\First O''Læ & $x`y\memjoin.exe' consolidate --auto" in args


def test_a_double_quote_in_a_windows_path_is_refused(windows: Machine, home: Path) -> None:
    windows.tools["memjoin"] = r'C:\a"b\memjoin.exe'
    assert timer(windows, home)[0] == 1
    assert windows.calls == []


@pytest.mark.parametrize(
    ("now", "zone", "boundary"),
    [
        pytest.param(NOW, UTC, "2026-11-10T03:30:00", id="ordinary"),
        pytest.param(
            datetime(2026, 11, 30, 22, 59, tzinfo=UTC), UTC, "2026-12-01T03:30:00", id="month-end"
        ),
        pytest.param(
            datetime(2026, 12, 31, 23, 59, tzinfo=UTC), UTC, "2027-01-01T03:30:00", id="year-end"
        ),
        pytest.param(
            datetime(2026, 12, 31, 23, 30, tzinfo=UTC),
            ZoneInfo("Europe/Berlin"),
            "2027-01-02T03:30:00",
            id="already-tomorrow-locally",
        ),
    ],
)
def test_the_first_run_is_tomorrow_in_local_time(
    windows: Machine, home: Path, now: datetime, zone: Any, boundary: str
) -> None:
    timer(windows, home, clock=FixedClock(now), os_zone=zone)
    assert text(task(windows), ".//t:CalendarTrigger/t:StartBoundary") == boundary


def test_the_temp_file_goes_away(windows: Machine, home: Path) -> None:
    before = set(home.iterdir())
    timer(windows, home)
    assert set(home.iterdir()) == before


def test_a_refused_task_leaves_no_temp_file(windows: Machine, home: Path) -> None:
    before = set(home.iterdir())
    windows.codes["/Create"] = 1
    code, _, err = timer(windows, home)
    assert code == 1
    assert err.count("\n") == 1
    assert set(home.iterdir()) == before


def test_a_schtasks_that_cannot_start_leaves_no_temp_file(windows: Machine, home: Path) -> None:
    before = set(home.iterdir())
    windows.raises["/Create"] = PermissionError("no")
    code, _, err = timer(windows, home)
    assert code == 1
    assert "Traceback" not in err
    assert set(home.iterdir()) == before


def test_windows_needs_a_user_name(windows: Machine, home: Path) -> None:
    del windows.env["USERNAME"]
    assert timer(windows, home)[0] == 1
    assert windows.calls == []


def test_windows_without_schtasks(windows: Machine, home: Path) -> None:
    del windows.tools["schtasks"]
    assert timer(windows, home)[0] == 1


def test_windows_status_uses_the_exit_code_only(windows: Machine, home: Path) -> None:
    windows.outputs["/Query"] = "Opgavenavn: æøå".encode()
    assert timer(windows, home, "status")[1] == "timer: installed\n"
    windows.codes["/Query"] = 1
    assert timer(windows, home, "status")[1] == "timer: not installed\n"


def test_windows_remove(windows: Machine, home: Path) -> None:
    timer(windows, home)
    code, out, _ = timer(windows, home, "remove")
    assert code == 0
    assert "removed" in out
    assert ["schtasks", "/Delete", "/TN", NAME, "/F"] in windows.calls


def test_windows_removing_nothing(windows: Machine, home: Path) -> None:
    windows.codes["/Query"] = 1
    code, out, _ = timer(windows, home, "remove")
    assert code == 0
    assert "no timer" in out
    assert not any("/Delete" in c for c in windows.calls)


# --- whose timer it is (2026-12-16: a rehearsal's folder removed the real daily run) ---


@pytest.fixture(params=["linux", "windows"])
def machine(request: pytest.FixtureRequest) -> Machine:
    found: Machine = request.getfixturevalue(request.param)
    return found


def still_there(machine: Machine) -> bool:
    if machine.platform == "win32":
        return not any("/Delete" in c or "/Create" in c for c in machine.calls)
    return len(list(units(machine).iterdir())) == 2 and "disable" not in machine.verbs()


def run_text(machine: Machine) -> object:
    if machine.platform == "win32":
        return machine.xml
    return (service(machine), timer_unit(machine))


@pytest.mark.parametrize(
    ("installed_for", "removed_for", "gone"),
    [
        (None, "other", False),  # the real one, and a command for a throwaway folder
        ("other", None, False),
        ("other", "another", False),
        ("other", "oth", False),  # the start of the name isn't the name
        ("sm\u00f8r 'x' & %d", "sm\u00f8r 'x' & %d", True),
        ("other", "other", True),
        (None, None, True),
    ],
)
def test_only_its_own_folder_removes_a_timer(
    machine: Machine,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    installed_for: str | None,
    removed_for: str | None,
    gone: bool,
) -> None:
    monkeypatch.setattr("memjoin.adapters.cli.timer.default_home", lambda: tmp_path / "usual")

    def folder(name: str | None) -> Path:
        machine.env.pop("MEMORY_HOME", None)
        path = tmp_path / (name or "usual")
        if name:
            machine.env["MEMORY_HOME"] = str(path)
        path.mkdir(exist_ok=True)
        (path / "memory.db").touch()
        return path

    assert timer(machine, folder(installed_for))[0] == 0
    before = run_text(machine)
    machine.calls.clear()
    code, _, err = timer(machine, folder(removed_for), at="05:05")  # nor does it replace one
    assert (code, "another data folder" in err) == (int(not gone), not gone)
    assert (run_text(machine) == before) is not gone
    machine.calls.clear()
    code, out, err = timer(machine, folder(removed_for), "remove")
    assert still_there(machine) is not gone
    assert (code, "removed" in out, "another data folder" in err) == (int(not gone), gone, not gone)


def test_a_worktrees_own_folder_is_not_the_usual_one(
    machine: Machine, home: Path, tmp_path: Path
) -> None:
    """There `MEMORY_HOME` is unset too, and the data folder is a throwaway one."""
    assert timer(machine, home)[0] == 0
    machine.calls.clear()
    code, _, err = timer(machine, tmp_path / "worktree" / ".memory-home", "remove")
    assert (code, "another data folder" in err, still_there(machine)) == (1, True, True)


def test_the_usual_folder_by_name_is_the_usual_folder(
    machine: Machine, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("memjoin.adapters.cli.timer.default_home", lambda: home)
    assert timer(machine, home)[0] == 0
    machine.env["MEMORY_HOME"] = str(home)
    assert timer(machine, home, "remove")[0] == 0


def test_a_task_that_cannot_be_read_stays(windows: Machine, home: Path) -> None:
    timer(windows, home)
    windows.calls.clear()
    windows.outputs["/XML"] = b"<Task/>"
    for action in ("remove", "install"):
        code, _, err = timer(windows, home, action)
        assert (code, "so it stays" in err, still_there(windows)) == (1, True, True)


@pytest.mark.parametrize("action", ["install", "remove"])
def test_a_service_that_cannot_be_read_stays(linux: Machine, home: Path, action: str) -> None:
    timer(linux, home)
    path = units(linux) / f"{NAME}.service"
    path.write_bytes(b"\xff\xfe")
    code, _, err = timer(linux, home, action)
    assert (code, "so it stays" in err, path.read_bytes()) == (1, True, b"\xff\xfe")


# --- the name before the rename (D-046) is no longer touched (2026-12-12) ---

OLD_NAME = "memlayer-consolidate"


def test_linux_leaves_a_timer_under_the_old_name_alone(linux: Machine, home: Path) -> None:
    units(linux).mkdir(parents=True, exist_ok=True)
    for kind in ("service", "timer"):
        (units(linux) / f"{OLD_NAME}.{kind}").write_text("x", encoding="utf-8")
    for action in ("install", "status", "remove"):
        out = timer(linux, home, action)[1]
        assert "old timer" not in out, action
    assert not any(OLD_NAME in " ".join(c) for c in linux.calls)
    assert sorted(p.name for p in units(linux).iterdir()) == [
        f"{OLD_NAME}.service",
        f"{OLD_NAME}.timer",
    ]


def test_windows_leaves_a_task_under_the_old_name_alone(windows: Machine, home: Path) -> None:
    for action in ("install", "status", "remove"):
        code, out, _ = timer(windows, home, action)
        assert (code, "old timer" in out) == (0, False), action
    assert not any(OLD_NAME in c for c in windows.calls)
    assert ["schtasks", "/Delete", "/TN", NAME, "/F"] in windows.calls


# --- other systems and the command line ---


@pytest.mark.parametrize("action", ["install", "status", "remove"])
def test_an_unsupported_system(home: Path, action: str) -> None:
    code, out, err = timer(Machine(UNIX_TOOLS, {}, "darwin"), home, action)
    assert (code, out) == (1, "")
    assert err.count("\n") == 1


def cli(home: Path, machine: Machine, *argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(
        list(argv),
        stdout=out,
        stderr=err,
        env={**machine.env, "MEMORY_HOME": str(home)},
        now=NOW,
        cwd="/x",
        git=None,
        find_command=machine.tools.get,
        run_command=machine.run,
        platform=machine.platform,
    )
    return code, out.getvalue(), err.getvalue()


def test_the_first_day_follows_the_machine_not_the_config_zone(
    windows: Machine, tmp_path: Path
) -> None:
    """Wave 2, A6.12: Task Scheduler reads a boundary without an offset as the machine's local
    time, so a config zone a day ahead (UTC+14 at noon UTC) put the first run a day late."""
    home = tmp_path / "m"
    assert cli(home, windows, "init")[0] == 0
    (home / "config.toml").write_text('[time]\nzone = "Pacific/Kiritimati"\n', encoding="utf-8")
    assert cli(home, windows, "timer", "install")[0] == 0
    tomorrow = local_date(NOW, None) + timedelta(days=1)
    boundary = text(task(windows), ".//t:CalendarTrigger/t:StartBoundary")
    assert boundary == f"{tomorrow.isoformat()}T03:30:00"


@pytest.mark.parametrize("at", ["00:00", "23:59"])
def test_the_edges_of_the_day(linux: Machine, tmp_path: Path, at: str) -> None:
    home = tmp_path / "m"
    assert cli(home, linux, "init")[0] == 0
    assert cli(home, linux, "timer", "install", "--at", at)[0] == 0
    assert f"OnCalendar=*-*-* {at}:00\n" in timer_unit(linux)


def test_the_default_time(linux: Machine, tmp_path: Path) -> None:
    home = tmp_path / "m"
    assert cli(home, linux, "init")[0] == 0
    assert cli(home, linux, "timer", "install")[0] == 0
    assert "OnCalendar=*-*-* 03:30:00\n" in timer_unit(linux)


@pytest.mark.parametrize("at", ["24:00", "12:60", "3:30", "ab", "", " 03:30", "03:30:00", "٠٣:٣٠"])
def test_a_bad_time(linux: Machine, tmp_path: Path, at: str) -> None:
    home = tmp_path / "m"
    assert cli(home, linux, "init")[0] == 0
    assert cli(home, linux, "timer", "install", "--at", at)[0] == 2
    assert not units(linux).exists()


def test_timer_needs_an_action(linux: Machine, tmp_path: Path) -> None:
    assert cli(tmp_path / "m", linux, "timer")[0] == 2


@pytest.mark.parametrize("action", ["status", "remove"])
def test_status_and_remove_work_before_init(linux: Machine, tmp_path: Path, action: str) -> None:
    linux.codes["is-enabled"] = 1
    assert cli(tmp_path / "never-made", linux, "timer", action)[0] == 0


@pytest.mark.parametrize("action", ["status", "remove"])
def test_a_broken_config_does_not_get_in_the_way(
    linux: Machine, tmp_path: Path, action: str
) -> None:
    home = tmp_path / "m"
    assert cli(home, linux, "init")[0] == 0
    (home / "config.toml").write_text("not = [valid", encoding="utf-8")
    code, _, err = cli(home, linux, "timer", action)
    assert (code, err) == (0, "")


def test_installing_consolidates_nothing(linux: Machine, tmp_path: Path) -> None:
    home = tmp_path / "m"
    assert cli(home, linux, "init")[0] == 0
    conn = connect(home / "memory.db")
    Sessions(conn, FixedClock(NOW)).start(
        "a", cwd="/w", transcript_src=None, source=StartSource.STARTUP
    )
    conn.close()
    assert cli(home, linux, "timer", "install")[0] == 0
    conn = connect(home / "memory.db")
    assert conn.execute("SELECT count(*) FROM consolidation_runs").fetchone()[0] == 0
    conn.close()
    assert not any("claude" in c[0] for c in linux.calls)


def test_the_consolidator_agent_cannot_touch_the_timer() -> None:
    assert is_consolidate_command("memjoin timer install") is False
