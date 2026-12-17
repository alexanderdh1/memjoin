"""`sysbackup timer`: what gets installed on each system, with a fake OS (phase 6 slice 4).

Written fresh after memjoin's `adapters/cli/timer.py` (sysbackup imports nothing from it).
Paths are plain strings, never `Path`, so the Windows cases mean the same on Linux CI.
"""

import argparse
import io
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from sysbackup.cli import main
from sysbackup.paths import Home
from sysbackup.timer import NAME, System, at_time, run_timer

TODAY = date(2026, 11, 28)
REMOTE = "rclone:b2:sysbackup-x7k2/sysbackup"
UNIX_TOOLS = {
    "sysbackup": "/home/ex/.local/bin/sysbackup",
    "restic": "/usr/local/bin/restic",
    "rclone": "/usr/bin/rclone",
    "systemctl": "/usr/bin/systemctl",
    "loginctl": "/usr/bin/loginctl",
}
WIN_TOOLS = {
    "sysbackup": r"C:\Users\Ex\.local\bin\sysbackup.exe",
    "restic": r"C:\Tools\restic\restic.exe",
    "rclone": r"C:\Tools\rclone\rclone.exe",
    "schtasks": r"C:\Windows\System32\schtasks.exe",
}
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
        self.xml_path: Path | None = None

    def run(self, argv: list[str], **_: Any) -> subprocess.CompletedProcess[bytes]:
        self.calls.append(argv)
        if "/Create" in argv:
            self.xml_path = Path(argv[argv.index("/XML") + 1])
            self.xml = self.xml_path.read_bytes()
        for word, exc in self.raises.items():
            if word in argv:
                raise exc
        nothing = "/Query" in argv and self.xml is None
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
def home(tmp_path: Path) -> Home:
    h = Home(tmp_path / "sb")
    h.root.mkdir()
    h.config.write_text(f'repository = "{REMOTE}"\n', encoding="utf-8")
    return h


@pytest.fixture
def linux(tmp_path: Path) -> Machine:
    return Machine(UNIX_TOOLS, {"XDG_CONFIG_HOME": str(tmp_path / "cfg"), "USER": "ex"}, "linux")


@pytest.fixture
def windows() -> Machine:
    return Machine(WIN_TOOLS, {"USERDOMAIN": "PC", "USERNAME": "Ex"}, "win32")


def timer(
    machine: Machine,
    home: Home,
    action: str = "install",
    at: str = "04:30",
    repository: str = REMOTE,
    today: date = TODAY,
    usual: Path | None = None,
) -> tuple[int, str, str]:
    """`home` is the usual folder, unless a test names another."""
    out, err = io.StringIO(), io.StringIO()
    code = run_timer(
        action,
        at,
        home=home,
        usual=usual or home.root,
        repository=repository,
        today=today,
        system=machine.system(),
        out=out,
        err=err,
    )
    return code, out.getvalue(), err.getvalue()


def units(machine: Machine) -> Path:
    return Path(machine.env["XDG_CONFIG_HOME"]) / "systemd" / "user"


def service(machine: Machine) -> str:
    return (units(machine) / f"{NAME}.service").read_text(encoding="utf-8")


def task(machine: Machine) -> ET.Element:
    assert machine.xml is not None
    return ET.fromstring(machine.xml.decode("utf-16"))


def arguments(machine: Machine) -> str:
    found = task(machine).find("t:Actions/t:Exec/t:Arguments", NS)
    assert found is not None
    assert found.text is not None
    return found.text


# --- --at ---


@pytest.mark.parametrize("text", ["04:30", "00:00", "23:59"])
def test_a_good_time(text: str) -> None:
    assert at_time(text) == text


@pytest.mark.parametrize("text", ["4:30", "24:00", "04:60", "04:30:00", "", " 04:30"])
def test_a_bad_time(text: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        at_time(text)


# --- Linux ---


def test_linux_install_writes_a_catch_up_timer(linux: Machine, home: Home) -> None:
    code, out, err = timer(linux, home)
    assert (code, err) == (0, "")
    text = service(linux)
    assert "Type=oneshot" in text
    assert "After=network-online.target" in text
    assert "Wants=network-online.target" in text
    assert 'Environment="PATH=/home/ex/.local/bin:/usr/local/bin:/usr/bin:/bin"' in text
    assert 'ExecStart="/home/ex/.local/bin/sysbackup" run' in text
    assert "SYSBACKUP_HOME" not in text
    timer_text = (units(linux) / f"{NAME}.timer").read_text(encoding="utf-8")
    assert "OnCalendar=*-*-* 04:30:00" in timer_text
    assert "Persistent=true" in timer_text
    assert linux.verbs() == ["daemon-reload", "enable"]
    assert "timer installed" in out


def test_linux_carries_the_sysbackup_and_rclone_settings(
    linux: Machine, home: Home, tmp_path: Path
) -> None:
    linux.env["SYSBACKUP_HOME"] = str(home.root)
    linux.env["RCLONE_CONFIG"] = "/home/ex/secrets/rclone.conf"
    assert timer(linux, home)[0] == 0
    text = service(linux)
    escaped = str(home.root.resolve()).replace(chr(92), chr(92) * 2)  # systemd's escaping
    assert f'Environment="SYSBACKUP_HOME={escaped}"' in text
    assert 'Environment="RCLONE_CONFIG=/home/ex/secrets/rclone.conf"' in text


def test_linux_escapes_unit_values(linux: Machine, home: Home) -> None:
    linux.tools["sysbackup"] = "/home/e$x/100%/bin/sysbackup"
    assert timer(linux, home)[0] == 0
    text = service(linux)
    assert 'ExecStart="/home/e$$x/100%%/bin/sysbackup" run' in text
    assert "/home/e$x/100%%/bin:" in text


def test_linux_path_has_each_folder_once(linux: Machine, home: Home) -> None:
    linux.tools["restic"] = "/home/ex/.local/bin/restic"
    linux.tools["rclone"] = "/home/ex/.local/bin/rclone"
    assert timer(linux, home)[0] == 0
    assert 'Environment="PATH=/home/ex/.local/bin:/usr/local/bin:/usr/bin:/bin"' in service(linux)


def test_linux_adds_restic_and_rclone_folders(linux: Machine, home: Home) -> None:
    linux.tools["restic"] = "/opt/restic/restic"
    linux.tools["rclone"] = "/opt/rclone/rclone"
    assert timer(linux, home)[0] == 0
    assert (
        'Environment="PATH=/home/ex/.local/bin:/opt/restic:/opt/rclone:/usr/local/bin:/usr/bin:/bin"'
        in service(linux)
    )


def test_linux_linger_note(linux: Machine, home: Home) -> None:
    linux.outputs["Linger"] = b"Linger=no\n"
    _, out, _ = timer(linux, home)
    assert "sudo loginctl enable-linger ex" in out


@pytest.mark.parametrize("verb", ["daemon-reload", "enable"])
def test_linux_a_failed_systemctl_leaves_nothing(linux: Machine, home: Home, verb: str) -> None:
    linux.codes[verb] = 1
    code, _, err = timer(linux, home)
    assert code == 1
    assert "not installed" in err
    assert not (units(linux) / f"{NAME}.service").exists()
    assert not (units(linux) / f"{NAME}.timer").exists()


def test_linux_unit_files_that_cant_be_written(linux: Machine, home: Home) -> None:
    units(linux).parent.mkdir(parents=True)
    units(linux).write_text("a file where the folder should be", encoding="utf-8")
    code, _, err = timer(linux, home)
    assert code == 1
    assert "could not write" in err
    assert linux.verbs() == []


def test_linux_without_systemctl(linux: Machine, home: Home) -> None:
    del linux.tools["systemctl"]
    code, _, err = timer(linux, home)
    assert (code, "systemd" in err) == (1, True)


def test_linux_install_twice_replaces(linux: Machine, home: Home) -> None:
    timer(linux, home, at="04:30")
    assert timer(linux, home, at="05:15")[0] == 0
    assert "OnCalendar=*-*-* 05:15:00" in (units(linux) / f"{NAME}.timer").read_text(
        encoding="utf-8"
    )


def test_linux_status_and_remove(linux: Machine, home: Home) -> None:
    linux.codes["is-enabled"] = 1
    assert timer(linux, home, "status")[1] == "timer: not installed\n"
    timer(linux, home)
    linux.codes["is-enabled"] = 0
    assert timer(linux, home, "status")[1] == "timer: installed\n"
    del linux.tools["restic"]
    assert timer(linux, home, "status")[1] == (
        "timer: installed · not on PATH: restic; fix that and run sysbackup timer install\n"
    )
    assert timer(linux, home, "remove")[1] == "timer removed\n"
    assert not (units(linux) / f"{NAME}.service").exists()
    assert timer(linux, home, "remove")[1] == "no timer installed\n"


# --- Windows ---


def test_windows_install_registers_a_daily_task_from_tomorrow(windows: Machine, home: Home) -> None:
    code, out, err = timer(windows, home)
    assert (code, err) == (0, "")
    [create] = [c for c in windows.calls if "/Create" in c]
    assert create[:4] == ["schtasks", "/Create", "/TN", NAME]
    root = task(windows)
    boundary = root.find("t:Triggers/t:CalendarTrigger/t:StartBoundary", NS)
    assert boundary is not None
    assert boundary.text == "2026-11-29T04:30:00"
    found = root.find("t:Settings", NS)
    assert found is not None
    settings = {child.tag.split("}")[1]: child.text for child in found}
    assert settings["StartWhenAvailable"] == "true"
    assert settings["RunOnlyIfNetworkAvailable"] == "true"
    assert settings["MultipleInstancesPolicy"] == "IgnoreNew"
    assert settings["ExecutionTimeLimit"] == "PT12H"  # a first upload takes a while
    user = root.find("t:Principals/t:Principal/t:UserId", NS)
    assert user is not None
    assert user.text == "PC\\Ex"
    args = arguments(windows)
    assert r"$env:PATH='C:\Users\Ex\.local\bin;C:\Tools\restic;C:\Tools\rclone;'+$env:PATH" in args
    assert args.endswith(r"& 'C:\Users\Ex\.local\bin\sysbackup.exe' run; exit $LASTEXITCODE" + '"')
    assert windows.xml_path is not None
    assert not windows.xml_path.exists()  # the temporary XML is gone
    assert "first run is tomorrow at 04:30" in out


def test_windows_first_day_follows_the_given_local_date(windows: Machine, home: Home) -> None:
    timer(windows, home, today=date(2026, 12, 31))
    boundary = task(windows).find("t:Triggers/t:CalendarTrigger/t:StartBoundary", NS)
    assert boundary is not None
    assert boundary.text == "2027-01-01T04:30:00"


def test_windows_carries_settings_and_quotes(windows: Machine, home: Home) -> None:
    windows.env["SYSBACKUP_HOME"] = str(home.root)
    windows.env["RCLONE_CONFIG"] = r"C:\Users\Ex\secret's\rclone.conf"
    windows.tools["sysbackup"] = r"C:\Users\O" + chr(0x2019) + r"Neil\bin\sysbackup.exe"
    windows.env["USERNAME"] = "A&B<C"
    assert timer(windows, home)[0] == 0
    args = arguments(windows)
    assert f"$env:SYSBACKUP_HOME='{home.root.resolve()}'" in args
    assert r"$env:RCLONE_CONFIG='C:\Users\Ex\secret''s\rclone.conf'" in args
    assert "O" + chr(0x2019) * 2 + "Neil" in args
    user = task(windows).find("t:Principals/t:Principal/t:UserId", NS)
    assert user is not None
    assert user.text == "PC\\A&B<C"  # escaped in the XML, read back whole


def test_windows_a_failed_schtasks_still_removes_the_xml(windows: Machine, home: Home) -> None:
    windows.codes["/Create"] = 5
    code, _, err = timer(windows, home)
    assert code == 1
    assert "exit 5" in err
    assert windows.xml_path is not None
    assert not windows.xml_path.exists()


def test_windows_schtasks_that_cant_run(windows: Machine, home: Home) -> None:
    windows.raises["/Create"] = OSError("nope")
    code, _, err = timer(windows, home)
    assert code == 1
    assert "could not run" in err


def test_windows_a_double_quote_in_a_path_is_refused(windows: Machine, home: Home) -> None:
    windows.tools["restic"] = 'C:\\odd"name\\restic.exe'
    code, _, err = timer(windows, home)
    assert code == 1
    assert "double quote" in err
    assert windows.calls == []


def test_windows_status_and_remove(windows: Machine, home: Home) -> None:
    assert timer(windows, home, "status")[1] == "timer: not installed\n"
    assert timer(windows, home, "remove")[1] == "no timer installed\n"
    assert timer(windows, home)[0] == 0
    assert timer(windows, home, "status")[1] == "timer: installed\n"
    assert timer(windows, home, "remove")[1] == "timer removed\n"
    assert any("/Delete" in c for c in windows.calls)


# --- refusals, on both systems ---


@pytest.mark.parametrize("missing", ["sysbackup", "restic", "rclone"])
def test_a_command_not_on_path_is_refused(linux: Machine, home: Home, missing: str) -> None:
    del linux.tools[missing]
    code, _, err = timer(linux, home)
    assert code == 1
    assert f"`{missing}` is not on PATH" in err
    assert linux.verbs() == []


def test_rclone_isnt_needed_for_a_local_repository(linux: Machine, home: Home) -> None:
    del linux.tools["rclone"]
    assert timer(linux, home, repository="/backups/repo")[0] == 0
    assert 'Environment="PATH=/home/ex/.local/bin:/usr/local/bin:/usr/bin:/bin"' in service(linux)


@pytest.mark.parametrize("command", ["sysbackup", "restic", "rclone"])
def test_a_relative_path_hit_is_refused(linux: Machine, home: Home, command: str) -> None:
    linux.tools[command] = f"bin/{command}"
    code, _, err = timer(linux, home)
    assert code == 1
    assert "relative PATH entry" in err


@pytest.mark.parametrize("where", ["tool", "home", "rclone-config"])
def test_a_control_character_is_refused(
    linux: Machine, home: Home, tmp_path: Path, where: str
) -> None:
    bad = "x" + chr(10) + "y"
    if where == "tool":
        linux.tools["sysbackup"] = f"/home/ex/{bad}/sysbackup"
    elif where == "home":
        if sys.platform == "win32":
            pytest.skip("Windows can't make a folder with a newline in its name")
        odd = Home(tmp_path / bad)
        odd.root.mkdir()
        odd.config.write_text('repository = "r"\n', encoding="utf-8")
        linux.env["SYSBACKUP_HOME"] = str(odd.root)
        home = odd
    else:
        linux.env["RCLONE_CONFIG"] = f"/home/ex/{bad}.conf"
    code, _, err = timer(linux, home)
    assert code == 1
    assert "control character" in err


def test_an_encrypted_rclone_config_is_refused(linux: Machine, home: Home) -> None:
    """The daily run can't type rclone's config password, and storing it would be one more
    secret on disk."""
    linux.env["RCLONE_CONFIG_PASS"] = "x"
    code, _, err = timer(linux, home)
    assert code == 1
    assert "RCLONE_CONFIG_PASS" in err


@pytest.mark.parametrize("name", ["RCLONE_CONFIG", "RESTIC_CACHE_DIR"])
def test_a_relative_carried_setting_is_refused(linux: Machine, home: Home, name: str) -> None:
    linux.env[name] = "relative/place"
    code, _, err = timer(linux, home)
    assert code == 1
    assert name in err


def test_the_restic_cache_setting_is_carried(linux: Machine, home: Home) -> None:
    linux.env["RESTIC_CACHE_DIR"] = "/home/ex/.cache/restic-own"
    assert timer(linux, home)[0] == 0
    assert 'Environment="RESTIC_CACHE_DIR=/home/ex/.cache/restic-own"' in service(linux)


def test_sysbackup_must_be_set_up(linux: Machine, tmp_path: Path) -> None:
    bare = Home(tmp_path / "empty")
    code, _, err = timer(linux, bare)
    assert code == 1
    assert "sysbackup init" in err


def test_an_unsupported_system(home: Home) -> None:
    machine = Machine(UNIX_TOOLS, {}, "darwin")
    code, _, err = timer(machine, home)
    assert (code, "only Linux" in err) == (1, True)


# --- whose run it is (2026-12-16: a machine has one, whatever the folder) ---


@pytest.fixture(params=["linux", "windows"])
def machine(request: pytest.FixtureRequest) -> Machine:
    found: Machine = request.getfixturevalue(request.param)
    return found


def run_text(machine: Machine) -> object:
    if machine.platform == "win32":
        return None if any("/Delete" in c for c in machine.calls) else machine.xml
    return sorted((p.name, p.read_text(encoding="utf-8")) for p in units(machine).iterdir())


@pytest.mark.parametrize(
    ("installed_for", "other", "own"),
    [
        (None, "other", False),  # the real one, and a command for a throwaway folder
        ("other", None, False),
        ("other", "another", False),
        ("other", "oth", False),  # the start of the name isn't the name
        ("sm\u00f8r 'x' & %d", "sm\u00f8r 'x' & %d", True),
        (None, None, True),
    ],
)
def test_only_its_own_folder_changes_the_run(
    machine: Machine, tmp_path: Path, installed_for: str | None, other: str | None, own: bool
) -> None:
    usual = tmp_path / "usual"

    def folder(name: str | None) -> Home:
        machine.env.pop("SYSBACKUP_HOME", None)
        found = Home(tmp_path / (name or "usual"))
        if name:
            machine.env["SYSBACKUP_HOME"] = str(found.root)
        found.root.mkdir(exist_ok=True)
        found.config.write_text(f'repository = "{REMOTE}"\n', encoding="utf-8")
        return found

    assert timer(machine, folder(installed_for), usual=usual)[0] == 0
    before = run_text(machine)
    for action in ("install", "remove"):
        code, _, err = timer(machine, folder(other), action, at="05:05", usual=usual)
        assert (code, "another folder" in err) == (int(not own), not own), action
        assert (run_text(machine) == before) is not own, action


def test_the_usual_folder_by_name_is_the_usual_folder(machine: Machine, home: Home) -> None:
    for first, then in ((None, str(home.root)), (str(home.root), None)):
        for value, action in ((first, "install"), (then, "remove")):
            machine.env.pop("SYSBACKUP_HOME", None)
            if value:
                machine.env["SYSBACKUP_HOME"] = value
            assert timer(machine, home, action)[0] == 0


def test_a_task_that_cannot_be_read_stays(windows: Machine, home: Home) -> None:
    timer(windows, home)
    windows.outputs["/XML"] = b"<Task/>"
    windows.calls.clear()
    for action in ("install", "remove"):
        code, _, err = timer(windows, home, action)
        assert (code, "so it stays" in err) == (1, True)
    assert not any("/Delete" in c or "/Create" in c for c in windows.calls)


def test_the_command_knows_the_usual_folder(linux: Machine, home: Home, tmp_path: Path) -> None:
    """A throwaway folder through the whole command, beside the real run."""
    usual = Home(tmp_path / ".sysbackup")
    usual.root.mkdir()
    for each in (usual, home):
        each.config.write_text(
            f'repository = "{REMOTE}"\n[[set]]\nname = "a"\npath = "~/a"\n', encoding="utf-8"
        )

    def command(env: dict[str, str], *argv: str) -> int:
        out = io.StringIO()
        return main(
            ["timer", *argv],
            out=out,
            err=out,
            env=env,
            user_home=tmp_path,
            system=linux.system(),
            today=TODAY,
        )

    assert command({}, "install") == 0
    linux.env["SYSBACKUP_HOME"] = str(home.root)
    assert command({"SYSBACKUP_HOME": str(home.root)}, "remove") == 1
    assert command({"SYSBACKUP_HOME": str(home.root)}, "install") == 1
    del linux.env["SYSBACKUP_HOME"]
    assert command({}, "remove") == 0


@pytest.mark.parametrize("action", ["install", "remove"])
def test_a_service_that_cannot_be_read_stays(linux: Machine, home: Home, action: str) -> None:
    timer(linux, home)
    path = units(linux) / f"{NAME}.service"
    path.write_bytes(b"\xff\xfe")
    code, _, err = timer(linux, home, action)
    assert (code, "so it stays" in err, path.read_bytes()) == (1, True, b"\xff\xfe")
