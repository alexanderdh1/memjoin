"""`sysbackup timer install | status | remove`: `sysbackup run` once a day, at 04:30 by default
(after memjoin's 03:30 consolidation).

Through the system's own scheduler: a systemd user timer on Linux, a scheduled task on
Windows. Both catch up on a run missed while the machine was off or asleep, and the Windows
task waits for a network. Written fresh after memjoin's `adapters/cli/timer.py`; sysbackup
imports nothing from memjoin.

The task's PATH gets the folders where `sysbackup`, `restic` and (for an `rclone:`
repository) `rclone` were found at install; installing again is the remedy when one moves.
`SYSBACKUP_HOME`, `RCLONE_CONFIG` and `RESTIC_CACHE_DIR` are carried over when set. rclone
otherwise finds its config in its default place (`~/.config/rclone`, `%APPDATA%\\rclone`),
which both schedulers' environments have. An rclone config that needs `RCLONE_CONFIG_PASS` is
refused: the daily run can't type it. The Windows task runs while the user is logged on; the
Linux service waits for the network.

Windows status comes from exit codes only, because `schtasks` output is localised.

The machine has one daily run, whatever `SYSBACKUP_HOME` says, so `install` and `remove` first
read which folder it was installed for and leave another folder's run alone: the real backup
must not stop because of a test in a throwaway folder.
"""

import argparse
import contextlib
import html
import re
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import IO, Protocol
from xml.sax.saxutils import escape

from sysbackup.paths import Home

NAME = "sysbackup-run"
DEFAULT_AT = "04:30"
_AT = re.compile(r"([01][0-9]|2[0-3]):[0-5][0-9]", re.ASCII)
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_PS_QUOTES = re.compile("['" + "".join(map(chr, (0x2018, 0x2019, 0x201A, 0x201B))) + "]")
_FOREIGN = re.compile(r"(?:[^\x00-\x7f]|\?)+")
_TIMEOUT = 30
_TAIL = ("/usr/local/bin", "/usr/bin", "/bin")


class _Refused(Exception):
    pass


@dataclass(frozen=True)
class System:
    platform: str
    env: Mapping[str, str]
    find: Callable[[str], str | None]
    run: Callable[..., subprocess.CompletedProcess[bytes]]

    def code(self, *argv: str) -> int:
        """The command's exit code; -1 when it couldn't run or didn't finish."""
        return self.result(*argv)[0]

    def result(self, *argv: str) -> tuple[int, bytes]:
        try:
            done = self.run(list(argv), capture_output=True, timeout=_TIMEOUT)
        except OSError, subprocess.SubprocessError:
            return -1, b""
        return done.returncode, done.stdout


@dataclass(frozen=True)
class _Job:
    sysbackup: str
    folders: tuple[str, ...]  # for PATH, in order, each once
    env: tuple[tuple[str, str], ...]  # SYSBACKUP_HOME, RCLONE_CONFIG when set
    at: str
    home: Path  # the sysbackup folder, for a temporary file
    tomorrow: str  # the machine's local date, YYYY-MM-DD


@dataclass(frozen=True)
class _Owner:
    """The sysbackup folder that a command is for."""

    folder: str
    unnamed: bool  # this folder is the one a run uses when it names none

    def check(self, job: str, named: str) -> None:
        """Refuse when `job`, the installed run's text, is another folder's; `named` is how it
        would name this one."""
        if not (named in job if "SYSBACKUP_HOME=" in job else self.unnamed):
            raise _Refused(
                "this machine's daily run is for another folder, so it stays; to change it, "
                "first run `sysbackup timer remove` with SYSBACKUP_HOME set, or unset, as it was "
                "at that install"
            )


class _Scheduler(Protocol):
    def install(self, job: _Job, owner: _Owner) -> None: ...

    def installed(self) -> bool: ...

    def remove(self, owner: _Owner) -> bool: ...

    def note(self, at: str) -> str | None: ...


def at_time(text: str) -> str:
    """Argparse type for `--at`."""
    if _AT.fullmatch(text) is None:
        raise argparse.ArgumentTypeError("a local time like 04:30")
    return text


def run_timer(
    action: str,
    at: str,
    *,
    home: Home,
    usual: Path,
    repository: str,
    today: date,
    system: System,
    out: IO[str],
    err: IO[str],
) -> int:
    """Run one action; every refusal is one line on stderr with exit 1. `today` is the
    machine's own local date: the schedulers read times in the OS's local time. `usual` is the
    folder that a run without `SYSBACKUP_HOME` uses."""
    owner = _Owner(str(home.root.resolve()), home.root.resolve() == usual.resolve())
    try:
        scheduler = _scheduler(system)
        if action == "install":
            tomorrow = (today + timedelta(days=1)).isoformat()
            _install(scheduler, owner, at, home, repository, tomorrow, system, out)
        elif action == "status":
            out.write(_status(scheduler, repository, system))
        else:
            out.write("timer removed\n" if scheduler.remove(owner) else "no timer installed\n")
    except _Refused as exc:
        err.write(f"timer: {exc}\n")
        return 1
    return 0


def _scheduler(system: System) -> _Scheduler:
    if system.platform == "win32":
        return _Windows(system)
    if system.platform.startswith("linux"):
        return _Systemd(system)
    raise _Refused("only Linux with systemd and Windows are supported")


def _commands(repository: str) -> tuple[str, ...]:
    """The programs the daily run needs; `repository` "" (no readable config) leaves out rclone."""
    rclone = ("rclone",) if repository.startswith("rclone:") else ()
    return ("sysbackup", "restic", *rclone)


def _absolute(path: str) -> bool:
    return PurePosixPath(path).is_absolute() or PureWindowsPath(path).is_absolute()


def _install(
    scheduler: _Scheduler,
    owner: _Owner,
    at: str,
    home: Home,
    repository: str,
    tomorrow: str,
    system: System,
    out: IO[str],
) -> None:
    if not home.config.is_file():
        raise _Refused(f"sysbackup is not set up at {home.root}; run `sysbackup init`")
    found = []
    for command in _commands(repository):
        path = system.find(command)
        if path is None:
            raise _Refused(f"`{command}` is not on PATH")
        if not _absolute(path):
            raise _Refused(f"`{command}` was found through a relative PATH entry")
        found.append(path)
    env = system.env
    if env.get("RCLONE_CONFIG_PASS"):
        raise _Refused(
            "rclone's config is encrypted (RCLONE_CONFIG_PASS), which the daily run can't "
            "unlock; use an unencrypted rclone.conf in your own user folder"
        )
    carried = []
    if env.get("SYSBACKUP_HOME"):  # the folder this command resolved, never the raw setting
        carried.append(("SYSBACKUP_HOME", owner.folder))
    for name in ("RCLONE_CONFIG", "RESTIC_CACHE_DIR"):
        value = env.get(name)
        if value:
            if not _absolute(value):
                raise _Refused(f"{name} must be an absolute path for the daily run")
            carried.append((name, value))
    for value in (*found, *(v for _, v in carried)):
        if _CONTROL.search(value):
            raise _Refused("a path holds a control character")
    flavour = PureWindowsPath if system.platform == "win32" else PurePosixPath
    folders = tuple(dict.fromkeys(str(flavour(p).parent) for p in found))
    scheduler.install(_Job(found[0], folders, tuple(carried), at, home.root, tomorrow), owner)
    out.write(
        f"timer installed: sysbackup run daily at {at}, and after a missed run; "
        "sysbackup status shows the last backups.\n"
    )
    note = scheduler.note(at)
    if note is not None:
        out.write(f"note: {note}\n")


def _status(scheduler: _Scheduler, repository: str, system: System) -> str:
    if not scheduler.installed():
        return "timer: not installed\n"
    gone = [command for command in _commands(repository) if system.find(command) is None]
    if gone:
        return (
            f"timer: installed · not on PATH: {', '.join(gone)}; fix that and run "
            "sysbackup timer install\n"
        )
    return "timer: installed\n"


# --- Linux ---


class _Systemd:
    def __init__(self, system: System) -> None:
        self._system = system
        config = system.env.get("XDG_CONFIG_HOME")
        base = Path(config) if config else Path.home() / ".config"
        folder = base / "systemd" / "user"
        self._service = folder / f"{NAME}.service"
        self._timer = folder / f"{NAME}.timer"

    def _ctl(self, *args: str) -> int:
        return self._system.code("systemctl", "--user", *args)

    def install(self, job: _Job, owner: _Owner) -> None:
        if self._system.find("systemctl") is None:
            raise _Refused("needs systemd (`systemctl` is not on PATH)")
        self._check(owner)
        try:
            self._service.parent.mkdir(parents=True, exist_ok=True)
            self._service.write_text(_service_text(job), encoding="utf-8", newline="\n")
            self._timer.write_text(_timer_text(job.at), encoding="utf-8", newline="\n")
        except OSError:
            with contextlib.suppress(OSError):
                self._unlink()
            raise _Refused(f"could not write the unit files in {self._service.parent}") from None
        for args in (("daemon-reload",), ("enable", "--now", f"{NAME}.timer")):
            if self._ctl(*args) != 0:
                self._unlink()
                self._ctl("daemon-reload")
                raise _Refused(f"`systemctl --user {args[0]}` failed; the timer is not installed")

    def installed(self) -> bool:
        return self._ctl("is-enabled", f"{NAME}.timer") == 0

    def _check(self, owner: _Owner) -> None:
        try:
            job = self._service.read_text(encoding="utf-8")
        except FileNotFoundError, NotADirectoryError:  # POSIX: a file where a folder should be
            return  # none, or half an install, which runs nothing for anyone
        except OSError, UnicodeDecodeError:
            raise _Refused(
                f"can't read {self._service}, so it stays; delete it by hand if it is yours"
            ) from None
        owner.check(job, f'"SYSBACKUP_HOME={_unit_value(owner.folder)}"')

    def remove(self, owner: _Owner) -> bool:
        if not (self._service.exists() or self._timer.exists()):
            return False
        self._check(owner)
        self._ctl("disable", "--now", f"{NAME}.timer")
        self._unlink()
        self._ctl("daemon-reload")
        return True

    def note(self, at: str) -> str | None:
        user = self._system.env.get("USER") or self._system.env.get("LOGNAME")
        if user is None or self._system.find("loginctl") is None:
            return None
        _, output = self._system.result("loginctl", "show-user", user, "-p", "Linger")
        if b"Linger=no" not in output:
            return None
        return (
            "linger is off, so the timer runs only while you are logged in, and a missed run "
            f"happens at your next login. To run it logged out: sudo loginctl enable-linger {user}"
        )

    def _unlink(self) -> None:
        self._service.unlink(missing_ok=True)
        self._timer.unlink(missing_ok=True)


def _unit_value(text: str) -> str:
    """Inside a double-quoted systemd value; `%` is a unit specifier even there."""
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%")


def _service_text(job: _Job) -> str:
    search = ":".join(_unique([*job.folders, *_TAIL]))
    lines = [
        "[Unit]",
        "Description=sysbackup: back up the data folders",
        "Wants=network-online.target",  # a catch-up right after wake waits for the network
        "After=network-online.target",
        "",
        "[Service]",
        "Type=oneshot",
        f'Environment="PATH={_unit_value(search)}"',
    ]
    lines += [f'Environment="{name}={_unit_value(value)}"' for name, value in job.env]
    program = _unit_value(job.sysbackup).replace("$", "$$")  # ExecStart expands `$`
    lines.append(f'ExecStart="{program}" run')
    return "\n".join(lines) + "\n"


def _timer_text(at: str) -> str:
    return (
        "[Unit]\n"
        "Description=sysbackup: back up the data folders daily\n"
        "\n"
        "[Timer]\n"
        f"OnCalendar=*-*-* {at}:00\n"
        "Persistent=true\n"
        "\n"
        "[Install]\n"
        "WantedBy=timers.target\n"
    )


def _unique(values: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(values))


# --- Windows ---


class _Windows:
    def __init__(self, system: System) -> None:
        self._system = system

    def install(self, job: _Job, owner: _Owner) -> None:
        if self._system.find("schtasks") is None:
            raise _Refused("`schtasks` is not on PATH")
        env = self._system.env
        name = env.get("USERNAME")
        if not name:
            raise _Refused("can't tell the user name (USERNAME is empty)")
        domain = env.get("USERDOMAIN")
        user = f"{domain}\\{name}" if domain else name
        values = (job.sysbackup, *job.folders, *(v for _, v in job.env))
        if any('"' in value for value in values):
            raise _Refused('a path holds a double quote (")')
        if self.installed():
            self._check(owner)
        path = job.home / f"{NAME}.xml"
        try:
            path.write_bytes(_task_xml(job, user).encode("utf-16"))
            code = self._system.code("schtasks", "/Create", "/TN", NAME, "/XML", str(path), "/F")
        except OSError:
            raise _Refused(f"could not write a temporary file in {job.home}") from None
        finally:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
        if code == -1:
            raise _Refused("schtasks could not run; the timer is not installed")
        if code != 0:
            raise _Refused(f"schtasks refused the task (exit {code}); the timer is not installed")

    def installed(self) -> bool:
        return self._system.code("schtasks", "/Query", "/TN", NAME) == 0

    def _check(self, owner: _Owner) -> None:
        code, output = self._system.result("schtasks", "/Query", "/TN", NAME, "/XML")
        job = _plain(html.unescape(output.decode("utf-8", "replace")))
        if code != 0 or "' RUN;" not in job:
            raise _Refused(
                f"can't read which folder the task {NAME} is for, so it stays; delete it by hand "
                "in Task Scheduler if it is yours"
            )
        owner.check(job, _plain(f"$env:SYSBACKUP_HOME='{_ps(owner.folder)}'"))

    def remove(self, owner: _Owner) -> bool:
        if not self.installed():
            return False
        self._check(owner)
        if self._system.code("schtasks", "/Delete", "/TN", NAME, "/F") != 0:
            raise _Refused("schtasks could not delete the task")
        return True

    def note(self, at: str) -> str | None:
        return (
            f"the first run is tomorrow at {at}; it runs while you are logged on, and a run "
            "missed while the machine slept or you were logged off happens at the next chance"
        )


def _plain(text: str) -> str:
    """For comparing: `schtasks` writes in the console's code page, so other letters than ASCII
    count as one unknown sign, and Windows' paths ignore case. Two folders that differ only in
    such letters look the same here."""
    return _FOREIGN.sub("?", text).upper()


def _ps(text: str) -> str:
    """Inside a PowerShell single-quoted string only single quotes are special, and it counts
    the typographic ones as such; `$` and backticks are literal."""
    return _PS_QUOTES.sub(lambda m: m[0] * 2, text)


def _task_arguments(job: _Job) -> str:
    steps = [f"$env:PATH='{_ps(';'.join(job.folders))};'+$env:PATH"]
    steps += [f"$env:{name}='{_ps(value)}'" for name, value in job.env]
    steps.append(f"& '{_ps(job.sysbackup)}' run")
    steps.append("exit $LASTEXITCODE")  # the task's last result is sysbackup's own code
    command = "; ".join(steps)
    return f'-NoProfile -NonInteractive -WindowStyle Hidden -Command "{command}"'


def _task_xml(job: _Job, user: str) -> str:
    """Starts tomorrow: `StartWhenAvailable` would treat an earlier time today as missed and run
    at once. A boundary with no zone is local time. Twelve hours leaves room for a first upload
    over a slow line."""
    return f"""<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Description>sysbackup: back up the data folders daily</Description>
  </RegistrationInfo>
  <Triggers>
    <CalendarTrigger>
      <StartBoundary>{job.tomorrow}T{job.at}:00</StartBoundary>
      <Enabled>true</Enabled>
      <ScheduleByDay>
        <DaysInterval>1</DaysInterval>
      </ScheduleByDay>
    </CalendarTrigger>
  </Triggers>
  <Principals>
    <Principal id="Author">
      <UserId>{escape(user)}</UserId>
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>LeastPrivilege</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <StartWhenAvailable>true</StartWhenAvailable>
    <RunOnlyIfNetworkAvailable>true</RunOnlyIfNetworkAvailable>
    <ExecutionTimeLimit>PT12H</ExecutionTimeLimit>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>powershell.exe</Command>
      <Arguments>{escape(_task_arguments(job))}</Arguments>
    </Exec>
  </Actions>
</Task>
"""
