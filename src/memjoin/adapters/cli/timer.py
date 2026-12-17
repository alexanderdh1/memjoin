"""`memjoin timer install | status | remove`: `memjoin consolidate --auto` once a day.

Opt-in, through the system's own scheduler: a systemd user timer on Linux, a scheduled task on
Windows (research: `docs/research/timer.md`). Both catch up on a run missed while the machine
was off or asleep. A run with an empty queue never calls Claude.

The report holds record text, so neither system keeps the run's output. A failure shows on the
card and in `memjoin doctor` instead. Paths are the ones found at install; `timer status` says
when a command has gone, and installing again is the remedy.

Windows status comes from exit codes only, because `schtasks` output is localised.

The machine has one daily run, whatever the data folder, so `install` and `remove` first read
which folder it was installed for and leave another folder's run alone.
"""

import argparse
import contextlib
import html
import re
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta, tzinfo
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import IO, Protocol
from xml.sax.saxutils import escape

from memjoin.core.auto import stopped_since
from memjoin.core.clock import Clock, local_date
from memjoin.core.paths import DB_NAME, default_home

NAME = "memjoin-consolidate"
DEFAULT_AT = "03:30"
_AT = re.compile(r"([01][0-9]|2[0-3]):[0-5][0-9]", re.ASCII)
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_PS_QUOTES = re.compile("['" + "".join(map(chr, (0x2018, 0x2019, 0x201A, 0x201B))) + "]")
_FOREIGN = re.compile(r"(?:[^\x00-\x7f]|\?)+")
_TIMEOUT = 30
_TAIL = ("/usr/local/bin", "/usr/bin", "/bin")
_COMMANDS = ("memjoin", "claude")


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
    memjoin: str
    claude: str
    data_home: str | None
    at: str
    home: Path  # the data dir, for a temporary file
    tomorrow: str  # local date, YYYY-MM-DD


@dataclass(frozen=True)
class _Owner:
    """The data folder that a command is for."""

    folder: str
    unnamed: bool  # this folder is the one a run uses when it names none

    def check(self, job: str, named: str) -> None:
        """Refuse when `job`, the installed run's text, is another folder's; `named` is how it
        would name this one."""
        if not (named in job if "MEMORY_HOME=" in job else self.unnamed):
            raise _Refused(
                "this machine's daily run is for another data folder, so it stays; to change it, "
                "first run `memjoin timer remove` with MEMORY_HOME set, or unset, as it was "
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
        raise argparse.ArgumentTypeError("a local time like 03:30")
    return text


def run_timer(
    action: str,
    at: str,
    *,
    home: Path,
    clock: Clock,
    system: System,
    out: IO[str],
    err: IO[str],
    os_zone: tzinfo | None = None,
) -> int:
    """Run one action; every refusal is one line on stderr with exit 1. The first day is the
    machine's tomorrow (`os_zone`; None, the OS's own zone, outside tests): the schedulers
    read the time in the OS's local time, never config.toml's zone (wave 2, A6.12)."""
    try:
        scheduler = _scheduler(system)
        if action == "install":
            tomorrow = local_date(clock.now(), os_zone) + timedelta(days=1)
            _install(scheduler, at, home, tomorrow.isoformat(), system, out)
        elif action == "status":
            out.write(_status(scheduler, home, system))
        else:
            removed = scheduler.remove(_owner(home))
            out.write("timer removed\n" if removed else "no timer installed\n")
    except _Refused as exc:
        err.write(f"timer: {exc}\n")
        return 1
    return 0


def _scheduler(system: System) -> _Scheduler:
    if system.platform == "win32":
        return _Windows(system, NAME)
    if system.platform.startswith("linux"):
        return _Systemd(system, NAME)
    raise _Refused("only Linux with systemd and Windows are supported")


def _owner(home: Path) -> _Owner:
    """Not by `MEMORY_HOME` being unset: in a linked worktree that gives a throwaway folder."""
    return _Owner(str(home.resolve()), home.resolve() == default_home().resolve())


def _install(
    scheduler: _Scheduler, at: str, home: Path, tomorrow: str, system: System, out: IO[str]
) -> None:
    if not (home / DB_NAME).is_file():
        raise _Refused(f"memjoin is not set up at {home}; run `memjoin init`")
    found = []
    for command in _COMMANDS:
        path = system.find(command)
        if path is None:
            raise _Refused(f"`{command}` is not on PATH")
        found.append(path)
    for command, path in zip(_COMMANDS, found, strict=True):
        if not (PurePosixPath(path).is_absolute() or PureWindowsPath(path).is_absolute()):
            raise _Refused(f"`{command}` was found through a relative PATH entry")
    # The folder this command resolved, never the raw setting: the run has another working folder.
    owner = _owner(home)
    data_home = None if owner.unnamed else owner.folder
    for value in (*found, data_home or ""):
        if _CONTROL.search(value):
            raise _Refused("a path holds a control character")
    scheduler.install(_Job(found[0], found[1], data_home, at, home, tomorrow), owner)
    out.write(
        f"timer installed: daily at {at}, and after a missed run. It calls Claude only when "
        "sessions are waiting; memjoin doctor shows the last run.\n"
    )
    note = scheduler.note(at)
    if note is not None:
        out.write(f"note: {note}\n")
    if stopped_since(home) is not None:
        out.write(
            "note: unattended runs are stopped; after fixing the claude flags, run "
            "`memjoin consolidate --auto --resume`\n"
        )


def _status(scheduler: _Scheduler, home: Path, system: System) -> str:
    if not scheduler.installed():
        return "timer: not installed\n"
    line = "timer: installed"
    since = stopped_since(home)
    if since is not None:
        line += f" · runs stopped since {since} (memjoin doctor)"
    gone = [command for command in _COMMANDS if system.find(command) is None]
    if gone:
        line += f" · not on PATH: {', '.join(gone)}; fix that and run memjoin timer install"
    return line + "\n"


def _unique(values: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(values))


# --- Linux ---


class _Systemd:
    def __init__(self, system: System, name: str) -> None:
        self._system = system
        self._name = name
        config = system.env.get("XDG_CONFIG_HOME")
        base = Path(config) if config else Path.home() / ".config"
        folder = base / "systemd" / "user"
        self._service = folder / f"{name}.service"
        self._timer = folder / f"{name}.timer"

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
        for args in (("daemon-reload",), ("enable", "--now", f"{self._name}.timer")):
            if self._ctl(*args) != 0:
                self._unlink()
                self._ctl("daemon-reload")
                raise _Refused(f"`systemctl --user {args[0]}` failed; the timer is not installed")

    def installed(self) -> bool:
        return self._ctl("is-enabled", f"{self._name}.timer") == 0

    def _check(self, owner: _Owner) -> None:
        try:
            job = self._service.read_text(encoding="utf-8")
        except FileNotFoundError, NotADirectoryError:  # POSIX: a file where a folder should be
            return  # none, or half an install, which runs nothing for anyone
        except OSError, UnicodeDecodeError:
            raise _Refused(
                f"can't read {self._service}, so it stays; delete it by hand if it is yours"
            ) from None
        owner.check(job, f'"MEMORY_HOME={_unit_value(owner.folder)}"')

    def remove(self, owner: _Owner) -> bool:
        if not (self._service.exists() or self._timer.exists()):
            return False
        self._check(owner)
        self._ctl("disable", "--now", f"{self._name}.timer")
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
    folders = _unique([str(PurePosixPath(p).parent) for p in (job.memjoin, job.claude)])
    search = ":".join((*folders, *_TAIL))
    lines = [
        "[Unit]",
        "Description=memjoin: consolidate finished sessions",
        "",
        "[Service]",
        "Type=oneshot",
        f'Environment="PATH={_unit_value(search)}"',
    ]
    if job.data_home:
        lines.append(f'Environment="MEMORY_HOME={_unit_value(job.data_home)}"')
    program = _unit_value(job.memjoin).replace("$", "$$")  # ExecStart expands `$`
    lines += [
        f'ExecStart="{program}" consolidate --auto',
        "StandardOutput=null",
        "StandardError=null",
    ]
    return "\n".join(lines) + "\n"


def _timer_text(at: str) -> str:
    return (
        "[Unit]\n"
        "Description=memjoin: consolidate finished sessions daily\n"
        "\n"
        "[Timer]\n"
        f"OnCalendar=*-*-* {at}:00\n"
        "Persistent=true\n"
        "\n"
        "[Install]\n"
        "WantedBy=timers.target\n"
    )


# --- Windows ---


class _Windows:
    def __init__(self, system: System, name: str) -> None:
        self._system = system
        self._name = name

    def install(self, job: _Job, owner: _Owner) -> None:
        if self._system.find("schtasks") is None:
            raise _Refused("`schtasks` is not on PATH")
        env = self._system.env
        name = env.get("USERNAME")
        if not name:
            raise _Refused("can't tell the user name (USERNAME is empty)")
        domain = env.get("USERDOMAIN")
        user = f"{domain}\\{name}" if domain else name
        if any('"' in value for value in (job.memjoin, job.claude, job.data_home or "")):
            raise _Refused('a path holds a double quote (")')
        if self.installed():
            self._check(owner)
        path = job.home / f"{self._name}.xml"
        try:
            path.write_bytes(_task_xml(job, user).encode("utf-16"))
            code = self._system.code(
                "schtasks", "/Create", "/TN", self._name, "/XML", str(path), "/F"
            )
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
        return self._system.code("schtasks", "/Query", "/TN", self._name) == 0

    def _check(self, owner: _Owner) -> None:
        code, output = self._system.result("schtasks", "/Query", "/TN", self._name, "/XML")
        job = _plain(html.unescape(output.decode("utf-8", "replace")))
        if code != 0 or "CONSOLIDATE --AUTO" not in job:
            raise _Refused(
                f"can't read which data folder the task {self._name} is for, so it stays; delete "
                "it by hand in Task Scheduler if it is yours"
            )
        owner.check(job, _plain(f"$env:MEMORY_HOME='{_ps(owner.folder)}'"))

    def remove(self, owner: _Owner) -> bool:
        if not self.installed():
            return False
        self._check(owner)
        if self._system.code("schtasks", "/Delete", "/TN", self._name, "/F") != 0:
            raise _Refused("schtasks could not delete the task")
        return True

    def note(self, at: str) -> str | None:
        return f"the first run is tomorrow at {at}"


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
    folders = _unique([str(PureWindowsPath(p).parent) for p in (job.memjoin, job.claude)])
    steps = [f"$env:PATH='{_ps(';'.join(folders))};'+$env:PATH"]
    if job.data_home:
        steps.append(f"$env:MEMORY_HOME='{_ps(job.data_home)}'")
    steps.append(f"& '{_ps(job.memjoin)}' consolidate --auto")
    command = "; ".join(steps)
    return f'-NoProfile -NonInteractive -WindowStyle Hidden -Command "{command}"'


def _task_xml(job: _Job, user: str) -> str:
    """Starts tomorrow: `StartWhenAvailable` would treat an earlier time today as missed and run
    at once. A boundary with no zone is local time. Two hours covers 5 rounds of 20 minutes."""
    return f"""<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Description>memjoin: consolidate finished sessions daily</Description>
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
    <ExecutionTimeLimit>PT2H</ExecutionTimeLimit>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>powershell.exe</Command>
      <Arguments>{escape(_task_arguments(job))}</Arguments>
    </Exec>
  </Actions>
</Task>
"""
