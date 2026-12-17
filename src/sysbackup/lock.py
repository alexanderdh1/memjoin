"""One sysbackup run at a time: the daily task and a hand run would share `staging/`.

The lock is the operating system's (`flock` on POSIX, `msvcrt.locking` on Windows), held on
`run.lock` for the whole run, so it goes with the process: a crashed run never blocks the next
one, and a long first upload is never taken over.
"""

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


class Busy(Exception):
    pass


@contextmanager
def run_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as file:
        file.seek(0)
        try:
            _lock(file.fileno())
        except OSError:
            raise Busy("another sysbackup run is going") from None
        try:
            yield
        finally:
            file.seek(0)
            _unlock(file.fileno())


if sys.platform == "win32":
    import msvcrt

    def _lock(fd: int) -> None:
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

    def _unlock(fd: int) -> None:
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _lock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)
