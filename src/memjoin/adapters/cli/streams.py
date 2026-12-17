"""Leaving stdout safe at exit (wave 2, A2.11). Stdlib only: the display's fast path loads
this inside `run()`.

When Claude Code has closed the pipe, a hook's own write fails and is handled, but the
interpreter flushes `sys.stdout` once more at exit, fails again and exits 120. Python's
documented recipe: point the file descriptor at the null device, so that last flush can't
fail.
"""

import contextlib
import os
import sys
from typing import TextIO


def settle_stdout(stream: TextIO | None = None) -> None:
    """Flush `stream` (default `sys.stdout`); if that fails, send its descriptor to devnull.
    Never raises, also without a real descriptor (a captured stream)."""
    stream = sys.stdout if stream is None else stream
    try:
        stream.flush()
        return
    except Exception:
        pass
    with contextlib.suppress(Exception):
        target = stream.fileno()
        devnull = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull, target)
        finally:
            if devnull != target:
                os.close(devnull)
