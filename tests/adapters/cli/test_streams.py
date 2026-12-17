"""A hook whose stdout pipe is closed still exits 0 (wave 2, A2.11)."""

import io
import os
import subprocess
import sys

import pytest

from memjoin.adapters.cli.streams import settle_stdout


class Broken(io.StringIO):
    def __init__(self, error: BaseException, fileno: int | None = None) -> None:
        super().__init__()
        self.error, self._fileno = error, fileno

    def flush(self) -> None:
        raise self.error

    def fileno(self) -> int:
        if self._fileno is None:
            raise io.UnsupportedOperation("no fileno")
        return self._fileno


@pytest.mark.parametrize("error", [BrokenPipeError(), OSError(5, "io"), ValueError("closed")])
def test_a_failing_flush_never_raises(error: BaseException) -> None:
    settle_stdout(Broken(error))  # no fileno here, as under pytest's capture


def test_a_healthy_stream_is_just_flushed() -> None:
    stream = io.StringIO()
    stream.write("x")
    settle_stdout(stream)
    assert stream.getvalue() == "x"


@pytest.mark.skipif(os.name != "posix", reason="a closed pipe's EPIPE is POSIX")
@pytest.mark.parametrize("module", ["memjoin.adapters.cli.hook", "memjoin.adapters.cli.display"])
def test_a_closed_pipe_exits_0(tmp_path: object, module: str) -> None:
    """The interpreter's final flush hit the closed pipe again: exit 120."""
    read, write = os.pipe()
    os.close(read)  # closed before the process writes anything
    code = (
        "import sys, json;"
        f"from {module} import run;"
        "sys.argv = ['x', 'UserPromptSubmit'];"
        "sys.stdout.write('x' * 100000);"
        "run()"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        stdin=subprocess.DEVNULL,
        stdout=write,
        stderr=subprocess.PIPE,
        env={**os.environ, "MEMORY_HOME": str(tmp_path)},
        timeout=60,
        check=False,
    )
    os.close(write)
    assert done.returncode == 0
    assert b"Exception ignored" not in done.stderr
