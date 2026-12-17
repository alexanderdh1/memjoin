#!/bin/sh
# The install step a new machine runs, then the driver, from the installed tool's Python.
set -eu
export PATH="$HOME/.local/bin:$PATH"
unset UV_TOOL_BIN_DIR # the uv image points it at /usr/local/bin; a new machine doesn't
uname -sm
uv tool install /src
"$HOME/.local/share/uv/tools/memjoin/bin/python" /src/scripts/linux_check/driver.py /src
