#!/usr/bin/env bash
# Clean Linux install of the committed tree (HEAD), in a throwaway container. Needs Docker.
# Run by hand, not in CI: bash scripts/linux_check/run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
git archive HEAD | docker run --rm -i ghcr.io/astral-sh/uv:0.11.8-trixie-slim sh -c \
  'mkdir /src && tar -x -C /src && sh /src/scripts/linux_check/entry.sh'
