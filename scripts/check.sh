#!/usr/bin/env bash
# Every check, in CI order (.github/workflows/ci.yml runs this script too).
#
# Locally the output is one line per check; on failure it shows the tail of that
# check's output and stops. In CI (CI=true) output is shown in full.
set -euo pipefail
cd "$(dirname "$0")/.."

# The tests hold many databases open at once, and many Linux shells allow 1,024 open files.
limit=$(ulimit -Sn)
if [ "$limit" != unlimited ] && [ "$limit" -lt 16384 ]; then
  ulimit -Sn 16384 2>/dev/null || true # not allowed here (Git Bash): it stays as it is
fi

checks=(
  "lock|uv lock --check"
  "format|uv run --locked ruff format --check ."
  "lint|uv run --locked ruff check ."
  "types|uv run --locked mypy"
  "tests|uv run --locked pytest -n auto"
)

summary=()
for entry in "${checks[@]}"; do
  name=${entry%%|*}
  cmd=${entry#*|}
  if [ -n "${CI:-}" ]; then
    echo "::group::$name: $cmd"
    $cmd
    echo "::endgroup::"
    summary+=("$name ✔")
  elif out=$($cmd 2>&1); then
    summary+=("$name ✔")
  else
    echo "${summary[*]} $name ✘"
    echo "--- $cmd"
    echo "$out" | tail -n 40
    exit 1
  fi
done
echo "${summary[*]}"
