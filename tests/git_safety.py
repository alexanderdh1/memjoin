"""A test's git touches only repositories under the temp folder (2026-12-17, twice).

A git hook runs the checks with `GIT_DIR` and `GIT_WORK_TREE` set, and the tests' `git init`,
`git config`, `git tag` and `git checkout` then changed the real repository. So:
- `contain_git` drops git's repository variables and sets `GIT_CEILING_DIRECTORIES` to the
  temp folder, so git never looks upward out of it for a repository;
- `temp_only` refuses a folder outside the temp folder, in every test helper that runs git.
"""

import tempfile
from collections.abc import MutableMapping
from pathlib import Path

TEMP = Path(tempfile.gettempdir()).resolve()
GIT_REPO_VARIABLES = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_NAMESPACE",
    "GIT_PREFIX",
)


class NotInTemp(RuntimeError):
    """A test was about to run git outside the temp folder."""


def contain_git(env: MutableMapping[str, str]) -> None:
    """Drop what points git at a repository, and stop its search at the temp folder."""
    for name in GIT_REPO_VARIABLES:
        env.pop(name, None)
    env["GIT_CEILING_DIRECTORIES"] = str(TEMP)


def temp_only(folder: Path | str) -> Path:
    """`folder`, resolved, if it lies under the temp folder; else `NotInTemp`."""
    resolved = Path(folder).resolve()
    if not resolved.is_relative_to(TEMP) or resolved == TEMP:
        raise NotInTemp(f"a test runs git only under {TEMP}, not in {resolved}")
    return resolved
