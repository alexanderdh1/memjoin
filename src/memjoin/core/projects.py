"""A project's folders (D-047's shared repo, owner 2026-12-10; plan 0015, slice 6).

A project is found by its episode's `path` (`render.project_here`), so a project whose repo
moves needs its path changed. That is a correction, not an end and a new episode: the project
is the same one, and its facts, sub-episodes and tasks follow `corrected_by` to the new row.

On another PC it has another folder. A git repo is recognised there (`core.folders`); for
anything else the user adds the folder (`add_folder`).
"""

from __future__ import annotations

from memjoin.core.errors import InvalidOperation, RecordNotFound, StorageError
from memjoin.core.folders import placeable, same_folder
from memjoin.core.memory import (
    LIVE,
    Episode,
    EpisodeKind,
    Memory,
    Provenance,
    RecordStatus,
    Source,
)
from memjoin.core.paths import parse_path

MOVE_REASON = "the project's folder moved (memjoin move-project)"


def move_project(
    memory: Memory, episode_id: int, folder: str, *, keep_old: bool = False
) -> tuple[Episode, Episode]:
    """Correct project `episode_id` to `folder` (absolute, as the adapter resolved it); the old
    and the new episode. The user's own command, so `stated`, with no session. `keep_old`: the
    old folder stays one of the project's, since it may be another PC's.

    Refused, with a line for the user (`InvalidOperation`), and nothing written: an empty
    folder; an unknown, retracted or non-project episode; a corrected one (the line names its
    current successor); the folder it has already; a folder a live project (current or due
    for a check) has exactly. Nesting is fine either way: the deepest project wins."""
    text, old = _free_folder(memory, episode_id, folder, "give the project's new folder")
    stated = Provenance(Source.STATED)
    if keep_old and old.path is not None:
        memory.add_folder(episode_id, old.path, provenance=stated)
    new = memory.correct_episode(episode_id, provenance=stated, reason=MOVE_REASON, path=text)
    return old, new


def add_folder(memory: Memory, episode_id: int, folder: str) -> Episode:
    """A further folder of the project, as on another PC. Refused as `move_project` refuses;
    a folder that only a git repo ties to some project may be given to another."""
    text, project = _free_folder(memory, episode_id, folder, "give the folder to add")
    if not placeable(parse_path(text)):
        raise InvalidOperation("a whole drive can't be a project's folder")
    memory.add_folder(project.id, text, provenance=Provenance(Source.STATED))
    return memory.episode(project.id)


def remove_folder(memory: Memory, episode_id: int, folder: str) -> Episode:
    """Take a folder away that `add_folder` gave."""
    text, project = folder.strip(), _movable(memory, episode_id)
    if not text:
        raise InvalidOperation("give the folder to remove")
    if project.path is not None and same_folder(project.path, text):
        raise InvalidOperation(
            f"that is e{episode_id}'s main folder; `memjoin move-project` changes it"
        )
    if not memory.end_folder(project.id, text):
        raise InvalidOperation(f"that folder was not added to e{episode_id}")
    return memory.episode(project.id)


def _free_folder(memory: Memory, episode_id: int, folder: str, missing: str) -> tuple[str, Episode]:
    """The folder, if no live project has it, and the project."""
    text = folder.strip()
    if not text:
        raise InvalidOperation(missing)
    project = _movable(memory, episode_id)
    others = [e for e, _ in memory.episodes(states=LIVE) if e.id != episode_id]
    for e in (project, *others):
        if any(same_folder(known, text) for known in e.folders):
            raise InvalidOperation(f"e{e.id} is in that folder already")
    return text, project


def _movable(memory: Memory, episode_id: int) -> Episode:
    try:
        episode = memory.episode(episode_id)
    except RecordNotFound as exc:
        raise InvalidOperation(f"e{episode_id} not found") from exc
    if episode.record_status is RecordStatus.RETRACTED:
        raise InvalidOperation(f"e{episode_id} is retracted")
    if episode.record_status is RecordStatus.CORRECTED:
        head, seen = episode, set()
        while head.corrected_by is not None and head.record_status is RecordStatus.CORRECTED:
            if head.id in seen:  # as `Memory._episode_states` fails on a broken chain
                raise StorageError(f"broken correction chain at e{head.id}")
            seen.add(head.id)
            head = memory.episode(head.corrected_by)
        raise InvalidOperation(f"e{episode_id} is corrected by e{head.id}; use that id")
    if episode.kind is not EpisodeKind.PROJECT:
        raise InvalidOperation(f"e{episode_id} is not a project ({episode.kind})")
    return episode
