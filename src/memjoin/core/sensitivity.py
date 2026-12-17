"""Which records and folders are sensitive, version history included (moved from `export`,
wave 2 A5.4, so `recall` hides sessions by the same folder rule that `export` uses)."""

from collections.abc import Callable

from memjoin.core.folders import Places
from memjoin.core.memory import Episode, EpisodeKind, Fact, Memory, Person
from memjoin.core.paths import path_within


class Sensitivity:
    """Which records and folders belong in `sensitive.md`, and which sessions `recall` lists
    by id only.

    Chain rule (conservative): once any version of a fact or episode was flagged, every older
    version of it goes to `sensitive.md`; the live version stays public only while it is
    unflagged itself and outside a sensitive episode. People have no flag: only their episode
    counts. Every episode's context is read from its live version and cached."""

    def __init__(self, memory: Memory) -> None:
        self._memory = memory
        self._context: dict[int, list[Episode]] = {}
        self.facts = memory.fact_versions()
        self.episodes = memory.episode_versions()
        self.fact_head = heads(self.facts)
        self.episode_head = heads(self.episodes)
        self._fact_chain = _flagged_chains(self.facts, self.fact_head)
        self._episode_chain = _flagged_chains(self.episodes, self.episode_head)
        self._roots: list[str] | None = None
        self._folders: dict[str, bool] = {}
        self._places = Places(())

    def _chain(self, episode_id: int) -> list[Episode]:
        if episode_id not in self._context:
            self._context[episode_id] = self._memory.episode_context(episode_id)
        return self._context[episode_id]

    def live_id(self, episode_id: int) -> int:
        return self._chain(episode_id)[0].id

    def in_sensitive_episode(self, episode_id: int | None) -> bool:
        return episode_id is not None and any(e.sensitive for e in self._chain(episode_id))

    def fact(self, fact: Fact) -> bool:
        head = self.fact_head(fact)
        if self.in_sensitive_episode(fact.episode_id) or self.in_sensitive_episode(head.episode_id):
            return True
        return fact.sensitive if fact.id == head.id else self._fact_chain[head.id]

    def episode(self, episode: Episode) -> bool:
        head = self.episode_head(episode)
        if self.in_sensitive_episode(head.id) or self.in_sensitive_episode(episode.parent_id):
            return True
        return episode.sensitive if episode.id == head.id else self._episode_chain[head.id]

    def person(self, person: Person) -> bool:
        return self.in_sensitive_episode(person.episode_id)

    def folder(self, cwd: str | None) -> bool:
        """Inside the folder of any project version that is sensitive (a retracted one, or a
        folder a correction changed or the user took away, still names the project), on any PC.
        The sensitive folders are found once and each answer is kept: sessions share few
        folders."""
        if not cwd:
            return False
        if self._roots is None:
            projects = {
                e.id: e for e in self.episodes if e.kind is EpisodeKind.PROJECT and self.episode(e)
            }
            self._roots = [e.path for e in projects.values() if e.path is not None]
            self._roots += [path for e, path in self._memory.folder_versions() if e in projects]
            self._places = self._memory.places()
        if cwd not in self._folders:
            spots = self._places.every(cwd)
            self._folders[cwd] = any(path_within(s, root) for root in self._roots for s in spots)
        return self._folders[cwd]


def _flagged_chains[R: (Fact, Episode)](
    versions: list[R], head: Callable[[R], R]
) -> dict[int, bool]:
    flagged: dict[int, bool] = {}
    for v in versions:
        key = head(v).id
        flagged[key] = flagged.get(key, False) or v.sensitive
    return flagged


def heads[R: (Fact, Episode, Person)](versions: list[R]) -> Callable[[R], R]:
    """The live (or last) version at the end of a record's correction chain."""
    by_id = {v.id: v for v in versions}

    def head(record: R) -> R:
        seen = set()
        while record.corrected_by is not None and record.id not in seen:
            seen.add(record.id)
            record = by_id.get(record.corrected_by, record)
        return record

    return head
