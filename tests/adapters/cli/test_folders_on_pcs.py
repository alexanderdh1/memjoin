"""One project on two PCs, each with its own folder (plan 0015, slice 6): the real hooks."""

import io
import shutil
from contextlib import closing
from datetime import UTC
from pathlib import Path
from typing import Any

import pytest

from made_up_days import at, data_home, query, reply, user
from made_up_pc import PC, OneMachine, remember
from made_up_server import Server
from memjoin.adapters.cli import client, main
from memjoin.core.backups import backup_lock
from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.export import export_files
from memjoin.core.folders import Checkout
from memjoin.core.learner import learner_context
from memjoin.core.memory import Category, EpisodeKind, Memory, Provenance, Source
from memjoin.core.paths import path_within
from memjoin.core.projects import add_folder, remove_folder
from memjoin.core.push import prompt_push
from memjoin.core.queue import Queue
from memjoin.core.sensitivity import Sensitivity

STATED = Provenance(Source.STATED)
ORIGIN = '[remote "origin"]\n\turl = https://me:tok3n@github.com/x/shared.git\n'


def clone(root: Path, config: str = ORIGIN) -> Path:
    for name in (".git", "app", "lib"):
        (root / name).mkdir(parents=True)
    (root / ".git" / "config").write_text(config)
    return root


class Desk:
    """Two PCs, one server, and a project in `app` of a repo that both have."""

    def __init__(self, tmp_path: Path) -> None:
        self.home = data_home(tmp_path / "server")
        remember(self.home, "keeps a walrus diary")
        self.server = Server(self.home, clock=FixedClock(at(100)))
        self.there, self.here = clone(tmp_path / "desk"), clone(tmp_path / "lap" / "code")
        self.pcs = {}
        for name in ("desktop", "laptop"):
            (tmp_path / f"of-{name}").mkdir()
            self.pcs[name] = PC(tmp_path / f"of-{name}", self.server)
        self.app = self.project("Plots", self.there / "app")

    def memory(self, conn: Any) -> Memory:
        return Memory(conn, FixedClock(at(0)), UTC)

    def project(self, title: str, path: Path, sensitive: bool = False) -> int:
        with closing(connect(self.home / "memory.db")) as conn:
            return (
                self.memory(conn)
                .add_episode(
                    EpisodeKind.PROJECT,
                    title,
                    provenance=STATED,
                    path=str(path),
                    sensitive=sensitive,
                )
                .id
            )

    def on(self, name: str, event: str, minute: float, ext_id: str, cwd: Path, **more: Any) -> str:
        self.server.name = name
        return self.pcs[name].hook(event, minute, ext_id, cwd=str(cwd), **more)

    def desktop(self, event: str, minute: float, cwd: Path, **more: Any) -> str:
        return self.on("desktop", event, minute, f"d{cwd.name}", cwd, **more)

    def laptop(self, event: str, minute: float, cwd: Path, **more: Any) -> str:
        return self.on("laptop", event, minute, f"l{cwd.name}", cwd, **more)


@pytest.fixture
def desk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Desk:
    monkeypatch.setattr(client, "WAIT_S", 0.0)
    real = client.repos

    def own(home: Path, user_home: str | None) -> list[Checkout]:
        """The two PCs share this machine's disk: each tells of its own side only."""
        side = tmp_path / ("desk" if "of-desktop" in str(home) else "lap")
        return [c for c in real(home, user_home) if path_within(c.root, str(side))]

    monkeypatch.setattr(client, "repos", own)
    return Desk(tmp_path)


HERE = "Plots (e1)"


def test_the_second_pc_knows_the_project_at_once(desk: Desk) -> None:
    assert HERE in desk.desktop("SessionStart", 0, desk.there / "app")
    assert HERE in desk.laptop("SessionStart", 1, desk.here / "app")
    assert HERE in desk.laptop("SessionStart", 2, desk.here / "app" / "src")
    for other in (desk.here, desk.here / "lib"):
        assert HERE not in desk.laptop("SessionStart", 3, other)
    remotes = query(desk.home, "SELECT DISTINCT remote FROM checkouts")
    assert remotes == [("github.com/x/shared",)]
    for pc in desk.pcs.values():
        assert pc.errors() == []
        assert "tok3n" not in (pc.home / "outbox.db").read_bytes().decode("latin-1")


def test_a_session_anywhere_on_the_first_pc_is_enough(desk: Desk, tmp_path: Path) -> None:
    """It also tells of the repos of every known project."""
    elsewhere = tmp_path / "notes"
    elsewhere.mkdir()
    desk.desktop("SessionStart", 0, elsewhere)
    assert HERE in desk.laptop("SessionStart", 1, desk.here / "app")


def test_a_mode_and_a_task_belong_to_the_one_project(desk: Desk) -> None:
    desk.desktop("SessionStart", 0, desk.there / "app")
    desk.laptop("SessionStart", 1, desk.here / "app")
    words = 'memjoin: mode build · task+ "Axis labels" feature 20m'
    desk.laptop("UserPromptSubmit", 2, desk.here / "app", prompt="go")
    laptop = desk.pcs["laptop"]
    laptop.says("lapp", user("go", at(2)), reply(words, at(3), "end_turn"))
    desk.laptop("Stop", 4, desk.here / "app", last_assistant_message=words)
    assert query(desk.home, "SELECT count(*) FROM episodes") == [(1,)]
    assert query(desk.home, "SELECT episode_id FROM tasks") == [(1,)]
    card = desk.desktop("SessionStart", 10, desk.there / "app")
    assert "mode: build" in card
    assert "Axis labels" in card
    assert "Axis labels" not in desk.desktop("SessionStart", 11, desk.there / "lib")


def test_a_prompt_and_the_learner_know_the_project(desk: Desk) -> None:
    with closing(connect(desk.home / "memory.db")) as conn:
        memory = desk.memory(conn)
        for title, episode in (
            ("viridis colour palette for each plot made here", desk.app),
            ("viridis colour palette elsewhere", None),
        ):
            memory.add_fact(
                title, Category.OTHER, confidence=0.9, provenance=STATED, episode_id=episode
            )
        memory.add_fact(
            "build",
            Category.LEARNING,
            confidence=0.9,
            provenance=STATED,
            key="learning.mode",
            episode_id=desk.app,
        )
    desk.desktop("SessionStart", 0, desk.there / "app")
    for part, first in (
        ("app", "viridis colour palette for each plot made here"),
        ("lib", "viridis colour palette elsewhere"),
    ):
        desk.laptop("SessionStart", 1, desk.here / part)
        with closing(connect(desk.home / "memory.db")) as conn:
            cwd = str(desk.here / part)
            clock = FixedClock(at(5))
            asked = {
                "prompt": "viridis colour palette",
                "cwd": cwd,
                "languages": ("en",),
                "seen": (),
            }
            push = prompt_push(conn, clock, UTC, session_id=None, **asked)  # type: ignore[arg-type]
            learner = learner_context(conn, clock, UTC, topic="plots", cwd=cwd)
        assert first in push.text.splitlines()[1], part
        assert ("mode: build" in learner.text) == (part == "app")


def test_a_task_from_before_the_project(desk: Desk) -> None:
    """Started on the laptop, in a folder that became a project on the desktop later."""
    desk.desktop("SessionStart", 0, desk.there / "app")
    desk.laptop("SessionStart", 1, desk.here / "lib")
    words = 'memjoin: task+ "Legend order" feature 20m'
    desk.laptop("UserPromptSubmit", 2, desk.here / "lib", prompt="go")
    desk.pcs["laptop"].says("llib", user("go", at(2)), reply(words, at(3), "end_turn"))
    desk.laptop("Stop", 4, desk.here / "lib", last_assistant_message=words)
    desk.project("Library", desk.there / "lib")
    assert "Legend order" in desk.desktop("SessionStart", 5, desk.there / "lib")
    assert "Legend order" not in desk.desktop("SessionStart", 6, desk.there / "app")


def test_only_a_sessions_start_looks_at_repos(desk: Desk, monkeypatch: pytest.MonkeyPatch) -> None:
    looked: list[str] = []

    def all_of_them(home: Path, user_home: str | None) -> list[Checkout]:
        looked.append("all")
        return []

    monkeypatch.setattr(client, "repos", all_of_them)
    monkeypatch.setattr("memjoin.core.folders.find_checkout", lambda cwd, home: looked.append(cwd))
    cwd = desk.here / "app"
    desk.laptop("SessionStart", 0, cwd)
    desk.laptop("UserPromptSubmit", 1, cwd, prompt="go")
    desk.laptop("Stop", 2, cwd, last_assistant_message="ok")
    desk.laptop("SessionEnd", 3, cwd, reason="exit")
    assert looked == [str(cwd), "all"]


def test_a_failed_look_costs_nothing_else(desk: Desk, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object) -> None:
        raise RecursionError("private words")

    monkeypatch.setattr("memjoin.core.folders.find_checkout", fail)
    desk.laptop("SessionStart", 0, desk.here / "app")  # its own repo
    assert query(desk.home, "SELECT count(*) FROM sessions") == [(1,)]
    laptop = desk.pcs["laptop"]
    assert [status for status, _ in laptop.items("hook")] == ["applied"]
    assert laptop.errors() == ["SessionStart repo RecursionError", "_send repos RecursionError"]
    assert query(desk.home, "SELECT held FROM devices WHERE name = 'laptop'")[-1] == (0,)


def test_the_card_doesnt_wait_for_the_other_repos(
    desk: Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    laptop = desk.pcs["laptop"]
    contacts: list[int] = []

    def slow(home: Path, user_home: str | None) -> list[Checkout]:
        contacts.append(client.contacts(laptop.home))
        return [Checkout(str(desk.there), "github.com/x/more")]

    monkeypatch.setattr(client, "repos", slow)
    desk.laptop("SessionStart", 0, desk.here / "app")
    assert contacts == [1]  # it had ended, as far as the card is concerned
    assert ("github.com/x/more",) in query(desk.home, "SELECT remote FROM checkouts")


def test_without_an_address_the_user_says_it(desk: Desk) -> None:
    for root in (desk.there, desk.here):
        (root / ".git" / "config").write_text("")
    desk.desktop("SessionStart", 0, desk.there / "app")
    assert HERE not in desk.laptop("SessionStart", 1, desk.here / "app")
    assert query(desk.home, "SELECT * FROM checkouts") == []
    with closing(connect(desk.home / "memory.db")) as conn:
        add_folder(desk.memory(conn), desk.app, str(desk.here / "app"))
    assert HERE in desk.laptop("SessionStart", 2, desk.here / "app")
    assert HERE in desk.desktop("SessionStart", 3, desk.there / "app")


def test_a_repo_with_a_new_address(desk: Desk) -> None:
    desk.desktop("SessionStart", 0, desk.there / "app")
    desk.laptop("SessionStart", 1, desk.here / "app")
    config = desk.here / ".git" / "config"
    shutil.move(config, config.with_name("away"))  # one failed look takes nothing away
    assert HERE in desk.laptop("SessionStart", 2, desk.here / "app")
    config.write_text(ORIGIN.replace("shared", "other"))
    assert HERE not in desk.laptop("SessionStart", 3, desk.here / "app")


@pytest.mark.parametrize(
    "sent",
    [
        "x",
        [1],
        [{"root": "/x"}],
        [{"root": 1, "remote": "github.com/x/y"}],
        [{"root": "/", "remote": "github.com/x/y"}],
        [{"root": "/x", "remote": "tok3n@github.com/x/y"}],
    ],
)
def test_what_cant_be_a_repo_costs_only_that(desk: Desk, sent: object) -> None:
    def before(message: dict[str, Any]) -> None:
        for step in message.get("do", []):
            if "checkouts" in step.get("item", {}):
                step["item"]["checkouts"] = sent
        if "repos" in message:
            message["repos"] = sent

    desk.server.before = before
    desk.laptop("SessionStart", 0, desk.here / "app")
    assert query(desk.home, "SELECT * FROM checkouts") == []
    assert query(desk.home, "SELECT count(*) FROM sessions") == [(1,)]
    (log,) = (desk.home / "logs").glob("hook-errors.log")
    assert "checkout InvalidOperation" in log.read_text()
    assert "tok3n" not in log.read_text()


def test_an_item_of_an_older_memjoin(desk: Desk) -> None:
    def before(message: dict[str, Any]) -> None:
        for step in message.get("do", []):
            step.get("item", {}).pop("checkouts", None)

    desk.server.before = before
    desk.laptop("SessionStart", 0, desk.here / "app")
    assert query(desk.home, "SELECT count(*) FROM sessions") == [(1,)]
    assert desk.pcs["laptop"].errors() == []


# --- what must stay hidden, and what must stay out ---


@pytest.mark.parametrize("by_hand", [False, True])
def test_a_sensitive_project_is_sensitive_on_every_pc(desk: Desk, by_hand: bool) -> None:
    secret = desk.project("Clinic", desk.there / "lib", sensitive=True)
    if by_hand:
        (desk.here / ".git" / "config").write_text("")
        with closing(connect(desk.home / "memory.db")) as conn:
            add_folder(desk.memory(conn), secret, str(desk.here / "lib"))
            remove_folder(desk.memory(conn), secret, str(desk.here / "lib"))
    desk.laptop("SessionStart", 1, desk.here / "lib")  # before the desktop is heard of
    desk.desktop("SessionStart", 2, desk.there / "app")
    with closing(connect(desk.home / "memory.db")) as conn:
        conn.execute("UPDATE sessions SET summary = 'saw the doctor' WHERE ext_id = 'llib'")
        memory = desk.memory(conn)
        assert Sensitivity(memory).folder(str(desk.here / "lib" / "src"))
        assert not Sensitivity(memory).folder(str(desk.here / "app"))
        files = export_files(conn, FixedClock(at(5)), UTC)
    shown = {name for name, text in files.items() if "saw the doctor" in text}
    assert shown == {"sensitive.md"}
    assert "Clinic" not in desk.laptop("SessionStart", 3, desk.here / "lib")


def test_sensitive_around_a_project_that_is_not(desk: Desk) -> None:
    """The nearest project decides whose session it is, any sensitive one around it hides it."""
    desk.project("All of it", desk.there, sensitive=True)
    desk.desktop("SessionStart", 0, desk.there / "app")
    desk.laptop("SessionStart", 1, desk.here / "app")
    with closing(connect(desk.home / "memory.db")) as conn:
        assert Sensitivity(desk.memory(conn)).folder(str(desk.here / "app"))


def test_an_excluded_folder_is_excluded_on_every_pc(desk: Desk) -> None:
    """Also one that the repo lies in: the setting names the first PC's folders."""
    for name, pc, root in (
        ("desktop", desk.desktop, desk.there),
        ("laptop", desk.laptop, desk.here),
    ):
        for number, part in enumerate(("app", "lib")):
            pc("SessionStart", number, root / part)
            desk.pcs[name].says(
                f"{name[0]}{part}", {**user("go", at(number)), "origin": {"kind": "human"}}
            )
            pc("SessionEnd", number + 5, root / part, reason="exit")

    def left(*exclude: Path) -> set[str]:
        with closing(connect(desk.home / "memory.db")) as conn:
            conn.execute("UPDATE sessions SET status = 'pending'")
            queue = Queue(conn, FixedClock(at(60)), desk.home / "transcripts")
            queue.prefilter([str(folder) for folder in exclude])
            rows = conn.execute("SELECT ext_id FROM sessions WHERE status = 'pending'")
            return {row[0] for row in rows}

    everything = left()
    assert {"dlib", "llib"} <= everything
    assert left(desk.there / "app") == everything - {"dapp", "lapp"}
    assert left(desk.there.parent / "desk") == set()


def test_a_path_with_another_repo_on_each_pc(desk: Desk) -> None:
    """No project is shown by it, but what was hidden or excluded stays so."""
    desk.project("Clinic", desk.there / "lib", sensitive=True)
    desk.desktop("SessionStart", 0, desk.there / "app")
    for part in ("app", "lib"):
        desk.laptop("SessionStart", 1, desk.here / part)
        typed = {**user("go", at(1)), "origin": {"kind": "human"}}
        desk.pcs["laptop"].says(f"l{part}", typed)
        desk.laptop("SessionEnd", 2, desk.here / part, reason="exit")
    with closing(connect(desk.home / "memory.db")) as conn:
        conn.execute(
            "INSERT INTO checkouts (device_id, root, remote) "
            "SELECT device_id, ?, 'github.com/x/other' FROM checkouts WHERE root = ?",
            (str(desk.there), str(desk.here)),
        )
        conn.execute("UPDATE sessions SET status = 'pending' WHERE ext_id LIKE 'l%'")
        assert Sensitivity(desk.memory(conn)).folder(str(desk.here / "lib"))
        queue = Queue(conn, FixedClock(at(60)), desk.home / "transcripts")
        assert [s.ext_id for s in queue.prefilter([str(desk.there / "app")])] == ["lapp"]
    desk.laptop("SessionStart", 5, desk.here / "app")  # the copy
    assert HERE not in desk.laptop("SessionStart", 6, desk.here / "app")


def test_one_search_at_a_time(desk: Desk) -> None:
    with backup_lock(desk.pcs["desktop"].home / "locks" / "repos"):  # hangs on a dead drive
        desk.desktop("SessionStart", 0, desk.there.parent)
    assert query(desk.home, "SELECT * FROM checkouts") == []
    assert query(desk.home, "SELECT count(*) FROM sessions") == [(1,)]


def test_repos_that_dont_arrive_come_with_the_next_session(desk: Desk) -> None:
    said = desk.server.said
    for how in ("out", "back"):

        def before(message: dict[str, Any], how: str = how) -> None:
            if "repos" in message:
                desk.server.breaks[len(said) + 1] = how

        desk.server.before = before
        desk.desktop("SessionStart", 0, desk.there.parent)
        assert desk.pcs["desktop"].errors() == []
        wanted = [] if how == "out" else [(str(desk.there),)]
        assert query(desk.home, "SELECT root FROM checkouts") == wanted


# --- one machine ---


def test_one_machine_looks_at_no_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("memjoin.core.folders.find_checkout", lambda *args: pytest.fail("looked"))
    one = OneMachine(tmp_path)
    one.hook("SessionStart", 0, cwd=str(clone(tmp_path / "code")))
    assert query(one.home, "SELECT * FROM checkouts") == []


# --- the commands ---


def typed(desk: Desk, pc: str, *argv: str, cwd: Path) -> tuple[int, str, str]:
    desk.server.name = pc
    out, err = io.StringIO(), io.StringIO()
    code = main.main(
        list(argv),
        stdout=out,
        stderr=err,
        env={"MEMORY_HOME": str(desk.pcs[pc].home)},
        now=at(20),
        cwd=str(cwd),
        git=None,
    )
    return code, out.getvalue(), err.getvalue()


def test_the_folder_commands_on_a_pc(desk: Desk, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client, "connector", lambda *args: desk.server.connect)
    there, here = desk.there / "app", desk.here / "app"
    desk.desktop("SessionStart", 0, there)
    (desk.here / ".git" / "config").write_text("")
    desk.laptop("SessionStart", 1, here)
    assert typed(desk, "laptop", "add-folder", "e1", "nope", cwd=here)[0] == 1
    line = f"e1 Plots: {there}, {here}\n"
    assert typed(desk, "laptop", "add-folder", "e1", ".", cwd=here) == (0, line, "")
    assert HERE in desk.laptop("SessionStart", 2, here)
    shutil.rmtree(desk.here)
    gone = typed(desk, "laptop", "remove-folder", "e1", "app", cwd=desk.here)
    assert gone == (0, f"e1 Plots: {there}\n", "")
    new = clone(desk.here.parent / "new", "") / "app"
    code, out, _ = typed(desk, "laptop", "move-project", "e1", ".", cwd=new)
    assert code == 0
    assert "the old folder still counts" in out
    assert "memjoin remove-folder e2 FOLDER" in out
    assert "Plots (e2)" in desk.laptop("SessionStart", 3, new)
    assert "Plots (e2)" in desk.desktop("SessionStart", 4, there)
