"""What gets installed: the marketplace entry, the one version, and the wheel's contents.

The wheel is built for real (a second or two with `uv`), because a wrong exclude pattern or a
data file left out only shows in the built file.
"""

import configparser
import io
import json
import shutil
import subprocess
import sys
import tomllib
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

import memjoin
from memjoin.adapters.cli.main import main as cli

REPO = Path(__file__).resolve().parents[2]
PLUGIN = REPO / "plugin"
COMMANDS = {
    "memjoin",
    "memjoin-hook",
    "memjoin-guard",
    "memjoin-display",
    "memjoin-mcp",
    "sysbackup",  # phase 6: the system backup, its own package in the same install
}


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def manifest() -> Any:
    return load(PLUGIN / ".claude-plugin" / "plugin.json")


def marketplace() -> Any:
    return load(REPO / ".claude-plugin" / "marketplace.json")


def project() -> Any:
    return tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def install_command() -> str:
    return f"claude plugin install {manifest()['name']}@{marketplace()['name']}"


# --- the marketplace ---


def test_the_marketplace_lists_this_plugin() -> None:
    assert marketplace()["name"] == "memjoin"
    [entry] = marketplace()["plugins"]
    assert entry["name"] == manifest()["name"]
    assert entry["source"] == "./plugin"
    assert (REPO / entry["source"] / ".claude-plugin" / "plugin.json").is_file()


def test_the_plugin_manifest_is_the_only_place_for_its_version() -> None:
    """A second version in the marketplace entry could silently drift from plugin.json."""
    [entry] = marketplace()["plugins"]
    assert "version" not in entry


def test_the_marketplace_doesnt_name_a_person() -> None:
    assert marketplace()["owner"] == {"name": "memjoin"}


# --- one version ---


def test_code_and_plugin_share_one_version() -> None:
    version = project()["version"]
    assert version != "0.0.0"
    assert memjoin.__version__ == version
    assert manifest()["version"] == version


# --- the install steps ---


def test_init_names_the_real_install_command(tmp_path: Path) -> None:
    out = io.StringIO()
    code = cli(
        ["init"],
        stdout=out,
        stderr=io.StringIO(),
        env={"MEMORY_HOME": str(tmp_path / "memory")},
        now=datetime(2026, 11, 8, tzinfo=UTC),
        cwd="/x",
        git=None,
    )
    assert code == 0
    assert install_command() in out.getvalue()
    assert "--plugin-dir" not in out.getvalue()
    assert "dev plugin" not in out.getvalue()


def test_the_readme_holds_every_install_step() -> None:
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert "uv tool install --editable <folder>" in readme
    assert "claude plugin marketplace add" in readme
    assert install_command() in readme


# --- the wheel ---


@pytest.fixture(scope="module")
def wheel(tmp_path_factory: pytest.TempPathFactory) -> Path:
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("needs uv")
    out = tmp_path_factory.mktemp("dist")
    subprocess.run(
        [uv, "build", "--wheel", "--out-dir", str(out)],
        cwd=REPO,
        capture_output=True,
        timeout=120,
        check=True,
    )
    [built] = list(out.glob("*.whl"))
    return built


def names(wheel: Path) -> set[str]:
    with zipfile.ZipFile(wheel) as archive:
        return set(archive.namelist())


def test_the_wheel_holds_all_of_the_product(wheel: Path) -> None:
    src = REPO / "src"
    expected = {
        p.relative_to(src).as_posix()
        for package in ("memjoin", "sysbackup")
        for p in (src / package).rglob("*")
        if p.is_file()
        and "__pycache__" not in p.parts
        and not p.relative_to(src).as_posix().startswith("memjoin/evaluation/")
    }
    assert any(name.endswith(".sql") for name in expected)
    assert "sysbackup/cli.py" in expected
    assert expected <= names(wheel)


def test_the_wheel_holds_nothing_else(wheel: Path) -> None:
    info = f"memjoin-{project()['version']}.dist-info/"
    for name in names(wheel):
        assert name.startswith(("memjoin/", "sysbackup/", info)), name
        assert not name.startswith("memjoin/evaluation"), name
        assert "__pycache__" not in name, name


def test_the_wheel_declares_the_commands(wheel: Path) -> None:
    info = f"memjoin-{project()['version']}.dist-info/entry_points.txt"
    with zipfile.ZipFile(wheel) as archive:
        text = archive.read(info).decode("utf-8")
    points = configparser.ConfigParser()
    points.read_string(text)
    assert set(points["console_scripts"]) == COMMANDS


def test_the_commands_import_from_the_wheel_alone(wheel: Path, tmp_path: Path) -> None:
    """The dependencies come from this environment, memjoin itself from the unpacked wheel."""
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(tmp_path / "unpacked")
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "import memjoin, memjoin.adapters.cli.main, memjoin.adapters.cli.hook,"
        "memjoin.adapters.cli.tool_guard, memjoin.adapters.mcp.__main__, sysbackup.cli;"
        "print(memjoin.__file__); print(sysbackup.cli.__file__)"
    )
    done = subprocess.run(
        [sys.executable, "-P", "-c", code, str(tmp_path / "unpacked")],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    printed = done.stdout.splitlines()
    assert len(printed) == 2
    for path in printed:
        assert Path(path).is_relative_to(tmp_path / "unpacked")


def test_the_module_manifest_names_every_plugin_hook() -> None:
    """Wave 2, A6.21: `module.toml` lacked `MessageDisplay`, and nothing compared the two."""
    manifest = tomllib.loads((REPO / "module.toml").read_text(encoding="utf-8"))
    assert "triggers" in manifest, "module.toml has no [triggers] table"
    listed = manifest["triggers"]["hooks"]
    assert len(listed) == len(set(listed)), f"a hook listed twice: {listed}"
    hooks = json.loads((REPO / "plugin" / "hooks" / "hooks.json").read_text(encoding="utf-8"))
    wired = set(hooks["hooks"])
    assert set(listed) == wired, f"differ: {sorted(set(listed) ^ wired)}"
