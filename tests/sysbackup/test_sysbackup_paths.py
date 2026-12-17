"""The files in the sysbackup folder (design "The system backup": its own folder)."""

from pathlib import Path

from sysbackup.paths import STATUS_NAME, Home


def test_the_folder_layout(tmp_path: Path) -> None:
    home = Home(tmp_path / "sb")
    assert home.config == tmp_path / "sb" / "config.toml"
    assert home.password == tmp_path / "sb" / "password"
    assert home.staging == tmp_path / "sb" / "staging"
    assert home.status == tmp_path / "sb" / "status.json"
    assert home.logs == tmp_path / "sb" / "logs"
    assert STATUS_NAME == "status.json"


def test_another_root_moves_every_file(tmp_path: Path) -> None:
    home = Home(tmp_path / "other")
    assert {p.parent for p in (home.config, home.password, home.staging, home.status)} == {
        tmp_path / "other"
    }
