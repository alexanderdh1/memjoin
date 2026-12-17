"""The list of backup sets in `config.toml` (phase 6 slice 1; design "The system backup")."""

import os
from pathlib import Path

import pytest

from sysbackup.config import (
    DEFAULT_KEEP,
    BackupSet,
    Config,
    ConfigError,
    Keep,
    default_home,
    load,
    parse,
)

DESIGN_EXAMPLE = """\
repository = "rclone:b2:sysbackup-x7k2/sysbackup"
keep = { daily = 7, weekly = 4, monthly = 6 }

[[set]]
name = "memjoin"
path = "~/.personal-memory"
exclude = ["transcripts", "backups"]

[[set]]
name = "tasks"
path = "~/.personal-tasks"

[[set]]
name = "assistant"
path = "~/.personal-assistant"
"""


@pytest.fixture
def user_home(tmp_path: Path) -> Path:
    return tmp_path / "home"


@pytest.fixture
def home(user_home: Path) -> Path:
    return user_home / ".sysbackup"


def config(sets: str, *, top: str = 'repository = "rclone:b2:sysbackup-x7k2/sysbackup"\n') -> str:
    return top + sets


def one_set(**fields: str) -> str:
    lines = "".join(f"{key} = {value}\n" for key, value in fields.items())
    return config("[[set]]\n" + lines)


def refused(text: str, user_home: Path, home: Path) -> str:
    with pytest.raises(ConfigError) as caught:
        parse(text, user_home=user_home, home=home)
    return str(caught.value)


# --- the format ---


def test_the_design_example_parses_exactly(user_home: Path, home: Path) -> None:
    assert parse(DESIGN_EXAMPLE, user_home=user_home, home=home) == Config(
        repository="rclone:b2:sysbackup-x7k2/sysbackup",
        keep=Keep(daily=7, weekly=4, monthly=6),
        sets=(
            BackupSet("memjoin", user_home / ".personal-memory", ("transcripts", "backups")),
            BackupSet("tasks", user_home / ".personal-tasks", ()),
            BackupSet("assistant", user_home / ".personal-assistant", ()),
        ),
    )


def test_another_list_gives_another_config(user_home: Path, home: Path, tmp_path: Path) -> None:
    folder = tmp_path / "elsewhere"
    text = (
        'repository = "/backups/repo"\n'
        "keep = { daily = 2, weekly = 0, monthly = 1 }\n"
        f'[[set]]\nname = "a-1"\npath = \'{folder}\'\nexclude = ["cache"]\n'
    )
    assert parse(text, user_home=user_home, home=home) == Config(
        repository="/backups/repo",
        keep=Keep(2, 0, 1),
        sets=(BackupSet("a-1", folder, ("cache",)),),
    )


@pytest.mark.parametrize(
    ("keep", "expected"),
    [
        ("", DEFAULT_KEEP),
        ("keep = { daily = 3 }\n", Keep(3, 4, 6)),
        ("keep = { monthly = 0 }\n", Keep(7, 4, 0)),
    ],
)
def test_keep_defaults_per_key(keep: str, expected: Keep, user_home: Path, home: Path) -> None:
    text = config('[[set]]\nname = "a"\npath = "~/a"\n', top=f'repository = "r"\n{keep}')
    assert parse(text, user_home=user_home, home=home).keep == expected
    assert Keep(7, 4, 6) == DEFAULT_KEEP


@pytest.mark.parametrize(
    ("keep", "names"),
    [
        ("{ daily = -1 }", "keep.daily"),
        ("{ weekly = true }", "keep.weekly"),
        ("{ monthly = 1.5 }", "keep.monthly"),
        ('{ daily = "7" }', "keep.daily"),
        ("{ yearly = 1 }", "keep.yearly"),
        ("{ daily = 0, weekly = 0, monthly = 0 }", "keeps nothing"),
        ("7", "keep"),
    ],
)
def test_a_bad_keep_is_refused(keep: str, names: str, user_home: Path, home: Path) -> None:
    text = config('[[set]]\nname = "a"\npath = "~/a"\n', top=f'repository = "r"\nkeep = {keep}\n')
    assert names in refused(text, user_home, home)


def test_the_host_defaults_to_the_neutral_name(user_home: Path, home: Path) -> None:
    assert parse(DESIGN_EXAMPLE, user_home=user_home, home=home).host == "sysbackup"


def test_a_second_device_names_its_own_host(user_home: Path, home: Path) -> None:
    text = config('[[set]]\nname = "a"\npath = "~/a"\n', top='repository = "r"\nhost = "pi-1"\n')
    assert parse(text, user_home=user_home, home=home).host == "pi-1"


@pytest.mark.parametrize("host", ['"Pi"', '""', "3", '"a b"'])
def test_a_bad_host_is_refused(host: str, user_home: Path, home: Path) -> None:
    text = config('[[set]]\nname = "a"\npath = "~/a"\n', top=f'repository = "r"\nhost = {host}\n')
    assert "host" in refused(text, user_home, home)


# --- paths ---


@pytest.mark.parametrize(
    ("path", "parts"),
    [
        ('"~/a/b"', ("a", "b")),
        ('"~/a/../b"', ("b",)),
        ('"~/b/"', ("b",)),
    ],
)
def test_a_home_path_is_expanded_and_normalised(
    path: str, parts: tuple[str, ...], user_home: Path, home: Path
) -> None:
    [backup_set] = parse(one_set(name='"a"', path=path), user_home=user_home, home=home).sets
    assert backup_set.path == user_home.joinpath(*parts)


def test_an_absolute_path_is_kept(tmp_path: Path, user_home: Path, home: Path) -> None:
    folder = tmp_path / "data"
    [backup_set] = parse(
        one_set(name='"a"', path=f"'{folder}'"), user_home=user_home, home=home
    ).sets
    assert backup_set.path == folder


@pytest.mark.parametrize("path", ['"data/x"', '"~other/x"', '""', "3", '["~/a"]'])
def test_a_path_that_is_not_absolute_is_refused(path: str, user_home: Path, home: Path) -> None:
    assert "set 1 (a): path" in refused(one_set(name='"a"', path=path), user_home, home)


@pytest.mark.parametrize(
    "path",
    [
        '"~/.sysbackup"',
        '"~"',
        '"~/.sysbackup/staging"',
        '"~/.sysbackup/staging/../x"',
        '"~/.sysbackup/"',
    ],
)
def test_a_path_overlapping_the_sysbackup_folder_is_refused(
    path: str, user_home: Path, home: Path
) -> None:
    message = refused(one_set(name='"a"', path=path), user_home, home)
    assert "set 1 (a)" in message
    assert "sysbackup folder" in message


def test_a_sibling_of_the_sysbackup_folder_is_fine(user_home: Path, home: Path) -> None:
    [backup_set] = parse(
        one_set(name='"a"', path='"~/.sysbackup-old"'), user_home=user_home, home=home
    ).sets
    assert backup_set.path == user_home / ".sysbackup-old"


def test_the_same_folder_twice_is_refused(user_home: Path, home: Path) -> None:
    text = config(
        '[[set]]\nname = "one"\npath = "~/x"\n'
        f"[[set]]\nname = \"two\"\npath = '{user_home / 'y' / '..' / 'x'}'\n"
    )
    message = refused(text, user_home, home)
    assert "one" in message
    assert "two" in message


@pytest.mark.parametrize(("first", "second"), [("~/x", "~/x/sub"), ("~/x/sub", "~/x")])
def test_a_folder_inside_another_set_is_refused(
    first: str, second: str, user_home: Path, home: Path
) -> None:
    text = config(
        f'[[set]]\nname = "one"\npath = "{first}"\n[[set]]\nname = "two"\npath = "{second}"\n'
    )
    assert "one inside the other" in refused(text, user_home, home)


def test_neighbouring_folders_are_fine(user_home: Path, home: Path) -> None:
    text = config('[[set]]\nname = "one"\npath = "~/x"\n[[set]]\nname = "two"\npath = "~/x2"\n')
    assert len(parse(text, user_home=user_home, home=home).sets) == 2


def test_a_tilde_backslash_path(user_home: Path, home: Path) -> None:
    """Windows reads `~\\x` as a home path; on POSIX a backslash is part of a name."""
    text = one_set(name='"a"', path=f"'~{chr(92)}x'")
    if os.name == "nt":
        [backup_set] = parse(text, user_home=user_home, home=home).sets
        assert backup_set.path == user_home / "x"
    else:
        assert "path" in refused(text, user_home, home)


def test_the_repository_is_stored_without_surrounding_spaces(user_home: Path, home: Path) -> None:
    text = config('[[set]]\nname = "a"\npath = "~/a"\n', top='repository = "  rclone:x:y "\n')
    assert parse(text, user_home=user_home, home=home).repository == "rclone:x:y"


def test_a_relative_sysbackup_folder_is_refused(user_home: Path) -> None:
    text = one_set(name='"a"', path='"~/a"')
    assert "absolute" in refused(text, user_home, Path("relative"))


@pytest.mark.skipif(os.name != "nt", reason="Windows paths ignore case")
def test_the_same_folder_in_another_case_is_refused_on_windows(user_home: Path, home: Path) -> None:
    upper = str(user_home / "X").upper()
    text = config(
        f'[[set]]\nname = "one"\npath = "~/x"\n[[set]]\nname = "two"\npath = \'{upper}\'\n'
    )
    assert "two" in refused(text, user_home, home)


# --- names ---


@pytest.mark.parametrize("name", ["a", "a" * 32, "a-1", "0"])
def test_a_good_name_is_kept(name: str, user_home: Path, home: Path) -> None:
    [backup_set] = parse(
        one_set(name=f'"{name}"', path='"~/a"'), user_home=user_home, home=home
    ).sets
    assert backup_set.name == name


@pytest.mark.parametrize(
    "name",
    [
        '"' + "a" * 33 + '"',
        '""',
        '"Mem"',
        '"mem_layer"',
        '"mem layer"',
        '"-a"',
        '"--host"',
        '"a\\n"',
        f'"{chr(0xE9)}"',
        f'"{chr(0x0661)}"',
        "1",
    ],
)
def test_a_bad_name_is_refused(name: str, user_home: Path, home: Path) -> None:
    assert "set 1: name" in refused(one_set(name=name, path='"~/a"'), user_home, home)


def test_the_same_name_twice_is_refused(user_home: Path, home: Path) -> None:
    text = config('[[set]]\nname = "tasks"\npath = "~/a"\n[[set]]\nname = "tasks"\npath = "~/b"\n')
    message = refused(text, user_home, home)
    assert message.startswith("config.toml: set 2")
    assert "tasks" in message


# --- excludes ---


def test_a_missing_exclude_is_empty(user_home: Path, home: Path) -> None:
    [backup_set] = parse(one_set(name='"a"', path='"~/a"'), user_home=user_home, home=home).sets
    assert backup_set.exclude == ()


@pytest.mark.parametrize(
    "exclude",
    [
        '["a/b"]',
        f"['a{chr(92)}b']",
        '[".."]',
        '["."]',
        '[""]',
        '"transcripts"',
        "[3]",
        '["cache", "cache"]',
    ],
)
def test_a_bad_exclude_is_refused(exclude: str, user_home: Path, home: Path) -> None:
    text = one_set(name='"a"', path='"~/a"', exclude=exclude)
    assert "set 1 (a): exclude" in refused(text, user_home, home)


# --- the file as a whole ---


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ('[[set]]\nname = "a"\npath = "~/a"\n', "repository"),
        ('repository = ""\n[[set]]\nname = "a"\npath = "~/a"\n', "repository"),
        ('repository = 3\n[[set]]\nname = "a"\npath = "~/a"\n', "repository"),
        ('repository = "r"\n', "no [[set]]"),
        ('repository = "r"\nset = "x"\n', "[[set]]"),
        ('repository = "r"\n[set]\nname = "a"\npath = "~/a"\n', "[[set]]"),
        ('repository = "r"\nsets = []\n[[set]]\nname = "a"\npath = "~/a"\n', "sets"),
        ('repository = "r"\n[[set]]\nname = "a"\npath = "~/a"\nexlude = []\n', "exlude"),
        ('repository = "r"\n[[set]]\npath = "~/a"\n', "set 1: name"),
        ('repository = "r"\n[[set]]\nname = "a"\n', "set 1 (a): path"),
        ('repository = "r"\n[[set]\n', "line 2"),
    ],
)
def test_a_bad_file_is_refused(text: str, names: str, user_home: Path, home: Path) -> None:
    message = refused(text, user_home, home)
    assert message.startswith("config.toml")
    assert names in message


def test_one_bad_set_refuses_the_whole_list(user_home: Path, home: Path) -> None:
    text = config('[[set]]\nname = "good"\npath = "~/a"\n[[set]]\nname = "Bad"\npath = "~/b"\n')
    assert refused(text, user_home, home).startswith("config.toml: set 2")


# --- load ---


def test_load_reads_the_file_in_the_folder(home: Path, user_home: Path) -> None:
    home.mkdir(parents=True)
    (home / "config.toml").write_bytes(DESIGN_EXAMPLE.encode("utf-8"))
    assert load(home, user_home=user_home) == parse(DESIGN_EXAMPLE, user_home=user_home, home=home)


def test_load_accepts_a_byte_order_mark_and_crlf(home: Path, user_home: Path) -> None:
    home.mkdir(parents=True)
    text = DESIGN_EXAMPLE.replace("\n", "\r\n")
    (home / "config.toml").write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))
    assert load(home, user_home=user_home) == parse(DESIGN_EXAMPLE, user_home=user_home, home=home)


def test_load_without_a_file_says_to_run_init(home: Path, user_home: Path) -> None:
    with pytest.raises(ConfigError, match="sysbackup init") as caught:
        load(home, user_home=user_home)
    assert str(home / "config.toml") in str(caught.value)


def test_load_of_a_folder_is_a_config_error(home: Path, user_home: Path) -> None:
    (home / "config.toml").mkdir(parents=True)
    with pytest.raises(ConfigError) as caught:
        load(home, user_home=user_home)
    assert str(home / "config.toml") in str(caught.value)


def test_load_of_invalid_utf8_is_a_config_error(home: Path, user_home: Path) -> None:
    home.mkdir(parents=True)
    (home / "config.toml").write_bytes(b'repository = "\xff"\n')
    with pytest.raises(ConfigError, match="UTF-8") as caught:
        load(home, user_home=user_home)
    assert str(home / "config.toml") in str(caught.value)


# --- the sysbackup folder ---


def test_default_home_is_under_the_user_home(user_home: Path) -> None:
    assert default_home({}, user_home) == user_home / ".sysbackup"
    assert default_home({"SYSBACKUP_HOME": ""}, user_home) == user_home / ".sysbackup"


def test_default_home_follows_the_env_var(tmp_path: Path, user_home: Path) -> None:
    assert default_home({"SYSBACKUP_HOME": str(tmp_path / "sb")}, user_home) == tmp_path / "sb"
    assert default_home({"SYSBACKUP_HOME": "~/x"}, user_home) == user_home / "x"
    assert default_home({"SYSBACKUP_HOME": "~"}, user_home) == user_home


@pytest.mark.parametrize("value", ["relative/x", "~other/x"])
def test_a_relative_env_var_is_refused(value: str, user_home: Path) -> None:
    with pytest.raises(ConfigError, match="SYSBACKUP_HOME"):
        default_home({"SYSBACKUP_HOME": value}, user_home)
