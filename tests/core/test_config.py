from pathlib import Path

import pytest

from memjoin.core.config import Config, load_config, sends


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_missing_file_gives_defaults(tmp_path: Path) -> None:
    assert load_config(tmp_path / "config.toml") == (Config(None, 1500), [])


def test_values_are_read(tmp_path: Path) -> None:
    path = write(tmp_path, '[time]\nzone = "Europe/Berlin"\n[card]\nmax_tokens = 800\n')
    assert load_config(path) == (Config("Europe/Berlin", 800), [])


@pytest.mark.parametrize(
    "text",
    [
        '[time]\nzone = "Mars/Olympus"\n',
        "[time]\nzone = 3\n",
        "time = 1\n",
        "[card]\nmax_tokens = 0\n",
        "[card]\nmax_tokens = -5\n",
        "[card]\nmax_tokens = 2000\n",
        '[card]\nmax_tokens = "800"\n',
        "[card]\nmax_tokens = true\n",
        "card = [1]\n",
    ],
)
def test_bad_values_fall_back_with_a_problem(tmp_path: Path, text: str) -> None:
    config, problems = load_config(write(tmp_path, text))
    assert config == Config(None, 1500)
    assert config.exclude_known
    assert len(problems) == 1


# --- an unknown exclude list fails closed (wave 2, A6.2; owner, 2026-11-12) ---------------


@pytest.mark.parametrize(
    "text",
    [
        "not = [valid",
        '[consolidate]\nexclude = ["C:\\Users\\x"]\n',  # TOML reads `\U` as an escape
        '[consolidate]\nexclude = "/home/example/memjoin"\n',
        '[consolidate]\nexclude = ["/home/example/memjoin", 3]\n',
        '[consolidate]\nexclude = ["relative/folder"]\n',
        '[consolidate]\nexclude = [""]\n',
        "consolidate = 1\n",
    ],
)
def test_an_unreadable_file_or_exclude_list_is_unknown(tmp_path: Path, text: str) -> None:
    config, problems = load_config(write(tmp_path, text))
    assert not config.exclude_known
    assert config.exclude == ()
    assert len(problems) == 1


def test_non_utf8_bytes_and_a_folder_in_its_place_are_unknown(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_bytes(b"[consolidate]\nexclude = ['/K\xf8ge']\n")
    assert not load_config(path)[0].exclude_known
    path.unlink()
    path.mkdir()
    assert not load_config(path)[0].exclude_known


@pytest.mark.parametrize(
    "text", ["", "[consolidate]\n", "[consolidate]\nexclude = []\n", '[time]\nzone = "Mars/X"\n']
)
def test_an_empty_or_absent_exclude_list_is_known(tmp_path: Path, text: str) -> None:
    assert load_config(write(tmp_path, text))[0].exclude_known
    assert load_config(tmp_path / "missing.toml")[0].exclude_known


def test_a_bad_exclude_keeps_the_other_settings(tmp_path: Path) -> None:
    text = '[time]\nzone = "Europe/Berlin"\n[consolidate]\nexclude = ["relative"]\n'
    config, _ = load_config(write(tmp_path, text))
    assert (config.zone, config.exclude_known) == ("Europe/Berlin", False)


def test_a_good_exclude_beside_a_bad_zone_stays_known(tmp_path: Path) -> None:
    text = '[time]\nzone = "Mars/X"\n[consolidate]\nexclude = ["/x"]\n'
    config, _ = load_config(write(tmp_path, text))
    assert (config.exclude, config.exclude_known) == (("/x",), True)


def test_unreadable_problems_never_echo_the_file(tmp_path: Path) -> None:
    _, problems = load_config(
        write(tmp_path, '[consolidate]\nexclude = ["C:\\Users\\secretname"]\n')
    )
    assert "secretname" not in " ".join(problems)


def test_problems_never_echo_values(tmp_path: Path) -> None:
    _, problems = load_config(write(tmp_path, '[time]\nzone = "secret-zone-name"\n'))
    assert "secret-zone-name" not in " ".join(problems)


# --- unknown settings (wave 2, A6.13) ---


@pytest.mark.parametrize(
    ("text", "note"),
    [
        ('[card]\nmax_tokens = 800\ncolour = "x"\n', "unknown setting card.colour"),
        ("foo = 1\n", "unknown setting foo"),
        ("[weather]\nsunny = true\n", "unknown setting weather"),
        ('[card]\n"a b" = 1\n', "unknown setting (a key with odd characters)"),
        ("[card.sub]\nx = 1\n", "unknown setting card.sub"),
    ],
)
def test_an_unknown_setting_is_named_and_changes_nothing_else(
    tmp_path: Path, text: str, note: str
) -> None:
    config, problems = load_config(write(tmp_path, text))
    assert problems == [note]
    assert config.exclude_known
    assert config.card_max_tokens == (800 if "max_tokens" in text else 1500)


@pytest.mark.parametrize(
    ("text", "note"),
    [
        ("[consolidate]\nexcludes = ['/w/x']\n", "unknown setting consolidate.excludes"),
        (
            "[consolidate]\nexclude = []\nfolders = ['/w/x']\n",
            "unknown setting consolidate.folders",
        ),
        ("exclude = ['/w/x']\n", "unknown setting exclude"),
        ("[card]\nexclude = ['/w/x']\n", "unknown setting card.exclude"),
        ("[weather]\nEXCLUDE_dirs = ['/w/x']\n", "unknown setting weather"),
        ("[excludes]\nfolders = ['/w/x']\n", "unknown setting excludes"),
        ("[consolidate.sub]\nx = 1\n", "unknown setting consolidate.sub"),
        ('[card]\n"my exclude" = 1\n', "unknown setting (a key with odd characters)"),
    ],
)
def test_a_misplaced_exclude_list_pauses_consolidation(
    tmp_path: Path, text: str, note: str
) -> None:
    """The user thinks the folders are excluded: the A6.2 leak, so it fails closed too."""
    config, problems = load_config(write(tmp_path, text))
    assert note in problems
    assert not config.exclude_known


def test_unknown_settings_are_sorted_one_note_each_and_capped(tmp_path: Path) -> None:
    text = "".join(f"k{n:02} = 1\n" for n in range(9, -1, -1))
    _, problems = load_config(write(tmp_path, text))
    assert problems == [f"unknown setting k0{n}" for n in range(5)] + ["+5 more unknown settings"]


def test_an_unknown_setting_never_echoes_its_value(tmp_path: Path) -> None:
    text = '[card]\ncolour = "secret-value-1"\n[weather.deep]\nkey = "secret-value-2"\n'
    _, problems = load_config(write(tmp_path, text))
    assert "secret-value" not in " ".join(problems)
    assert problems == ["unknown setting card.colour", "unknown setting weather"]


def test_a_known_key_of_the_wrong_type_is_no_unknown_setting(tmp_path: Path) -> None:
    _, problems = load_config(write(tmp_path, '[card]\nmax_tokens = "800"\n'))
    assert problems == ["card.max_tokens must be a whole number from 100 to 1500"]


def test_the_exclude_list_is_read(tmp_path: Path) -> None:
    text = "[consolidate]\nexclude = ['/home/example/memjoin', 'C:/work']\n"
    config, problems = load_config(write(tmp_path, text))
    assert (config.exclude, problems) == (("/home/example/memjoin", "C:/work"), [])


def test_a_file_saved_with_a_bom_is_read(tmp_path: Path) -> None:
    """Wave 2, A6.2: PowerShell 5.1 and Notepad write a UTF-8 BOM; the file was unreadable,
    so every setting, the excluded folders included, fell back to the default."""
    path = tmp_path / "config.toml"
    path.write_bytes(b'\xef\xbb\xbf[consolidate]\nexclude = ["/x"]\n')
    config, problems = load_config(path)
    assert (config.exclude, problems) == (("/x",), [])


def test_the_exclude_list_defaults_to_empty(tmp_path: Path) -> None:
    assert load_config(write(tmp_path, "[consolidate]\n"))[0].exclude == ()


def test_search_languages_default_to_english(tmp_path: Path) -> None:
    assert load_config(tmp_path / "config.toml")[0].languages == ("en",)


@pytest.mark.parametrize(
    ("value", "expected"),
    [('["en", "da"]', ("en", "da")), ('["da"]', ("da",)), ('["en", "en"]', ("en",))],
)
def test_search_languages_are_read(tmp_path: Path, value: str, expected: tuple[str, ...]) -> None:
    config, problems = load_config(write(tmp_path, f"[search]\nlanguages = {value}\n"))
    assert (config.languages, problems) == (expected, [])


@pytest.mark.parametrize(
    "value", ['["xx"]', '["en", "xx"]', '["EN"]', '["en", 1]', '"en"', "[]", "3"]
)
def test_bad_search_languages_fall_back_with_one_problem(tmp_path: Path, value: str) -> None:
    config, problems = load_config(write(tmp_path, f"[search]\nlanguages = {value}\n"))
    assert config.languages == ("en",)
    assert len(problems) == 1
    assert "xx" not in problems[0]


@pytest.mark.parametrize("error", [IsADirectoryError, PermissionError])
def test_a_zone_lookup_os_error_is_a_problem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[OSError]
) -> None:
    def broken(name: str) -> None:
        raise error(name)

    monkeypatch.setattr("memjoin.core.clock.ZoneInfo", broken)
    config, problems = load_config(write(tmp_path, '[time]\nzone = "America"\n'))
    assert config == Config(None, 1500)
    assert problems == ["time.zone is not a known zone"]


@pytest.mark.parametrize("host", ["srv-memjoin", "assistant@10.0.0.1", "a"])
def test_a_server_is_named(tmp_path: Path, host: str) -> None:
    config, problems = load_config(write(tmp_path, f'[server]\nhost = "{host}"\n'))
    assert (config.sends, config.server, problems) == (True, host, [])


@pytest.mark.parametrize(
    "text",
    [
        "[server]",
        'server = "x"',
        "[server]\nhost = 3",
        '[server]\nhost = "-oX=y"',
        '[server]\nhost = "a b"',
        '[server]\nhost = ""',
    ],
)
def test_a_bad_server_still_means_there_is_one(tmp_path: Path, text: str) -> None:
    """What this PC sees must not go to the old database beside it."""
    config, problems = load_config(write(tmp_path, text + "\n"))
    assert (config.sends, config.server) == (True, None)
    assert "server.host must be a name from ~/.ssh/config" in problems


def test_a_config_that_cant_be_read_leaves_it_to_the_outbox(tmp_path: Path) -> None:
    config, _ = load_config(write(tmp_path, "[server"))
    assert not sends(tmp_path, config)
    (tmp_path / "outbox.db").touch()
    assert sends(tmp_path, config)
    assert not sends(tmp_path, load_config(write(tmp_path, ""))[0])


# --- the estimate correction switch (D-048) ---


def test_estimates_are_corrected_by_default(tmp_path: Path) -> None:
    assert load_config(tmp_path / "config.toml") == (Config(), [])
    assert Config().correct
    assert load_config(write(tmp_path, '[time]\nzone = "Europe/Berlin"\n'))[0].correct


@pytest.mark.parametrize(("value", "expected"), [("false", False), ("true", True)])
def test_the_switch_is_read(tmp_path: Path, value: str, expected: bool) -> None:
    config, problems = load_config(write(tmp_path, f"[estimates]\ncorrect = {value}\n"))
    assert (config.correct, problems) == (expected, [])


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ('[estimates]\ncorrect = "no"\n', "estimates.correct must be true or false"),
        ('[estimates]\ncorrect = "false"\n', "estimates.correct must be true or false"),
        ("[estimates]\ncorrect = 0\n", "estimates.correct must be true or false"),
        ("[estimates]\ncorrect = 1\n", "estimates.correct must be true or false"),
        ("[estimates]\ncorrect = []\n", "estimates.correct must be true or false"),
        ("estimates = 1\n", "[estimates] is not a table"),
    ],
)
def test_a_bad_switch_stays_on_with_a_problem(tmp_path: Path, text: str, problem: str) -> None:
    config, problems = load_config(write(tmp_path, text))
    assert config.correct
    assert problems == [problem]


def test_an_unreadable_file_keeps_the_correction_on(tmp_path: Path) -> None:
    config, problems = load_config(write(tmp_path, "[estimates]\ncorrect = false\nbroken\n"))
    assert config.correct
    assert problems


def test_an_unknown_key_in_estimates_is_named(tmp_path: Path) -> None:
    config, problems = load_config(write(tmp_path, "[estimates]\ncorrect = false\nfoo = 1\n"))
    assert not config.correct
    assert len(problems) == 1
    assert "estimates.foo" in problems[0]


# --- how records reach Claude: the push or its own look-up (decisions, 2026-12-20, item 10) ---

BAD_DELIVERY = 'memory.delivery must be "push" or "lookup"'


def test_claude_looks_records_up_by_default(tmp_path: Path) -> None:
    """Since 0.3.2 (owner, 2026-12-22)."""
    assert Config().lookup
    assert load_config(tmp_path / "config.toml") == (Config(), [])  # no file
    for text in ("", "[memory]\n", "[card]\nmax_tokens = 1500\n"):
        assert load_config(write(tmp_path, text)) == (Config(), []), text


@pytest.mark.parametrize(
    "text",
    ['delivery = "push"\n', '[memory]\ndelivry = "push"\n', '[memroy]\ndelivery = "push"\n'],
)
def test_a_misspelled_push_is_the_default_with_a_note(tmp_path: Path, text: str) -> None:
    config, problems = load_config(write(tmp_path, text))
    assert config.lookup
    assert len(problems) == 1


@pytest.mark.parametrize(("value", "expected"), [("push", False), ("lookup", True)])
def test_the_delivery_is_read(tmp_path: Path, value: str, expected: bool) -> None:
    config, problems = load_config(write(tmp_path, f'[memory]\ndelivery = "{value}"\n'))
    assert (config.lookup, problems) == (expected, [])


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ('[memory]\ndelivery = "Lookup"\n', BAD_DELIVERY),
        ('[memory]\ndelivery = "look-up"\n', BAD_DELIVERY),
        ('[memory]\ndelivery = "lookup "\n', BAD_DELIVERY),
        ('[memory]\ndelivery = ""\n', BAD_DELIVERY),
        ("[memory]\ndelivery = true\n", BAD_DELIVERY),
        ("[memory]\ndelivery = 1\n", BAD_DELIVERY),
        ('[memory]\ndelivery = ["lookup"]\n', BAD_DELIVERY),
        ('[memory]\ndelivery = "Push"\n', BAD_DELIVERY),
        ('memory = "push"\n', "[memory] is not a table"),
    ],
)
def test_a_bad_delivery_gives_the_default_with_a_problem(
    tmp_path: Path, text: str, problem: str
) -> None:
    config, problems = load_config(write(tmp_path, text))
    assert config.lookup
    assert problems == [problem]


def test_an_unreadable_file_keeps_the_push(tmp_path: Path) -> None:
    config, problems = load_config(write(tmp_path, '[memory]\ndelivery = "lookup"\nbroken\n'))
    assert not config.lookup
    assert problems


def test_the_delivery_leaves_the_other_settings_alone(tmp_path: Path) -> None:
    text = '[memory]\ndelivery = "lookup"\nfoo = 1\n[estimates]\ncorrect = false\n'
    config, problems = load_config(write(tmp_path, text))
    assert (config.lookup, config.correct, config.exclude_known) == (True, False, True)
    assert problems == ["unknown setting memory.foo"]


# --- documents Claude reads (plan 0017, 9.7) ---

BAD_DOCUMENTS = 'memory.documents must be "off", "titles" or "text"'


def test_documents_are_off_by_default(tmp_path: Path) -> None:
    assert Config().documents == "off"
    assert load_config(tmp_path / "config.toml")[0].documents == "off"
    assert load_config(write(tmp_path, "[memory]\n"))[0].documents == "off"


@pytest.mark.parametrize("value", ["off", "titles", "text"])
def test_the_documents_setting_is_read(tmp_path: Path, value: str) -> None:
    text = f'[memory]\ndelivery = "lookup"\ndocuments = "{value}"\n'
    config, problems = load_config(write(tmp_path, text))
    assert (config.lookup, config.documents, problems) == (True, value, [])


@pytest.mark.parametrize("value", ["true", '"Text"', "1", '["text"]', '"text "', '""'])
def test_a_bad_documents_setting_is_off_with_a_problem(tmp_path: Path, value: str) -> None:
    text = f'[memory]\ndelivery = "lookup"\ndocuments = {value}\n'
    config, problems = load_config(write(tmp_path, text))
    assert (config.lookup, config.documents) == (True, "off")
    assert problems == [BAD_DOCUMENTS]


def test_an_unreadable_file_reads_no_documents(tmp_path: Path) -> None:
    config, problems = load_config(write(tmp_path, '[memory]\ndocuments = "text"\nbroken\n'))
    assert config.documents == "off"
    assert problems
