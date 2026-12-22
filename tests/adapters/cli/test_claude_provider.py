"""The `claude -p` provider: the safety flags, and what each kind of answer means."""

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from memjoin.adapters.cli.claude_provider import SCHEMA, ClaudeProvider
from memjoin.core.auto import ProviderFailed, Usage

SID = "018f0000-0000-7000-8000-000000000001"
USAGE_JSON: dict[str, Any] = {
    "input_tokens": 2,
    "cache_creation_input_tokens": 1302,
    "cache_read_input_tokens": 7,
    "output_tokens": 75,
}
LIST = {"run": "r7", "changes": []}


def answer(**fields: Any) -> dict[str, Any]:
    return {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "usage": USAGE_JSON,
        "total_cost_usd": 0.0003,
        "modelUsage": {"claude-sonnet-test": {"inputTokens": 2}},
        "structured_output": LIST,
        "result": "text",
        "session_id": SID,
    } | fields


class Runner:
    def __init__(
        self,
        stdout: bytes | dict[str, Any] = b"",
        code: int = 0,
        stderr: bytes = b"",
        raises: Exception | None = None,
    ) -> None:
        self.stdout = stdout if isinstance(stdout, bytes) else json.dumps(stdout).encode()
        self.code, self.stderr, self.raises = code, stderr, raises
        self.argv: list[str] = []
        self.kwargs: dict[str, Any] = {}
        self.prompt_existed = False

    def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        self.argv, self.kwargs = argv, kwargs
        self.prompt_existed = Path(argv[argv.index("--system-prompt-file") + 1]).is_file()
        if self.raises is not None:
            raise self.raises
        return subprocess.CompletedProcess(argv, self.code, self.stdout, self.stderr)


def provider(run: Runner, cwd: Path = Path("/data")) -> ClaudeProvider:
    return ClaudeProvider(lambda name: f"/bin/{name}", run, cwd)


def failure(run: Runner) -> ProviderFailed:
    with pytest.raises(ProviderFailed) as caught:
        provider(run).propose("batch", SID)
    return caught.value


def value_of(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def test_the_run_is_cut_off_from_hooks_tools_and_session_files() -> None:
    run = Runner(answer())
    provider(run).propose("batch", SID)
    argv = run.argv
    assert argv[0] == "/bin/claude"
    for flag in (
        "-p",
        "--safe-mode",
        "--strict-mcp-config",
        "--no-session-persistence",
        "--disable-slash-commands",
    ):
        assert flag in argv
    assert value_of(argv, "--tools") == ""
    assert json.loads(value_of(argv, "--settings")) == {"disableAllHooks": True}
    assert value_of(argv, "--session-id") == SID
    assert value_of(argv, "--model") == "sonnet"
    assert value_of(argv, "--effort") == "high"  # set here: a model's own default moves
    assert value_of(argv, "--output-format") == "json"
    assert json.loads(value_of(argv, "--json-schema")) == SCHEMA
    assert run.prompt_existed


def test_it_never_asks_for_an_api_key() -> None:
    run = Runner(answer())
    provider(run).propose("batch", SID)
    assert "--bare" not in run.argv


def test_the_batch_goes_only_on_stdin_as_utf8() -> None:
    run = Runner(answer())
    provider(run, Path("/data/home")).propose("batch æøå · r7", SID)
    assert run.kwargs["input"] == "batch æøå · r7".encode()
    assert not any("æøå" in arg for arg in run.argv)
    assert run.kwargs["cwd"] == Path("/data/home")
    assert run.kwargs["timeout"] < 3600  # inside the lease


def test_the_schema_leaves_the_rules_to_apply() -> None:
    assert SCHEMA["required"] == ["run", "changes"]
    assert "additionalProperties" not in SCHEMA
    assert SCHEMA["properties"]["changes"] == {"type": "array", "items": {"type": "object"}}


def test_a_good_answer() -> None:
    proposal = provider(Runner(answer(structured_output={"run": "r9", "changes": [{"a": "æ"}]})))
    result = proposal.propose("batch", SID)
    assert json.loads(result.change_list) == {"run": "r9", "changes": [{"a": "æ"}]}
    assert result.usage == Usage(2, 1302, 7, 75, 0.0003, "claude-sonnet-test")


def test_odd_usage_numbers_read_as_nothing() -> None:
    odd = answer(usage={"input_tokens": "many", "output_tokens": True}, total_cost_usd="free")
    del odd["modelUsage"]
    assert provider(Runner(odd)).propose("batch", SID).usage == Usage()


def test_a_missing_command_runs_nothing_and_is_not_the_batchs_fault() -> None:
    run = Runner(answer())
    with pytest.raises(ProviderFailed) as caught:
        ClaudeProvider(lambda _name: None, run, Path("/d")).propose("batch", SID)
    assert caught.value.batch_fault is False
    assert "claude" in caught.value.message
    assert run.argv == []


def test_a_command_that_cannot_start_is_not_the_batchs_fault() -> None:
    assert failure(Runner(raises=PermissionError("no"))).batch_fault is False


def test_a_failing_process_is_not_the_batchs_fault() -> None:
    caught = failure(Runner(b"", code=1, stderr=b"line one\nline two " + b"x" * 400))
    assert caught.batch_fault is False
    assert "\n" not in caught.message
    assert len(caught.message) <= 200
    assert "line one line two" in caught.message


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param({"subtype": "success", "result": "Not logged in"}, id="login"),
        pytest.param({"subtype": "error_during_execution", "result": "limit"}, id="limit"),
        pytest.param({"subtype": "error_max_budget_usd", "result": "budget"}, id="budget"),
    ],
)
def test_an_error_result_about_the_service_is_not_the_batchs_fault(fields: dict[str, str]) -> None:
    caught = failure(Runner(answer(is_error=True, structured_output=None, **fields)))
    assert caught.batch_fault is False
    assert caught.message.endswith(fields["result"])
    assert caught.usage is not None


@pytest.mark.parametrize("subtype", ["error_max_structured_output_retries", "error_max_turns"])
def test_a_batch_that_gets_no_valid_answer_is_its_fault(subtype: str) -> None:
    caught = failure(Runner(answer(is_error=True, subtype=subtype, structured_output=None)))
    assert caught.batch_fault is True
    assert caught.usage == Usage(2, 1302, 7, 75, 0.0003, "claude-sonnet-test")


SCHEMA_STOP = "schema_enforcement_failed"  # the API's stop reason for an answer off the schema


@pytest.mark.parametrize("subtype", ["error_during_execution", "error_new_thing"])
def test_an_answer_off_the_schema_is_the_batchs_fault(subtype: str) -> None:
    fields = answer(is_error=True, subtype=subtype, stop_reason=SCHEMA_STOP, structured_output=None)
    caught = failure(Runner(fields))
    assert caught.batch_fault is True
    assert caught.usage == Usage(2, 1302, 7, 75, 0.0003, "claude-sonnet-test")


def test_an_answer_off_the_schema_from_a_failing_process_is_the_batchs_fault() -> None:
    fields = answer(stop_reason=SCHEMA_STOP, structured_output=None)
    del fields["is_error"]
    assert failure(Runner(fields, code=1)).batch_fault is True


@pytest.mark.parametrize("stop", ["end_turn", "tool_use", 7, None, [SCHEMA_STOP]])
def test_another_stop_reason_leaves_an_unknown_failure_as_it_was(stop: object) -> None:
    fields = answer(is_error=True, subtype="error_new_thing", stop_reason=stop)
    assert failure(Runner(fields)).batch_fault is False


def test_an_unknown_failure_without_a_stop_reason_is_not_the_batchs_fault() -> None:
    assert failure(Runner(answer(is_error=True, subtype="error_new_thing"))).batch_fault is False


def test_off_the_schema_without_an_error_gives_no_change_list() -> None:
    fields = answer(stop_reason=SCHEMA_STOP)
    del fields["structured_output"]
    caught = failure(Runner(fields))
    assert caught.batch_fault is True
    assert caught.message == "claude gave no change list"


def test_a_list_is_used_whatever_the_stop_reason() -> None:
    proposal = provider(Runner(answer(stop_reason=SCHEMA_STOP))).propose("batch", SID)
    assert json.loads(proposal.change_list) == LIST


def test_an_effort_variable_from_outside_does_not_decide(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLAUDE_CODE_EFFORT_LEVEL", "low")  # it would win over the flag
    monkeypatch.setenv("SOME_LOGIN_VARIABLE", "kept")
    run = Runner(answer())
    provider(run).propose("batch", SID)
    env = run.kwargs["env"]
    assert env["CLAUDE_CODE_EFFORT_LEVEL"] == "high"
    assert env["SOME_LOGIN_VARIABLE"] == "kept"
    assert env["PATH"] == os.environ["PATH"]


def test_a_timeout_says_so_and_is_the_batchs_fault() -> None:
    caught = failure(Runner(raises=subprocess.TimeoutExpired("claude", 1200)))
    assert caught.batch_fault is True
    assert "timed out" in caught.message


def test_no_structured_output_keeps_the_usage() -> None:
    fields = answer()
    del fields["structured_output"]
    caught = failure(Runner(fields))
    assert caught.batch_fault is True
    assert caught.usage is not None
    assert caught.usage.output_tokens == 75


@pytest.mark.parametrize("stdout", [b"", b"not json", b"[1, 2]", b"\xff\xfe"])
def test_garbage_on_a_clean_exit_is_the_batchs_fault(stdout: bytes) -> None:
    caught = failure(Runner(stdout))
    assert caught.batch_fault is True
    assert caught.usage is None
