"""Clean-install check, run inside the container by `run.sh`: memjoin's commands exactly as the
plugin's `hooks.json` and `.mcp.json` name them, as a normal user with the default data dir."""

import importlib.metadata as md
import importlib.util
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from pathlib import Path
from typing import Any

src = Path(sys.argv[1])
plugin = src / "plugin"
home = Path.home() / ".personal-memory"
hooks = json.loads((plugin / "hooks" / "hooks.json").read_text(encoding="utf-8"))["hooks"]
servers = json.loads((plugin / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"]
failures: list[str] = []


def check(name: str, ok: bool, detail: object = "") -> None:
    print(
        ("ok   " if ok else "FAIL ") + name + (f"  [{detail}]" if detail != "" else ""), flush=True
    )
    if not ok:
        failures.append(name)


def entry(event: str) -> list[str]:
    hook = hooks[event][0]["hooks"][0]
    assert hook["type"] == "command"
    return [hook["command"], *hook.get("args", [])]


transcript = Path.home() / "claude-transcripts" / "s1.jsonl"
transcript.parent.mkdir()
transcript.write_text(
    json.dumps({"type": "user", "message": {"content": "hi <private>hidden-word</private>"}})
    + "\n",
    encoding="utf-8",
)


def fire(event: str, session: str = "s1", **extra: Any) -> subprocess.CompletedProcess[bytes]:
    body = {
        "session_id": session,
        "transcript_path": str(transcript),
        "cwd": "/home/tester/plot-app",
        "hook_event_name": event,
        **extra,
    }
    return subprocess.run(
        entry(event), input=json.dumps(body).encode(), capture_output=True, timeout=30
    )


def context(result: subprocess.CompletedProcess[bytes]) -> str:
    return str(json.loads(result.stdout)["hookSpecificOutput"]["additionalContext"])


print("--- installed", flush=True)
names = {entry(e)[0] for e in hooks} | {s["command"] for s in servers.values()} | {"memjoin"}
for name in sorted(names):
    check(f"on PATH: {name}", shutil.which(name) is not None, shutil.which(name) or "")
locked = {p["name"]: p["version"] for p in tomllib.loads((src / "uv.lock").read_text())["package"]}
installed = {d.metadata["Name"].lower().replace("_", "-"): d.version for d in md.distributions()}
differ = {n: (v, locked.get(n)) for n, v in sorted(installed.items()) if locked.get(n) != v}
print(f"note: {len(differ)} of {len(installed)} installed packages differ from uv.lock", differ)
check("eval harness not installed", importlib.util.find_spec("memjoin.evaluation") is None)

print("--- before init", flush=True)
first = fire("SessionStart", source="startup")
check("SessionStart exit 0", first.returncode == 0, first.stderr.decode()[:200])
check("first-run line", "memjoin init" in context(first), context(first))
notice = str(json.loads(first.stdout).get("systemMessage", ""))
check("first-run notice for the user", "memjoin init" in notice, notice)
for event in ("UserPromptSubmit", "Stop", "PreCompact", "SessionEnd"):
    result = fire(event, prompt="hello", reason="other")
    check(f"{event} silent, exit 0", result.returncode == 0 and result.stdout == b"")
check("no data dir before init", not home.exists())

print("--- init", flush=True)
init = subprocess.run(["memjoin", "init"], capture_output=True, text=True, timeout=120)
print(init.stdout + init.stderr, flush=True)
check("memjoin init", init.returncode == 0 and (home / "memory.db").is_file())

print("--- session", flush=True)
start = fire("SessionStart", source="startup", model="example-model")
check("SessionStart exit 0", start.returncode == 0, start.stderr.decode()[:200])
check("card", context(start).startswith("memjoin · about the user"), context(start)[:120])
prompt = fire("UserPromptSubmit", prompt="how are the plots coming along")
check("UserPromptSubmit exit 0", prompt.returncode == 0, prompt.stderr.decode()[:200])


class Mcp:
    def __init__(self, command: list[str], session: str) -> None:
        env = {**os.environ, "CLAUDE_CODE_SESSION_ID": session}
        self.proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            text=True,
            encoding="utf-8",
        )
        self.timer = threading.Timer(60, self.proc.kill)
        self.timer.start()
        self.next = 0

    def send(self, method: str, params: dict[str, Any], *, reply: bool = True) -> Any:
        message: dict[str, Any] = {"jsonrpc": "2.0", "method": method, "params": params}
        if reply:
            self.next += 1
            message["id"] = self.next
        assert self.proc.stdin is not None
        assert self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()
        while reply:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(
                    "server closed: " + (self.proc.stderr.read()[:400] if self.proc.stderr else "")
                )
            answer = json.loads(line)
            if answer.get("id") == self.next:
                return answer
        return None

    def close(self) -> int:
        assert self.proc.stdin is not None
        self.proc.stdin.close()
        code = self.proc.wait(timeout=20)
        self.timer.cancel()
        return code


print("--- mcp", flush=True)
server = next(iter(servers.values()))
client = Mcp([server["command"], *server.get("args", [])], "s1")
hello = client.send(
    "initialize",
    {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "install-check", "version": "1"},
    },
)
check("initialize", "result" in hello, hello.get("result", hello).get("serverInfo", hello))
check("instructions sent", bool(hello.get("result", {}).get("instructions")))
client.send("notifications/initialized", {}, reply=False)
listed = client.send("tools/list", {})
tools = sorted(t["name"] for t in listed["result"]["tools"])
check("tools", {"recall", "remember", "fix", "get_learner_context"} <= set(tools), tools)
stored = client.send(
    "tools/call",
    {
        "name": "remember",
        "arguments": {"text": "prefers bullet lists over prose", "category": "preference"},
    },
)
check(
    "remember",
    stored["result"].get("isError") is not True,
    stored["result"]["content"][0]["text"][:200],
)
found = client.send("tools/call", {"name": "recall", "arguments": {"query": "bullet lists"}})
text = found["result"]["content"][0]["text"]
check("recall finds it", "bullet lists" in text, text[:200])
check("mcp server exits on close", client.close() == 0)

print("--- guard", flush=True)
guard = entry("PreToolUse")
agent = guard[1]


def guarded(body: dict[str, Any]) -> int:
    return subprocess.run(
        guard, input=json.dumps(body).encode(), capture_output=True, timeout=30
    ).returncode


check(
    "main session passes",
    guarded({"tool_name": "Bash", "tool_input": {"command": "ls"}}) == 0,
)
check(
    "consolidator: allowed command",
    guarded(
        {
            "agent_type": agent,
            "tool_name": "Bash",
            "tool_input": {"command": "memjoin consolidate next"},
        }
    )
    == 0,
)
check(
    "consolidator: other command blocked",
    guarded({"agent_type": agent, "tool_name": "Bash", "tool_input": {"command": "ls"}}) == 2,
)

print("--- end of session", flush=True)
stop = fire("Stop", last_assistant_message="done")
check("Stop exit 0", stop.returncode == 0, stop.stderr.decode()[:200])
compact = fire("PreCompact", trigger="auto")
check("PreCompact exit 0", compact.returncode == 0, compact.stderr.decode()[:200])
end = fire("SessionEnd", reason="other")
check("SessionEnd exit 0", end.returncode == 0, end.stderr.decode()[:200])

copies: list[Path] = []
for _ in range(60):
    copies = [p for p in (home / "transcripts").rglob("*") if p.is_file()]
    if copies:
        break
    time.sleep(0.5)
check("detached job copied the transcript", bool(copies), [p.name for p in copies])
if copies:
    body = copies[0].read_text(encoding="utf-8")
    check("private text redacted in the copy", "hidden-word" not in body)

conn = sqlite3.connect(home / "memory.db")
kinds = [r[0] for r in conn.execute("SELECT kind FROM time_events ORDER BY id")]
check("session events", kinds[:1] == ["start"] and "end" in kinds, kinds)
rows = list(conn.execute("SELECT ext_id, model FROM sessions"))
check("one session row", rows == [("s1", "example-model")], rows)
conn.close()

print("--- next session", flush=True)
again = fire("SessionStart", "s2", source="startup")
check("fact on the next card", "bullet lists" in context(again), context(again)[:400])
fire("SessionEnd", "s2", reason="other")
time.sleep(2)

print("--- doctor", flush=True)
doctor = subprocess.run(["memjoin", "doctor"], capture_output=True, text=True, timeout=120)
print(doctor.stdout + doctor.stderr, flush=True)
check("doctor exit 0", doctor.returncode == 0, doctor.returncode)
errors = home / "logs" / "hook-errors.log"
check("no hook errors", not errors.exists(), errors.read_text() if errors.exists() else "")
check("data dir is private", home.stat().st_mode & 0o777 == 0o700, oct(home.stat().st_mode & 0o777))

print("--- timer", flush=True)
# A container has no login and no user systemd: `claude` and `systemctl` are stand-ins, the unit
# files and the service's command line are the real ones.
FAKE_CLAUDE = """#!PYTHON
import json, re, sys
text = sys.stdin.read()
run = re.search(r"batch (r[0-9]+)", text)[1]
sessions = re.findall(r"^## (s[0-9]+)", text, re.M)
print(json.dumps({
    "is_error": False,
    "subtype": "success",
    "usage": {"input_tokens": 1, "output_tokens": 1},
    "structured_output": {
        "run": run,
        "changes": [{"op": "summary", "session": s, "text": "checked"} for s in sessions],
    },
}))
""".replace("PYTHON", sys.executable)
stand_ins = Path(tempfile.mkdtemp(prefix="stand-ins"))
for name, body in (("claude", FAKE_CLAUDE), ("systemctl", "#!/bin/sh\nexit 0\n")):
    (stand_ins / name).write_text(body, encoding="utf-8")
    (stand_ins / name).chmod(0o755)
config = stand_ins / "config"
with_stand_ins = {
    **os.environ,
    "PATH": f"{stand_ins}:{os.environ['PATH']}",
    "XDG_CONFIG_HOME": str(config),
}
install = subprocess.run(
    ["memjoin", "timer", "install"],
    capture_output=True,
    text=True,
    timeout=60,
    env=with_stand_ins,
)
check("timer install exit 0", install.returncode == 0, install.stderr[:300])
units = config / "systemd" / "user"
service_file, timer_file = (
    units / "memjoin-consolidate.service",
    units / "memjoin-consolidate.timer",
)
check("unit files written", service_file.is_file() and timer_file.is_file())
verify = subprocess.run(
    ["systemd-analyze", "verify", "--man=no", str(service_file), str(timer_file)],
    capture_output=True,
    text=True,
    timeout=60,
    env=with_stand_ins,
)
check("systemd accepts the units", verify.returncode == 0, (verify.stdout + verify.stderr)[:600])
unit_text = service_file.read_text(encoding="utf-8")
exec_start = re.search(r'^ExecStart="([^"]+)" (.*)$', unit_text, re.M)
unit_path = re.search(r'^Environment="PATH=([^"]+)"$', unit_text, re.M)
check("service has a command and a PATH", exec_start is not None and unit_path is not None)
if exec_start is not None and unit_path is not None:
    entries = [
        {
            "type": "user",
            "promptSource": "typed",
            "origin": {"kind": "human"},
            "message": {"content": "I study biology."},
        },
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "Noted."}]}},
    ]
    (home / "transcripts" / "timer-check.jsonl").write_text(
        "".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8"
    )
    instant = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    conn = sqlite3.connect(home / "memory.db")
    with conn:
        conn.execute(
            "INSERT INTO sessions (uuid, ext_id, client, cwd, started_at, ended_at, end_reason, "
            "copied_at, status) VALUES (?, 'timer-check', 'claude-code', '/home/example/app', "
            "?, ?, 'other', ?, 'pending')",
            ("01a1c14e-0000-7000-8000-000000000001", instant, instant, instant),
        )
    conn.close()
    timed = subprocess.run(
        [exec_start[1], *exec_start[2].split()],
        capture_output=True,
        text=True,
        timeout=120,
        cwd="/",
        env={"PATH": unit_path[1], "HOME": str(Path.home())},  # all a user service starts with
    )
    check("the service's command runs", timed.returncode == 0, (timed.stdout + timed.stderr)[:400])
    check("it consolidated a batch", "round 1" in timed.stdout, timed.stdout[:200])
    log = home / "logs" / "auto-runs.log"
    check("the run was logged", log.is_file() and " ok " in log.read_text(encoding="utf-8"))
remove = subprocess.run(
    ["memjoin", "timer", "remove"], capture_output=True, text=True, timeout=60, env=with_stand_ins
)
check("timer remove", remove.returncode == 0 and "removed" in remove.stdout, remove.stdout)
check("unit files gone", not service_file.exists() and not timer_file.exists())

print("\nRESULT", "FAILED: " + ", ".join(failures) if failures else "all ok", flush=True)
sys.exit(1 if failures else 0)
