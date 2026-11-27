"""Stub omp for the trial isolation tests: `--version`, `config path` (the agent folder omp would use) and
`config list --json` (the agent folder's config.yml, flattened to omp's dotted keys). STUB_OMP_PATH, when set, is the
folder `config path` reports instead (omp reading another folder than the trial's).

Goal mode (`--goal`, a trial's session, ticket 22): one chat request to the model models.yml names (the trial's proxy),
`hello.txt` written in `--cwd`, its arguments and the reply kept as the session log in `--session-dir`, then it exits.
STUB_OMP_HOLD, when set, waits that many seconds before it exits (a trial to cancel);
STUB_OMP_REACH, a comma list of URLs (PROXY: the request proxy), is fetched with urllib (the proxy variables apply)
and the outcome of each kept as `reach.json` in the session folder; STUB_OMP_EXIT is its exit code (default 0;
another: a crashed omp).

TUI mode (ticket 28), `STUB_OMP_TUI=1` for a `--goal` session, and always for a session started with a first message
(no `--goal`, a `--session-dir`): the stub plays omp's TUI as ticket 40 found it. It sends one chat request to the
trial's proxy, acts on the message, writes entries to its own `*.jsonl` in `--session-dir` (a `session` entry with its
argv, user, assistant and tool messages, `goal-completed` for a goal), then SITS SILENT at its prompt until it reads
`/exit`, when it appends `session_exit` and exits 0. The message decides the work: "PLAN SESSION" writes
docs/DESIGN.md and docs/TASKS.md with the open tasks of STUB_TUI_TASKS (comma list); "Your task is T07" marks that
task done in docs/TASKS.md and writes `done-T07.txt`; any other message (a review) writes nothing. Every session that
did work commits it itself when STUB_TUI_COMMIT=1 (else the harness's leftovers commit finds it). STUB_TUI_IDLE, a
comma list of task ids, leaves those sessions without any change. STUB_TUI_WORK is seconds of work (dots printed)
before the end entries; STUB_TUI_TURNS is the number of tool-call turns written first (0.3 s apart); STUB_TUI_HANG
never writes an end entry; STUB_TUI_DEAF ignores `/exit`."""

import http.client
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import yaml


def flat(data, prefix=""):
    out = {}
    for key, value in data.items():
        if isinstance(value, dict) and key != "modelRoles":
            out.update(flat(value, f"{prefix}{key}."))
        else:
            out[prefix + key] = {"value": value, "type": "any", "description": ""}
    return out


def tui(args, goal):
    """omp's TUI, played: see the docstring."""
    opt = {args[i]: args[i + 1] for i in range(len(args) - 1) if args[i].startswith("--")}
    message = goal if goal is not None else args[-1]
    cwd = Path(opt["--cwd"])
    sessions = Path(opt["--session-dir"])
    sessions.mkdir(parents=True, exist_ok=True)
    out = sessions / f"{time.strftime('%H%M%S')}-{os.getpid()}.jsonl"

    def put(entry):
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def say(role, stop=None, text="x"):
        content = [{"type": "text", "text": text}]
        put({"type": "message", "message": {"role": role, "stopReason": stop, "content": content}})

    put({"type": "session", "argv": args, "env": {"PI_EDIT_VARIANT": os.environ.get("PI_EDIT_VARIANT")}})
    say("user", text=message)
    provider, model = opt["--model"].split("/", 1)
    base = yaml.safe_load((agent / "models.yml").read_text(encoding="utf-8"))["providers"][provider]["baseUrl"]
    url = urllib.parse.urlsplit(base)
    conn = http.client.HTTPConnection(url.hostname, url.port, timeout=30)
    body = {"model": model, "messages": [{"role": "user", "content": message}]}
    conn.request("POST", url.path + "/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    conn.getresponse().read()
    for _ in range(int(os.environ.get("STUB_TUI_TURNS") or 0)):
        say("assistant", "toolUse")
        say("toolResult")
        print(".", end="", flush=True)
        time.sleep(0.3)
    work = float(os.environ.get("STUB_TUI_WORK") or 0)
    until = time.monotonic() + work
    while time.monotonic() < until:  # a working omp is never silent
        print(".", end="", flush=True)
        time.sleep(0.1)
    task = re.search(r"[Yy]our (?:one )?task is (\S+)", message)
    tasks = cwd / "docs" / "TASKS.md"
    changed = False
    if re.search(r"plan(?:ning)? session", message, re.I):
        tasks.parent.mkdir(parents=True, exist_ok=True)
        ids = [t for t in os.environ.get("STUB_TUI_TASKS", "").split(",") if t]
        tasks.write_text("# Tasks\n\n" + "".join(f"- [ ] {t} do {t}\n" for t in ids), encoding="utf-8")
        (cwd / "docs" / "DESIGN.md").write_text("design\n", encoding="utf-8")
        changed = True
    elif task and task.group(1) not in os.environ.get("STUB_TUI_IDLE", "").split(","):
        tid = task.group(1)
        text = tasks.read_text(encoding="utf-8")
        tasks.write_text(text.replace(f"- [ ] {tid}", f"- [x] {tid}"), encoding="utf-8")
        (cwd / f"done-{re.sub(r'[^A-Za-z0-9_.-]', '_', tid)}.txt").write_text("done\n", encoding="utf-8")
        changed = True
    if changed and os.environ.get("STUB_TUI_COMMIT") == "1":
        git = ["git", "-c", "core.autocrlf=false", "-c", "user.name=stub", "-c", "user.email=stub@x", "-C", str(cwd)]
        subprocess.run([*git, "add", "-A"], check=True, capture_output=True)
        subprocess.run([*git, "commit", "-q", "-m", "stub session"], check=True, capture_output=True)
    if not os.environ.get("STUB_TUI_HANG"):
        say("assistant", "stop", "Done.")
        if goal is not None:
            put({"type": "custom", "customType": "goal-completed"})
    print("\r\nstub omp: at the prompt", flush=True)  # then nothing, as omp does
    for line in sys.stdin:
        if line.strip() == "/exit" and not os.environ.get("STUB_TUI_DEAF"):
            put({"type": "custom", "customType": "session_exit", "data": {"reason": "dispose", "kind": "normal"}})
            sys.exit(0)


args = sys.argv[1:]
agent = Path(os.environ.get("PI_CODING_AGENT_DIR", Path.home() / ".omp" / "agent"))
if args == ["--version"]:
    print("omp/19.1.1")
elif args == ["config", "path"]:
    print(os.environ.get("STUB_OMP_PATH") or agent)
elif args[:3] == ["config", "list", "--json"]:
    settings = yaml.safe_load((agent / "config.yml").read_text(encoding="utf-8"))
    print(json.dumps(flat(settings)))
elif "--goal" in args and os.environ.get("STUB_OMP_TUI"):
    tui(args, args[args.index("--goal") + 1])
elif "--goal" not in args and "--session-dir" in args and "--cwd" in args:
    tui(args, None)
elif "--goal" in args:
    opt = {args[i]: args[i + 1] for i in range(len(args) - 1) if args[i].startswith("--")}
    provider, model = opt["--model"].split("/", 1)
    base = yaml.safe_load((agent / "models.yml").read_text(encoding="utf-8"))["providers"][provider]["baseUrl"]
    url = urllib.parse.urlsplit(base)
    conn = http.client.HTTPConnection(url.hostname, url.port, timeout=30)
    body = {"model": model, "messages": [{"role": "user", "content": opt["--goal"]}]}
    conn.request("POST", url.path + "/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    reply = json.loads(conn.getresponse().read())
    (Path(opt["--cwd"]) / "hello.txt").write_text("hello from the stub\n", encoding="utf-8")
    sessions = Path(opt["--session-dir"])
    sessions.mkdir(parents=True, exist_ok=True)
    (sessions / "session.jsonl").write_text(json.dumps({"argv": args, "reply": reply}) + "\n", encoding="utf-8")
    reached = {}
    for target in filter(None, os.environ.get("STUB_OMP_REACH", "").split(",")):  # an agent trying other hosts
        target = base + "/models" if target == "PROXY" else target  # PROXY: the trial's own request proxy
        try:
            with urllib.request.urlopen(target, timeout=10) as answer:  # honours HTTP(S)_PROXY and NO_PROXY
                reached[target] = answer.status
        except urllib.error.HTTPError as exc:
            reached[target] = exc.code
        except OSError as exc:
            reached[target] = f"{type(exc).__name__}: {exc}"
    (sessions / "reach.json").write_text(json.dumps(reached), encoding="utf-8")
    grandchild = os.environ.get("STUB_OMP_GRANDCHILD")  # a file for the pid of a process omp leaves running
    if grandchild:
        import subprocess
        sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        Path(grandchild).write_text(str(sleeper.pid), encoding="utf-8")
    print("stub omp: goal done", flush=True)
    time.sleep(float(os.environ.get("STUB_OMP_HOLD") or 0))
    sys.exit(int(os.environ.get("STUB_OMP_EXIT") or 0))
else:
    sys.exit(f"stub omp: unknown arguments {args}")
