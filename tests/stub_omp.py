"""Stub omp for the trial isolation tests: `--version`, `config path` (the agent folder omp would use) and
`config list --json` (the agent folder's config.yml, flattened to omp's dotted keys). STUB_OMP_PATH, when set, is the
folder `config path` reports instead (omp reading another folder than the trial's).

Goal mode (`--goal`, a trial's session, ticket 22): one chat request to the model models.yml names (the trial's proxy),
`hello.txt` written in `--cwd`, its arguments and the reply kept as the session log in `--session-dir`, then it exits.
STUB_OMP_HOLD, when set, waits that many seconds before it exits (a trial to cancel);
STUB_OMP_REACH, a comma list of URLs (PROXY: the request proxy), is fetched with urllib (the proxy variables apply)
and the outcome of each kept as `reach.json` in the session folder; STUB_OMP_EXIT is its exit code (default 0;
another: a crashed omp)."""

import http.client
import json
import os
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


args = sys.argv[1:]
agent = Path(os.environ.get("PI_CODING_AGENT_DIR", Path.home() / ".omp" / "agent"))
if args == ["--version"]:
    print("omp/19.1.1")
elif args == ["config", "path"]:
    print(os.environ.get("STUB_OMP_PATH") or agent)
elif args[:3] == ["config", "list", "--json"]:
    settings = yaml.safe_load((agent / "config.yml").read_text(encoding="utf-8"))
    print(json.dumps(flat(settings)))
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
