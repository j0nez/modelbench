"""A stand-in for the brain's eval runner (`evals/run.py`) for modelbench's brain-suite tests: it takes the real
runner's flags, asks the endpoint for /props and one chat reply, and writes one results file in the brain's format
into --out. It never writes anything else, and nothing outside --out.

STUB_BRAIN_MODE: ok (default), low (worse scores), fail (exits 1 before any request), no-file (exits 0 with no
results file), hang (sleeps until it is stopped)."""

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

DEFAULT_SUITES = ("retrieval", "tools", "model-retrieval")
SCORES = {"ok": [1, 1, 1, 0], "low": [1, 0, 0, 0]}

parser = argparse.ArgumentParser()
parser.add_argument("--endpoint")
parser.add_argument("--suite", action="append")
parser.add_argument("--temperature", type=float, default=0.0)
parser.add_argument("--top-p", type=float)
parser.add_argument("--top-k", type=int)
parser.add_argument("--think", action="store_true")
parser.add_argument("--quant")
parser.add_argument("--note")
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
mode = os.environ.get("STUB_BRAIN_MODE", "ok")

args.out.mkdir(parents=True, exist_ok=True)
call = {"argv": sys.argv[1:], "cwd": os.getcwd(), "brain_home": os.environ.get("BRAIN_HOME"),
        "bytecode": os.environ.get("PYTHONDONTWRITEBYTECODE"), "git_locks": os.environ.get("GIT_OPTIONAL_LOCKS"),
        "pid": os.getpid()}
(args.out / "stub-call.txt").write_text(json.dumps(call), encoding="utf-8")
print("retrieval ...", file=sys.stderr, flush=True)
if mode == "fail":
    print("error: the fixture brain could not be built", file=sys.stderr, flush=True)
    sys.exit(1)
if mode == "hang":
    time.sleep(600)

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
props = json.load(opener.open(args.endpoint + "/props", timeout=30))
body = json.dumps({"messages": [{"role": "user", "content": "Which tool?"}], "max_tokens": 8, "temperature": 0})
opener.open(urllib.request.Request(args.endpoint + "/v1/chat/completions", body.encode(),
                                   {"Content-Type": "application/json"}), timeout=30).read()
if mode == "no-file":
    print("done, but no results file", flush=True)
    sys.exit(0)

suites = {}
for name in args.suite or DEFAULT_SUITES:
    cases = [{"id": f"{name[0]}-{n:02}", "score": score, "seconds": 0.5,
              **({"dump": "d-1", "miss": None if score else "missed", "got": []} if name == "dump" else
                 {"call": {"name": "brain_search", "args": {"query": "x"}}, "wrong_args": []})}
             for n, score in enumerate(SCORES.get(mode, SCORES["ok"]), 1)]
    passed = sum(c["score"] for c in cases)
    suites[name] = {"score": passed / len(cases), "passed": passed, "cases": len(cases), "results": cases}
total = sum(s["passed"] for s in suites.values())
cases = sum(s["cases"] for s in suites.values())
report = {"date": "2026-12-21T12:00:00", "model": Path(props.get("model_path") or "unknown").stem, "quant": args.quant,
          "ctx": 4096, "think": args.think, "tokens_per_second": 55.5, "today": "2026-10-26",
          "commit": "c0ffee", "prompts_commit": "bead00", "dirty": False, "note": args.note,
          "total": {"score": total / cases, "passed": total, "cases": cases}, "suites": suites}
path = args.out / "2026-12-21T120000-stub.json"
path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
print(f"written to {path}", flush=True)
