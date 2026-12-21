"""The brain's eval suites (benchmarking ticket 43): a queued run starts its profile's server like every suite run
(runs.execute_suite: the idle reading, memory guard, provenance), then runs the brain's own eval runner,
`<brain_dir>/evals/run.py`, against it. The brain is the owner's local assistant; its runner scores a model on the
brain's fixture cases only (it builds a fixture brain in a temporary folder). The result is a modelbench run like any
other: each case is a scored prediction (test `brain.<suite>`), so the compare pages, the overview, experiments and
`bundle` read it as they read a quality run.

The runner gets the run's request proxy as its `--endpoint` (127.0.0.1, in front of the server the run started on the
server's own port, never the brain's 8080 or 8081), so an experiment's request rules and sampler reach it too and its
requests are logged; the brain suites the config names; the run's sampler as `--temperature`, `--top-p` and `--top-k`
(the fields it has flags for: the rest are recorded as not sent); `--think` when thinking is on; the model's quant;
and `--out` in the run's folder, where its results file stays. It runs in `brain_dir` on the `brain_python`
interpreter (the brain needs Python 3.13 and pypdf), with `BRAIN_HOME` set to a folder of the run's own (never the
owner's brain), no bytecode written and no git index refresh, so a run leaves the brain's folder as it found it. No
`--embed-endpoint`: the retrieval suites search by words only, and the result says so.

The brain's runner asks for temperature 0 in its own `tools`, `model-retrieval` and `agent-loop` requests; its
`--temperature` reaches the pipeline suites (`dump`, `duplicates`, `digest`, `summary`, `categorize`). An experiment's
sampler arm reaches all of them (the proxy forces it).

Only servers whose API is llama-server's run it: the runner calls `/props`, `/tokenize` and `/apply-template` and asks
for `json_schema` output. llama.cpp and Pro-Strata (a llama-server front end) are allowed; PolyStrata has no
`/tokenize`; bmoe, LM Studio, Ollama and Lemonade are unchecked, so refused.
"""

import json
import os
import shutil
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

from .. import config as app_config
from .. import procs, request, runs
from ..adapters import NO_WINDOW
from ..runs import Stopped
from ..trial_isolation import in_private_dirs
from . import suite as quality

KIND = "brain"
SOURCE = "brain-evals"  # the runner's lines in the run's log
BRAIN_SUITES = ("retrieval", "tools", "model-retrieval", "agent-loop", "dump", "duplicates", "digest", "summary",
                "categorize")
DEFAULTS = {"brain_suites": ["retrieval", "tools", "model-retrieval"], "thinking": "off"}
SERVER_KINDS = ("llamacpp", "prostrata")  # llama-server's API: /props, /tokenize, /apply-template, json_schema
NO_TOKENIZE = {"polystrata": "its server has no /tokenize (docs/polystrata.md), which the brain's runner calls"}
RUNNER = Path("evals") / "run.py"
OUT, HOME = "brain-evals", "brain-home"  # in the run's folder: the results file, and the runner's BRAIN_HOME
SAMPLER_FLAGS = {"temperature": "--temperature", "top_p": "--top-p", "top_k": "--top-k"}
EMBEDDER = "none: the retrieval suites searched by words only (the runner got no --embed-endpoint)"
# what the results file says of the brain's code and the run, kept in the run's provenance
FACTS = ("commit", "prompts_commit", "dirty", "today", "date", "model", "quant", "ctx", "think", "tokens_per_second",
         "note")
SCORER = "brain-evals"
POLL_S = 0.2  # how often a running runner is checked for a stop
TAIL = 5  # the runner's last lines in a failed run's error


def check_config(config):
    """A brain suite's config as edited, or ValueError naming the bad key."""
    suites = config.get("brain_suites")
    if not suites or not isinstance(suites, list):
        raise ValueError(f"brain_suites: one or more of the brain's suites: {', '.join(BRAIN_SUITES)}")
    if unknown := [s for s in suites if s not in BRAIN_SUITES]:
        raise ValueError(f"brain_suites: no brain suite {unknown[0]!r}; the brain's suites are: "
                         f"{', '.join(BRAIN_SUITES)}")
    if len(set(suites)) != len(suites):
        raise ValueError("brain_suites: each suite once")
    if config.get("thinking", DEFAULTS["thinking"]) not in request.THINKING:
        raise ValueError("thinking: on or off (the runner's --think)")
    request.check_sampler(config.get("sampler") or {})
    return config


def check_server(server, port):
    """ValueError when the brain's runner can't run against `server` on `port`."""
    kind = server["kind"]
    if kind in NO_TOKENIZE:
        raise ValueError(f"a {kind} server can't run the brain's evals: {NO_TOKENIZE[kind]}")
    if kind not in SERVER_KINDS:
        raise ValueError(f"a {kind} server can't run the brain's evals yet: the runner calls llama-server's /props, "
                         f"/tokenize and /apply-template and asks for json_schema output, and nobody has checked that "
                         f"{kind} serves them (llamacpp and prostrata do)")
    if port in procs.RESERVED_PORTS:
        raise ValueError(f"port {port} is taken by {procs.RESERVED_PORTS[port]}: give the server or the run its own "
                         "port")


def setup():
    """(the brain's repo, the Python that runs its runner) from local.toml's [machine] table, or ValueError saying
    what to set."""
    folder = str(app_config.machine("brain_dir", "") or "").strip()
    if not folder:
        raise ValueError("brain_dir is empty: set it in local.toml's [machine] table to the brain's repo, whose "
                         "evals/run.py this suite runs")
    if in_private_dirs(folder):
        raise ValueError(f"brain_dir {folder} is under a private folder (private_dirs): modelbench never reads there")
    if not (Path(folder) / RUNNER).is_file():
        raise ValueError(f"brain_dir {folder} has no evals/run.py: is it the brain's repo?")
    python = str(app_config.machine("brain_python", "") or "").strip()
    if not python:
        raise ValueError("brain_python is empty: set it in local.toml's [machine] table to the Python the brain runs "
                         "on (3.13, with pypdf)")
    found = shutil.which(python)
    if not found:
        raise ValueError(f"brain_python {python} is not a program: give the full path of the brain's python.exe")
    return Path(folder), found


def check_queue(config, server):
    """A brain run's config as queued, or ValueError: the config, the server and this PC's setup."""
    check_config(config)
    check_server(server, config.get("port") or server["port"])
    setup()
    return config


def needs_ctx(config):
    """No context of its own: the run takes its profile's (the brain's requests are short; the summary suite's longest
    prompt is in its results file)."""
    return None


def command(python, folder, endpoint, cfg, out, quant, run_id):
    """The runner's command line for a run with `cfg`."""
    argv = [python, str(folder / RUNNER), "--endpoint", endpoint]
    for name in cfg["brain_suites"]:
        argv += ["--suite", name]
    sampler = cfg.get("sampler") or {}
    for key, option in SAMPLER_FLAGS.items():
        if sampler.get(key) is not None:
            argv += [option, str(sampler[key])]
    if cfg.get("thinking") == "on":
        argv.append("--think")
    if quant:
        argv += ["--quant", quant]
    return [*argv, "--note", f"modelbench run {run_id}", "--out", str(out)]


def environment(home):
    """The runner's environment: this one without the owner's BRAIN_HOME, the run's own in its place, no bytecode
    written into the brain's folder, no git index refresh there (the runner reads git status), UTF-8 output."""
    env = {k: v for k, v in os.environ.items() if k.upper() != "BRAIN_HOME"}
    env.update(BRAIN_HOME=str(home), PYTHONDONTWRITEBYTECODE="1", GIT_OPTIONAL_LOCKS="0", PYTHONUTF8="1")
    return env


def _read(pipe, stream, capture, tail):
    try:
        for raw in iter(pipe.readline, b""):
            text = raw.rstrip(b"\r\n").decode("utf-8", errors="replace")
            if text.strip():
                tail.append(text)
            capture.add(SOURCE, stream, text)
    except (OSError, ValueError):  # the pipe was closed under us by a stop
        pass


def _run(argv, cwd, env, suite):
    """Run the runner to its end, its output in the run's log; (exit code, its last lines). A stop (the memory guard, a
    cancel) or a Ctrl+C stops it and every process under it."""
    suite.capture.event("start: " + subprocess.list2cmdline(argv))
    proc = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, creationflags=NO_WINDOW)
    tail = deque(maxlen=TAIL)
    readers = [threading.Thread(target=_read, args=(pipe, stream, suite.capture, tail), daemon=True)
               for pipe, stream in ((proc.stdout, "stdout"), (proc.stderr, "stderr"))]
    for reader in readers:
        reader.start()
    try:
        while proc.poll() is None:
            if suite.stop_reason():
                raise Stopped(suite.stop_reason())
            time.sleep(POLL_S)
    finally:
        if proc.poll() is None:
            suite.capture.event("stop: the brain's runner")
            procs.stop_tree(proc)
        for reader in readers:
            reader.join(5)
    suite.capture.event(f"the brain's runner exited with code {proc.returncode}")
    return proc.returncode, list(tail)


def predictions(report):
    """A results file's cases as prediction rows with their scores: test `brain.<suite>`, the case's id (after its
    dump or set, where it has one) as the sample, the case as the runner wrote it as the prediction."""
    rows, seen = [], set()
    for name, suite in (report.get("suites") or {}).items():
        for case in suite.get("results") or []:
            where = case.get("dump") or case.get("set")
            sample = f"{where}/{case['id']}" if where else str(case["id"])
            key, n = sample, 2
            while (name, key) in seen:
                key, n = f"{sample}#{n}", n + 1
            seen.add((name, key))
            value = float(case.get("score") or 0)
            rows.append({"test": f"brain.{name}", "sample_id": key, "epoch": 1, "target": {"kind": KIND, "suite": name},
                         "prediction": {k: v for k, v in case.items() if k != "score"}, "input_tokens": None,
                         "output_tokens": None, "time_s": case.get("seconds"), "error": None,
                         "score": {"value": value, "passed": value >= 1, "explanation": case.get("miss")
                                   or case.get("error"), "metrics": {}, "scorer": SCORER}})
    return rows


def measure(store, run_id, suite):
    """The brain's runner against the run's server; its cases stored as predictions; the flags the run earns."""
    cfg = {**DEFAULTS, **suite.config}
    folder, python = setup()  # again: local.toml may have changed since the run was queued
    out, home = app_config.run_dir(run_id) / OUT, app_config.run_dir(run_id) / HOME
    out.mkdir(parents=True, exist_ok=True)
    home.mkdir(parents=True, exist_ok=True)
    model = store.model_by_id(store.run(run_id)["model_id"])
    argv = command(python, folder, suite.adapter.proxy_root or suite.adapter.root, cfg, out, model["quant"], run_id)
    brain = {"dir": str(folder), "python": python, "suites": cfg["brain_suites"]}
    sampler = cfg.get("sampler") or {}
    store.update_run(run_id, result={"brain_provenance": brain, "brain": {
        "embedder": EMBEDDER, "sampler_not_sent": [k for k in sampler if k not in SAMPLER_FLAGS],
        **({"system_prompt": "not sent: the brain's runner uses its own prompts"} if cfg.get("system_prompt") else {}),
    }})
    store.set_progress(run_id, current="the brain's runner: " + ", ".join(cfg["brain_suites"]))
    code, tail = _run(argv, folder, environment(home), suite)
    if code != 0:
        raise ValueError(f"the brain's runner exited with code {code}: {' | '.join(tail)[-500:]}")
    files = sorted(out.glob("*.json"))
    if len(files) != 1:
        raise ValueError(f"the brain's runner wrote {'no results file' if not files else f'{len(files)} files'} in "
                         f"{out}; its output is in the run's log")
    report = json.loads(files[0].read_text(encoding="utf-8"))
    store.add_predictions(run_id, predictions(report))
    result = store.run(run_id)["result"]
    store.update_run(run_id, result={
        **result, "brain_provenance": {**brain, **{k: report.get(k) for k in FACTS}},
        "brain": {**result["brain"], "results_file": files[0].relative_to(app_config.run_dir(run_id)).as_posix(),
                  "total": report.get("total")}})
    return {"brain-dirty"} if report.get("dirty") else set()


def conclude(store, run_id, finished):
    """The quality summary over the stored cases, memory peaks and the spill check (quality.conclude); the brain's
    commit and run facts go to the run's provenance."""
    result, flags = quality.conclude(store, run_id, finished)
    if brain := result.pop("brain_provenance", None):
        store.update_run(run_id, provenance={**(finished["provenance"] or {}), "brain": brain})
    return result, flags


def execute(store, run_id, probe=None):
    """Run a queued brain-suite run: its final status."""
    return runs.execute_suite(store, run_id, lambda suite: measure(store, run_id, suite), conclude, probe)
