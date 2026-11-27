"""Trials and their launcher (benchmarking ticket 22): a brief carried out by a workflow, with its settings (the arm).

A trial is a run of kind `trial` in the queue, queued by `enqueue` (the launcher page and `modelbench trial` both call
it, so their records are the same): its config names the brief, the workflow, the profile, the arm (the model per
step, the changes, the ticked tools), notes and tags. When the worker takes it, `execute` builds the trial folder
`<home>/trials/<run id>/` (`prepare_folder`), starts the trial's server, proxy and omp settings (ticket 19's `Trial`),
then the workflow's steps one after the other (`trial_loop.Runner`, ticket 28): each session is omp in goal mode or in
the TUI under the trial's terminal (ticket 20), ended by the harness the way ticket 40 found (`trial_session`), a loop
repeating its sessions until its stop condition holds. The trial ends when the steps are done, the run is cancelled,
the owner stops it, the time limit (running time, not paused time) or a hung session ends it, or the memory guard
ends it (its `on_abort` stops the terminal).

The trial folder keeps copies of what it ran with, each with its hash, listed in `copies.json` and in `run.json`:
`brief/` (the brief's folder), `gate.json` (the gate resolved, with what it builds on), `workflow.toml`, `tools/<name>/`
and `agent/` (the omp agent folder). A brief, gate, workflow or tool edited later changes none of them.

The workspace (`workspace/`, a git repository) gets `PROMPT.md` (the brief's prompt, then the ticked tools'
definitions), `references/`, the assets at their paths, the brief's workspace files and the tools' files, in a first
commit. omp keeps its session log in `sessions/`, beside the workspace, never in it.

When a trial ends `done` (omp finished, or the time limit cut it off) the gate it kept judges the workspace: `run_gate`
collects a web gate's evidence into `gate/`, writes `verdict.json` and the verdict and levels go on the run's result
(`gate`). Whatever the end, `trial_stats.collect` then stores the run's numbers (`stats.json`, result `stats`). A trial
the owner typed into is left out of comparisons until the owner adds it (`comparable`, `add_intervened`).
"""

import json
import shutil
import time
from pathlib import Path

from . import (
    briefs,
    config,
    experiments,
    gates,
    manifest,
    process_limits,
    procs,
    profiles,
    proxy,
    request,
    research_inbox,
    runs,
    tools,
    trial_loop,
    trial_stats,
    trial_terminal,
    workflows,
)
from . import trial_isolation as ti
from .adapters import argv_of
from .quality.gitrepo import Git
from .runs import RunError
from .trial_isolation import STATE, Refused, Trial, check_changes

COPIES = "copies.json"
VERDICT = "verdict.json"  # the gate's result on the workspace, in the trial folder
LIMITS_LOG = "process_limits.jsonl"  # every kill of the process limits, appended as it happens (ticket 35)
STATS = "stats.json"  # trial_stats.collect at the end
KIND = "trial"  # runs.kind of a trial
RUNNING = ("running", "queued")  # a trial in these statuses has not ended
# what an arm may change for a trial: the server's start settings, extra flags, ctx, the sampler (start flags and
# forced by the proxy, as for suite runs), the proxy's rules, omp's settings (ticket 19's agent folder), and
# `network` (true or false: whether the agent has network, over the brief's setting; ticket 34)
CHANGES = ("start", "flags", "ctx", "sampler", "request", "omp", "network")
FIRST_COMMIT = "The trial's start: the brief's prompt, references, assets and files, and the tools"


def default_tools(brief, workflow):
    """The tools ticked before the owner changes anything: what the brief names, then the workflow's."""
    return list(dict.fromkeys([*brief["tools"], *workflow["tools"]]))


def _write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")


def prepare_folder(folder, brief_name, workflow_name, chosen):
    """Build a trial folder: the copies (with hashes, `copies.json`) and the workspace with its first commit.
    Returns {workspace, system_prompt (the copy's path, or None), goal, copies, harness (the harness tools, for the
    agent folder: a tool's own files from the trial's copy, the brain's read in place from its source)}."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    brief = briefs.load(brief_name)
    workflow = workflows.load(workflow_name)
    copies = {}
    shutil.copytree(briefs.root() / brief_name, folder / "brief")
    copies["brief"] = {"name": brief_name, "path": "brief", "hash": tools.tree_hash(folder / "brief")}
    gate = briefs.gate(brief)
    _write_json(folder / "gate.json", gate)
    copies["gate"] = {"name": gate["name"], "version": gate["version"], "path": "gate.json",
                      "hash": tools.file_hash(folder / "gate.json")}
    shutil.copy2(workflows.folder(workflow_name) / workflows.FILE, folder / workflows.FILE)
    copies["workflow"] = {"name": workflow_name, "version": workflow["version"], "path": workflows.FILE,
                          "hash": tools.file_hash(folder / workflows.FILE)}
    placed = []
    copies["tools"] = {}
    for name in chosen:
        target = folder / "tools" / name
        tool = tools.load(name)
        copies["tools"][name] = {"path": f"tools/{name}", "kind": tool["kind"], "hash": tools.copy(name, target)}
        if tool.get("source"):  # read in place: what it was is recorded
            copies["tools"][name].update(source=tool["source"], source_hash=tool["source_hash"])
        placed.append({**tool, "folder": target})

    workspace = folder / "workspace"
    workspace.mkdir()
    src = folder / "brief"
    if (src / briefs.WORKSPACE).is_dir():
        shutil.copytree(src / briefs.WORKSPACE, workspace, dirs_exist_ok=True)
    if (src / "references").is_dir():
        shutil.copytree(src / "references", workspace / "references", dirs_exist_ok=True)
    for name in brief["assets"]:
        target = workspace / briefs.asset_path(brief, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / "assets" / name, target)
    for tool in placed:
        tools.place(tool, workspace)
    (workspace / "PROMPT.md").write_text(brief["prompt"] + tools.prompt_section(placed), encoding="utf-8",
                                         newline="\n")
    git = Git(folder / "git")
    git.init(workspace)
    git.commit_all(workspace, FIRST_COMMIT)
    _write_json(folder / COPIES, copies)
    system_prompt = src / brief["system_prompt"] if brief["system_prompt"] else None
    return {"workspace": workspace, "system_prompt": system_prompt, "goal": workflow["steps"][0].get("goal"),
            "copies": copies, "harness": tools.harness(placed)}


# the launcher

def _loaded(load, what, name):
    try:
        return load(name)
    except KeyError:
        raise RunError(f"no {what} {name!r}") from None
    except ValueError as exc:
        raise RunError(f"{what} {name!r}: {exc}") from None


def enqueue(store, brief, profile, workflow="one-session", models=None, changes=None, ticked=None, notes="",
            tags=()):
    """Queue a trial: its run id. `models` gives a step's model ({step: model name}; the profile's for a step left
    out), `changes` the arm's changes (CHANGES), `ticked` the ticked tools (None: `default_tools`). Everything is
    checked here, so a refused trial queues nothing. The launcher page and `modelbench trial` both call this."""
    b = _loaded(briefs.load, "brief", brief)
    w = _loaded(workflows.load, "workflow", workflow)
    p = store.profile(profile)
    if p is None:
        raise RunError(f"no profile {profile!r}; `modelbench profiles` lists them")
    changes = dict(changes or {})
    if unknown := [k for k in changes if k not in CHANGES]:
        raise RunError(f"{unknown[0]!r} is not a trial's arm change; the changes are {', '.join(CHANGES)}")
    if "network" in changes and not isinstance(changes["network"], bool):
        raise RunError(f"the arm's network is true or false, not {changes['network']!r}")
    network = changes["network"] if "network" in changes else bool(b["network"])
    steps = [s["name"] for s in w["steps"]]
    models = dict(models or {})
    if unknown := [s for s in models if s not in steps]:
        raise RunError(f"workflow {workflow!r} has no step {unknown[0]!r}; its steps: {', '.join(steps)}")
    models = {s: models.get(s) or p["model"] for s in steps}
    if len(set(models.values())) > 1:  # one server per trial: a model swap between steps is ticket 39's
        different = ", ".join(sorted(set(models.values())))
        raise RunError(f"workflow {workflow!r}: its steps have different models ({different}"
                       "); a trial runs one model until a later ticket swaps models between steps (39)")
    for name in models.values():
        if store.model(name) is None:
            raise RunError(f"no model {name!r}; `modelbench models` lists them")
    chosen = default_tools(b, w) if ticked is None else list(dict.fromkeys(ticked))
    for name in chosen:
        _loaded(tools.load, "tool", name)
    try:
        arm = experiments.with_changes(p, changes)
        profiles.check(arm)
        rules = dict(changes.get("request") or {})
        proxy.check_rules(rules)
        check_changes(changes.get("omp"))
    except (ValueError, TypeError) as exc:  # Refused is a ValueError
        raise RunError(f"the arm: {exc}") from None
    kind = p["server_kind"]
    flags = profiles.flags(arm)
    if changes.get("sampler") or arm["sampler"]:
        server_flags = store.server(p["server"])["flags"]
        if drafting := [f for f in [*server_flags, *flags] if f in experiments.DRAFTING]:
            raise RunError(f"a sampler on a server started with {drafting[0]} is refused: its drafting needs greedy "
                           "decoding (Q14, F102)")
        try:
            flags = [*flags, *request.sampler_flags(kind, arm["sampler"])]
            rules["force"] = {**rules.get("force", {}), **arm["sampler"]}
            proxy.check_rules(rules)
        except ValueError as exc:
            raise RunError(f"the arm's sampler: {exc}") from None
    model = store.model(models[steps[0]])
    server = store.server(p["server"])
    cfg = {"brief": brief, "workflow": workflow, "profile": profile,
           "arm": {"models": models, "changes": changes, "tools": chosen},
           "flags": flags, "request": rules, "notes": notes or "", "tags": [t for t in tags if t],
           "network": network, "time_limit_s": w["time_limit_s"]}
    run_id = store.new_run(KIND, status="queued", config=cfg, model_id=model["id"], server_id=server["id"],
                           family=runs.FAMILIES[kind], ctx=arm["ctx"] or model["ctx"] or runs.DEFAULT_CTX,
                           queued_at=time.time())
    manifest.record(store, run_id)
    return run_id


# the worker's side

def omp_exe(store):
    """The omp a trial runs: the `omp_exe` setting, else `omp` on PATH."""
    exe = store.setting("omp_exe") or shutil.which("omp")
    if not exe:
        raise RunError("no omp: set the omp_exe setting or put omp on PATH")
    return exe


def _process_cap(store):
    """The bytes an agent's processes may hold together: the `process_cap_mib` setting, else what keeps the PC under
    85 % RAM (process_limits.default_cap)."""
    mib = store.setting("process_cap_mib")
    if mib:
        return int(float(mib) * process_limits.MIB)
    try:
        return process_limits.default_cap()
    except process_limits.NoRoom as exc:
        raise RunError(str(exc)) from exc


def _state(folder):
    path = Path(folder) / STATE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def mark(run_id, status, error):
    """Write a trial's end into its trial.json, when the trial got that far (an interrupted or cancelled trial)."""
    folder = config.trial_dir(run_id)
    state = _state(folder)
    if state and state.get("status") in ("starting", "running", None):
        _write_json(folder / STATE, {**state, "status": status, "error": error, "ended": time.time()})


def _wait_exit(term, timeout=5.0):
    """omp's exit code once the process is gone (the pty reports it a moment after the process ends)."""
    deadline = time.monotonic() + timeout
    while term.exit_code is None and time.monotonic() < deadline:
        time.sleep(0.05)
    return term.exit_code


def execute(store, run_id, probe=None, poll=None):
    """Run a queued trial: its folder, its server, proxy and omp settings, then the workflow's steps (see the module).
    The run ends done (the steps ran, or the time limit, a hung session or the owner's stop ended them), cancelled,
    aborted-memory, failed (omp exited with a code but 0, or anything went wrong: the error is kept on the run and in
    trial.json, and the queue goes on with the next run) or interrupted (Ctrl+C), and so does its trial.json."""
    run = store.run(run_id)
    cfg = run["config"]
    folder = config.trial_dir(run_id)
    store.update_run(run_id, status="running", started_at=time.time())
    manifest.record(store, run_id)
    trial = runner = limits = None
    status, error, result = "failed", None, {}
    try:
        built = prepare_folder(folder, cfg["brief"], cfg["workflow"], cfg["arm"]["tools"])
        exe = omp_exe(store)
        workflow = workflows.load(cfg["workflow"])
        step = workflow["steps"][0]
        trial = Trial(store.path, str(run_id), store.server_by_id(run["server_id"])["name"],
                      cfg["arm"]["models"][step["name"]], built["workspace"], exe, folder=folder, ctx=run["ctx"],
                      flags=cfg["flags"], changes=cfg["arm"]["changes"].get("omp"), request=cfg["request"],
                      probe=probe, network=bool(cfg.get("network")), harness_tools=built["harness"],
                      brain_home=ti.brain_home_for(folder, built["harness"]))
        trial.on_abort(lambda reason: runner and runner.abort())  # the memory guard stops omp's terminal
        trial.start()
        result["server_run"] = trial.run_id
        copies = {**built["copies"], "agent": {"path": "agent", "hash": tools.tree_hash(folder / "agent")}}
        _write_json(folder / COPIES, copies)
        limits = process_limits.ProcessLimits(_process_cap(store), poll=0.5,
                                              log=folder / LIMITS_LOG)  # server loaded: the cap leaves room
        result["process_limits"] = limits.record()

        def start(session, prompt, log_dir, goal, first):
            """One session's terminal: omp in goal mode, or in the TUI with a first message (ticket 28)."""
            if goal:
                argv = trial.goal_argv(prompt, system_prompt=built["system_prompt"])
            else:
                argv = trial.session_argv(prompt, system_prompt=built["system_prompt"],
                                          tools=session.get("tools", list(workflows.DEFAULT_TOOLS)))
            argv = [*argv_of(exe), *argv[1:]]  # a stub omp in the tests is a Python script
            if first:
                store.update_run(run_id, command=argv)
            term = trial_terminal.start(str(run_id), argv, built["workspace"], env=trial.env, folder=folder,
                                        limits=limits, log_dir=log_dir)
            if first:
                limits.watch()  # one watch for every session: each omp joins the same job
            return term

        limit = cfg.get("time_limit_s")  # the one stored at queueing (0 for none), so a later edit of the workflow
        if limit is None:  # cannot change it; a trial queued before ticket 34 has none stored
            limit = workflow["time_limit_s"]
        runner = trial_loop.Runner(
            folder, built["workspace"], workflow, start, Git(folder / "git"), gate=lambda: run_gate(folder),
            control=trial_loop.register(run_id), cancelled=lambda: bool(store.run(run_id)["cancel_requested"]),
            aborted=lambda: trial.wait(0), limit=limit, poll=poll)
        outcome = runner.run()
        result["loop"] = outcome["loop"]
        if outcome["end"] in ("time", "hung", "stopped"):
            # done on purpose, whatever omp's exit code is: the limit (or the owner's stop) is how the trial ends,
            # not a failure; the code of the omp we killed says nothing (the gate judges what exists)
            result["end"] = outcome["end"]
            if outcome["end"] == "time":
                result["time_limit_s"] = outcome["time_limit_s"]
        if runner.guard_stopped:  # the guard's own verdict is written a moment after it stopped the terminal
            trial.wait(30)
        if trial.wait(0) and _state(folder).get("status") == "aborted-memory":
            status, error = "aborted-memory", _state(folder).get("error")
        else:
            status, error = outcome["status"] or "failed", outcome["error"]
    except KeyboardInterrupt:
        status, error = "interrupted", "stopped by Ctrl+C"
        raise
    except Exception as exc:  # whatever it is, the run ends with its reason and the queue goes on
        aborted = _state(folder).get("status") == "aborted-memory"
        status = "aborted-memory" if aborted else "failed"
        error = str(exc) if isinstance(exc, (RunError, Refused, procs.Busy, runs.MemoryGuard)) and str(exc) else \
            f"{type(exc).__name__}: {exc}"
    finally:
        trial_loop.forget(run_id)
        _end(store, run_id, folder, trial, runner.term if runner else None, status, error, result, limits)


def _end(store, run_id, folder, trial, term, status, error, result, limits=None):
    """Stop what still runs and store the end on the run, in trial.json and in run.json; nothing here raises."""
    if limits is not None:  # whatever omp started and still runs ends with the trial; the cap and kills are kept
        try:
            limits.close()
        except Exception as exc:  # the trial still ends: the failure is part of its record
            result["process_limits_error"] = f"{type(exc).__name__}: {exc}"
        result["process_limits"] = limits.record()
        capped = [k for k in limits.kills if k["reason"] == "memory cap"]
        if capped and status in ("done", "failed"):
            status = "failed"
            error = f"killed over the process memory cap of {limits.cap_bytes // process_limits.MIB} MiB"
    if term is not None:
        try:
            term.stop()
        except Exception as exc:
            error = error or f"stopping omp: {type(exc).__name__}: {exc}"
        result["omp_exit_code"] = term.exit_code if result.get("omp_exit_code") is None else result["omp_exit_code"]
    if trial is not None and trial.run_id is not None:  # a refused start stored no server run to stop
        try:
            trial.stop(status if status in ("done", "cancelled", "interrupted") else "failed", error)
        except Exception as exc:  # the trial says why; the run still ends
            error = error or f"stopping the trial: {type(exc).__name__}: {exc}"
    elif _state(folder).get("status") != "refused":  # the trial never wrote its end: say it here
        folder.mkdir(parents=True, exist_ok=True)
        _write_json(folder / STATE, {"id": str(run_id), **_state(folder), "status": status, "error": error,
                                     "ended": time.time()})
    result.setdefault("end", status)  # "time": the limit ended it; the trial finished and the gate judges the workspace
    if result["end"] != status and folder.is_dir():
        _write_json(folder / STATE, {**_state(folder), "end": result["end"],
                                     "time_limit_s": result.get("time_limit_s")})
    try:
        result["intervened"] = len(trial_terminal.intervened(folder))
    except Exception as exc:
        result["intervened_error"] = f"{type(exc).__name__}: {exc}"
    if status == "done" and (folder / "workspace").is_dir() and (folder / "gate.json").exists():
        try:  # the gate judges what exists, whether omp finished or the time limit cut it off (ticket 34)
            result["gate"] = _gate_in_limits(folder, limits, result)
        except Exception as exc:  # a verdict that could not be reached is recorded, never a failed trial
            result["gate"] = {"ok": None, "error": f"{type(exc).__name__}: {exc}", "checks": []}
    store.finish_run(run_id, status, error=error, result=result, exit_code=result.get("omp_exit_code"))
    # from here the run has its end: whatever goes wrong (stats, the manifest) is kept on the run if it can be, and
    # never stops the queue
    try:  # the run's numbers (the HWiNFO rows are those of its minutes)
        if folder.is_dir():
            stats = trial_stats.collect(store, run_id)
            _write_json(folder / STATS, stats)
            store.update_run(run_id, result={**result, "stats": stats})
    except Exception as exc:
        try:
            store.update_run(run_id, result={**result, "stats_error": f"{type(exc).__name__}: {exc}"})
        except Exception:
            pass
    try:
        manifest.record(store, run_id)
    except Exception:
        pass
    research_inbox.deliver_async(store, run_id)  # ticket 41: the bundle reaches research, off the queue's path


# the gate, and what the owner has typed into


def collect_evidence(resolved, workspace, out):
    """The evidence of the product the gate's web checks judge: the one place a trial starts node and a browser."""
    return gates.collect_web(resolved, workspace, out)


def _gate_in_limits(folder, limits, result):
    """run_gate with what the gate starts (its program checks, node and the browser) in a Job Object of its own, with
    the trial's cap; its kills join the trial's process_limits record (ticket 35)."""
    if limits is None:
        return run_gate(folder)
    gate_limits = process_limits.ProcessLimits(limits.cap_bytes, poll=0.5, log=folder / LIMITS_LOG)
    token = gates.ADOPT.set(gate_limits.add)
    gate_limits.watch()
    try:
        return run_gate(folder)
    finally:
        gates.ADOPT.reset(token)
        try:
            gate_limits.close()
        except Exception as exc:
            result["process_limits_error"] = f"{type(exc).__name__}: {exc}"
        extra = gate_limits.record()
        recorded = result.setdefault("process_limits", {"cap_bytes": limits.cap_bytes, "kills": []})
        recorded["kills"] = [*recorded.get("kills", []), *extra["kills"]]
        recorded["watch_errors"] = [*recorded.get("watch_errors", []), *extra["watch_errors"]]


def run_gate(folder):
    """Judge the workspace in a trial folder with the gate copy the trial kept (`gate.json`): a web gate collects its
    evidence into `gate/` first (a replay reads it later), the program checks run in the workspace. Writes
    `verdict.json` and returns {ok, checks: [{id, kind, level, ok, detail}]}; when the collector could not run, {ok:
    None, error, checks: []}: no verdict, which is not a pass."""
    folder = Path(folder)
    resolved = json.loads((folder / "gate.json").read_text(encoding="utf-8"))
    workspace = folder / "workspace"
    evidence = None
    if any(c["kind"] in gates.WEB_KINDS for c in resolved["checks"]):
        try:
            evidence = collect_evidence(resolved, workspace, folder / "gate")
        except RuntimeError as exc:
            verdict = {"ok": None, "error": str(exc), "checks": []}
            _write_json(folder / VERDICT, verdict)
            return verdict
    verdict = gates.judge(resolved, evidence, workspace)
    _write_json(folder / VERDICT, verdict)
    return verdict


def is_intervened(run):
    """Whether a trial's run is left out of comparisons: the owner typed into its terminal and has not added it."""
    result = run.get("result") or {}
    return bool(result.get("intervened")) and not result.get("intervened_added")


def comparable(store, run_ids):
    """The trials among `run_ids` that a comparison, the scorecard and "better arm found" may use, in order: those the
    owner did not type into, and those the owner added since (Q37). Ticket 33 builds on this."""
    return [rid for rid in run_ids if (run := store.run(rid)) and not is_intervened(run)]


def add_intervened(store, run_id):
    """The owner lets an intervened trial join comparisons; the trial still records it was typed into."""
    run = store.run(run_id)
    if run is None or not is_intervened(run):
        raise RunError(f"run {run_id} is not intervened (or already added)")
    store.update_run(run_id, result={**run["result"], "intervened_added": time.time()})
    manifest.record(store, run_id)


# the list: filter, diff and clone (ticket 24)

def filter_trials(store, brief=None, workflow=None, model=None, tag=None, intervened=None, network=None, limit=1000):
    """The trial runs (newest first) matching every given filter: the brief, the workflow, a model (of any step), a
    tag, whether the owner typed into it (`intervened`, whether or not it was added since) and
    its network (True: on)."""
    out = []
    for run in store.runs(limit=1_000_000, kind=KIND):
        cfg = run.get("config") or {}
        if brief and cfg.get("brief") != brief or workflow and cfg.get("workflow") != workflow:
            continue
        if model and model not in (cfg.get("arm", {}).get("models") or {}).values():
            continue
        if tag and tag not in (cfg.get("tags") or []):
            continue
        if intervened is not None and bool((run.get("result") or {}).get("intervened")) != intervened:
            continue
        if network is not None and bool(cfg.get("network")) != network:
            continue
        out.append(run)
    return out[:limit]


def settings_of(run):
    """A trial run's settings as {field: value}, the fields `diff` compares: brief, workflow, profile, `model.<step>`,
    tools, network, time_limit_s, ctx, flags, `changes.<key>...` and `request.<rule>...`. Notes and tags are labels,
    not settings."""
    cfg = run.get("config") or {}
    arm = cfg.get("arm") or {}
    out = {"brief": cfg.get("brief"), "workflow": cfg.get("workflow"), "profile": cfg.get("profile"),
           "tools": sorted(arm.get("tools") or []), "network": bool(cfg.get("network")),
           "time_limit_s": cfg.get("time_limit_s"), "ctx": run.get("ctx"), "flags": cfg.get("flags") or []}
    out.update({f"model.{step}": name for step, name in (arm.get("models") or {}).items()})
    out.update(ti._flat({k: v for k, v in (arm.get("changes") or {}).items() if k != "network"}, "changes."))
    out.update(ti._flat(cfg.get("request"), "request."))
    return out


def diff(run_a, run_b):
    """[{field, a, b}] for exactly the settings (`settings_of`) that differ between two trial runs, sorted by field;
    None is a setting the trial did not have."""
    a, b = settings_of(run_a), settings_of(run_b)
    return [{"field": k, "a": a.get(k), "b": b.get(k)} for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]


def clone_spec(run):
    """What `enqueue` takes to queue the same trial again, from a stored run: the launcher's prefill."""
    try:
        cfg = run["config"]
        arm = cfg["arm"]
        return {"brief": cfg["brief"], "profile": cfg["profile"], "workflow": cfg["workflow"],
                "models": dict(arm["models"]), "changes": json.loads(json.dumps(arm["changes"])),
                "ticked": list(arm["tools"]), "notes": cfg.get("notes") or "", "tags": list(cfg.get("tags") or [])}
    except (KeyError, TypeError, ValueError) as exc:
        raise RunError(f"run {run.get('id')} cannot be cloned: its record has no {exc}") from None


FIELDS = ("brief", "workflow", "profile", "notes", "tags", "tools", "model.<step>", "changes.<key>")


def clone(store, run_id, field, value):
    """Queue a copy of trial `run_id` with one field changed: `brief`, `workflow`, `profile`, `notes`, `tags` (a
    list), `tools` (a list), `model.<step>` or `changes.<key>` (None takes that change away). A workflow change keeps
    the models of the steps the new workflow also has, a profile change the models as recorded. Everything is checked
    as `enqueue` checks it; the new run id."""
    run = store.run(run_id)
    if run is None or run["kind"] != KIND:
        raise RunError(f"run {run_id} is not a trial")
    spec = clone_spec(run)
    if field in ("brief", "workflow", "profile", "notes", "tags"):
        spec[field] = value
        if field == "workflow":  # models of steps the new workflow still has stay; the others take the profile's
            steps = {s["name"] for s in _loaded(workflows.load, "workflow", value)["steps"]}
            spec["models"] = {step: model for step, model in spec["models"].items() if step in steps}
    elif field == "tools":
        spec["ticked"] = value
    elif field.startswith("model.") and len(field) > 6:
        spec["models"][field[6:]] = value
    elif field.startswith("changes.") and field[8:] in CHANGES:
        if value is None:
            spec["changes"].pop(field[8:], None)
        else:
            spec["changes"][field[8:]] = value
    else:
        raise RunError(f"no field {field!r} to change; the fields are {', '.join(FIELDS)}")
    return enqueue(store, **spec)
