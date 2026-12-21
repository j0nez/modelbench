"""The analysis bundle (benchmarking ticket 13): one folder under `<MODELBENCH_HOME>/bundles/` holding what an agent
needs to analyse runs without the database or the HWiNFO CSV: a README of numbers, each run's manifest, server log,
telemetry, idle reading, request proxy log, inspect logs and a brain-suite run's results file, `predictions.csv`
(one row per stored quality sample or brain case), and the rows of the HWiNFO log that cover the runs. A trial's run
adds its folder's copies (brief, gate, workflow, tools, omp settings) and workspace; its session log only when asked.

`bundle_runs` is the one function the others call (the vault export, the trial export): any list of runs under a
name. Built under a temporary name and renamed into place; the old bundle of that name is moved aside first and
put back if the rename fails, so a bundle is whole or not there.
"""

import csv
import glob
import json
import os
import shutil
from pathlib import Path

from . import config, hwinfo, manifest, proxy

TRIAL_FILES = ("copies.json", "trial.json", "gate.json", "workflow.toml", "omp-settings.json", "isolation.json",
               "terminal.log", "intervened.jsonl", proxy.FILE, proxy.NETWORK_FILE)
TRIAL_FOLDERS = ("brief", "tools", "workspace")  # `agent/` holds omp's own state: not copied
PREDICTION_COLUMNS = ("run", "arm", "suite", "test", "sample", "epoch", "score", "passed", "failure_class",
                      "finish_reason", "tokens_in", "tokens_out", "seconds", "error")


def bundles_dir():
    return config.home() / "bundles"


def _write_csv(path, columns, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)


def _write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def _is_link(path):
    """A symlink, or a Windows junction: both can lead out of the folder being copied."""
    return os.path.islink(path) or getattr(os.path, "isjunction", lambda p: False)(path)


def _skip_links(directory, names):
    return [n for n in names if _is_link(os.path.join(directory, n))]


def _server_log(store, run_id, target):
    with open(target, "w", encoding="utf-8", newline="\n") as f:
        for line in store.lines(run_id):
            f.write(f"+{line['t_rel']:.3f}s [{line['source']}/{line['stream']}] {line['text']}\n")


def _predictions(store, run, arm):
    out = []
    for p in store.predictions(run["id"]):
        pred = p["prediction"] or {}
        # failure class (ticket 09) is not stored yet: the column stays empty
        out.append((run["id"], arm, run["suite"] or "", p["test"], p["sample_id"], p["epoch"], p["value"], p["passed"],
                    "", pred.get("finish_reason") or "", p["input_tokens"], p["output_tokens"], p["time_s"],
                    p["error"] or ""))
    return out


def _copy_trial(run_id, target, sessions):
    """The trial folder's copies and workspace; links are skipped, so nothing from outside the folder comes along."""
    folder = config.trial_dir(run_id)
    if not folder.is_dir():
        return
    target.mkdir(parents=True)
    for name in TRIAL_FILES:
        if (folder / name).is_file() and not _is_link(folder / name):
            shutil.copy2(folder / name, target / name)
    for name in TRIAL_FOLDERS + (("sessions",) if sessions else ()):
        if (folder / name).is_dir() and not _is_link(folder / name):
            shutil.copytree(folder / name, target / name, symlinks=True, ignore=_skip_links)


def _copy_inspect_logs(run, target):
    """The inspect logs the run's result names, only those inside `<home>/inspect` (a name is data: an absolute path
    or `..` must not reach outside)."""
    base = (config.home() / "inspect").resolve()
    for log in (run["result"] or {}).get("logs") or []:
        source = (base / log).resolve()
        if source.is_relative_to(base) and source.is_file():
            (target / "inspect").mkdir(exist_ok=True)
            shutil.copy2(source, target / "inspect" / source.name)


def _copy_brain_results(run, target):
    """A brain-suite run's results file (ticket 43), the brain's own record of every case, when it is inside the run's
    folder (its name is data: it must not reach outside)."""
    name = ((run["result"] or {}).get("brain") or {}).get("results_file")
    base = config.run_dir(run["id"]).resolve()
    source = (base / name).resolve() if name else None
    if source and source.is_relative_to(base) and source.is_file():
        (target / "brain-evals").mkdir(exist_ok=True)
        shutil.copy2(source, target / "brain-evals" / source.name)


def _bundle_one_run(store, run, folder, arm_label, sessions):
    """Write one run's files under `folder/runs/<id>/`: (its file names, its prediction rows, what it lacks)."""
    run_id, target, missing = run["id"], folder / "runs" / str(run["id"]), []
    target.mkdir(parents=True)
    _write_json(target / "run.json", manifest.build(store, run_id))
    _server_log(store, run_id, target / "server.log")
    ticks = store.telemetry(run_id)
    _write_csv(target / "telemetry.csv", list(ticks[0]) if ticks else ["run_id", "seq", "t"],
               [list(t.values()) for t in ticks])
    if not run["idle_reading"]:  # None, or the column's empty default
        missing.append(f"Run {run_id} has no idle reading")
    else:
        _write_json(target / "idle_reading.json", run["idle_reading"])
    samples = store.samples(run_id)
    if samples:
        _write_csv(target / "samples.csv", list(samples[0]), [list(s.values()) for s in samples])
    if proxy.log_path(run_id).is_file():
        shutil.copy2(proxy.log_path(run_id), target / proxy.FILE)
    _copy_inspect_logs(run, target)
    _copy_brain_results(run, target)
    if run["kind"] == "trial":
        _copy_trial(run_id, target / "trial", sessions)
    names = sorted(p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file())
    return names, _predictions(store, run, arm_label), missing


def _hwinfo_source(store, run):
    attached = store.hwinfo(run["id"])
    return Path(attached[0]["source"]) if attached else hwinfo.newest(hwinfo.configured(store))


def _hwinfo_slices(store, runs, folder):
    """Write `hwinfo.csv` (further logs `hwinfo-2.csv`, ...): the covering rows of each log the runs used. Returns
    ({file name: (source, rows)}, [why a run has none])."""
    by_source, missing = {}, []
    for run in runs:
        if run["ended_at"] is None and run["status"] in manifest.UNFINISHED:
            missing.append(f"Run {run['id']} is still running: its HWiNFO rows are not in the slice")
            continue
        source = _hwinfo_source(store, run)
        if source is None:
            pattern = hwinfo.configured(store)
            missing.append(f"Run {run['id']}: no HWiNFO log matches {pattern}" if pattern else
                           f"Run {run['id']}: no HWiNFO log (the hwinfo_pattern setting is empty)")
        else:
            by_source.setdefault(source, []).append(run)
    written = {}
    for n, (source, group) in enumerate(by_source.items(), start=1):
        try:
            header, lines = hwinfo.slice_rows(source, [hwinfo.window(r) for r in group])
        except OSError as exc:
            missing.append(f"Runs {', '.join(str(r['id']) for r in group)}: {source.name} can't be read: {exc}")
            continue
        name = "hwinfo.csv" if n == 1 else f"hwinfo-{n}.csv"
        (folder / name).write_bytes((header + "".join(lines)).encode("latin-1", errors="replace"))
        written[name] = (source, len(lines))
    return written, missing


def _run_line(store, run, arm, files):
    bits = [f"Run {run['id']}: {run['suite'] + ' suite' if run['suite'] else run['kind']}"]
    model = store.model_by_id(run["model_id"])["name"] if run["model_id"] else None
    server = store.server_by_id(run["server_id"]) if run["server_id"] else None
    if model or server:
        bits.append(f"model {model or '-'} on {server['name'] + ' (' + server['kind'] + ')' if server else '-'}")
    if arm:
        cfg = run["config"] or {}
        bits.append(f"arm {arm['label']} (repeat {cfg.get('repeat', '-')}, seed {cfg.get('seed', '-')})")
    took = f", took {run['ended_at'] - run['started_at']:.1f} s" if run["ended_at"] else ""
    return f"{', '.join(bits)}: status {run['status']}{took}. Files: {', '.join(files)}."


def _readme(store, name, runs, arms, experiment, slices, missing, run_files):
    lines = [f"# Bundle {name}", ""]
    if experiment:
        lines += [f"Experiment {experiment['id']}: {experiment['question']} Seed {experiment['seed']}, suites "
                  f"{', '.join(experiment['suites'])}, repeats {json.dumps(experiment['repeats'])}.", ""]
        lines += [f"- Arm {a['label']}: profile {a['profile']}, changes {json.dumps(a['changes'])}."
                  for a in arms.values()]
        lines.append("")
    lines += [f"This bundle holds {len(runs)} run(s). Times in the files are unix seconds.", ""]
    lines += [f"- {_run_line(store, r, arms.get(r['arm_id']), run_files[r['id']])}" for r in runs]
    lines += ["", "## Files", "",
              "- `predictions.csv`: one row per stored quality sample (columns: " + ", ".join(PREDICTION_COLUMNS) +
              "). The failure class column is empty: no failure classes are stored yet.",
              "- `runs/<id>/run.json`: the run's manifest. `server.log`: its log lines as `+seconds [source/stream] "
              "text`. `telemetry.csv`: the app's sampler ticks. `idle_reading.json`: the machine with the server "
              "stopped. `samples.csv`: a speed run's request timings. `requests.jsonl`: the request proxy's log, when "
              "the run had one. `inspect/`: inspect logs. `trial/`: a trial's folder copies and workspace."]
    for file, (source, rows) in slices.items():
        lines.append(f"- `{file}`: {rows} row(s) of {source.name} covering the runs' minutes, with its header.")
    if not slices:
        lines.append("- No `hwinfo.csv`: no HWiNFO slice could be cut.")
    lines += [f"- Note: {m}." for m in missing]
    return "\n".join(lines) + "\n"


def put_in_place(temp, final, old):
    """(Public: the research inbox uses it too.) Rename `temp` to `final`; an existing `final` is moved to `old` first
    and put back if the rename fails."""
    had_old = final.exists()
    if had_old:
        os.replace(final, old)
    try:
        os.replace(temp, final)
    except BaseException:
        if had_old:
            os.replace(old, final)
        raise
    shutil.rmtree(old, ignore_errors=True)


def bundle_runs(store, run_ids, name, experiment_id=None, sessions=False, root=None, extra=None):
    """Write the bundle `name` of the runs `run_ids` (and, with `experiment_id`, that experiment's record) under
    `bundles/` (or under `root`): its folder; `extra` is {name: source file} to add. A trial's session log joins
    only with `sessions`. An older bundle of the same name is replaced."""
    runs = [store.run(i) for i in run_ids]
    experiment = store.experiment(experiment_id) if experiment_id else None
    arms = {a["id"]: a for a in store.arms(experiment_id)} if experiment else {}
    arms.update({r["arm_id"]: store.arm(r["arm_id"]) for r in runs if r["arm_id"] and r["arm_id"] not in arms})
    root = Path(root) if root else bundles_dir()
    root.mkdir(parents=True, exist_ok=True)
    for stale in (*glob.glob(str(root / f".{glob.escape(name)}.*.tmp")),
                  *glob.glob(str(root / f".{glob.escape(name)}.*.old"))):  # left by a run that was killed
        shutil.rmtree(stale, ignore_errors=True)
    final, temp = root / name, root / f".{name}.{os.getpid()}.tmp"
    old = root / f".{name}.{os.getpid()}.old"
    temp.mkdir()
    try:
        prediction_rows, run_files, missing = [], {}, []
        for run in runs:
            arm_label = (arms.get(run["arm_id"]) or {}).get("label", "")
            run_files[run["id"]], rows, lacks = _bundle_one_run(store, run, temp, arm_label, sessions)
            prediction_rows += rows
            missing += lacks
        _write_csv(temp / "predictions.csv", PREDICTION_COLUMNS, prediction_rows)
        if experiment:
            _write_json(temp / "experiment.json", {"experiment": experiment, "arms": list(arms.values())})
        slices, hwinfo_missing = _hwinfo_slices(store, runs, temp)
        (temp / "README.md").write_text(
            _readme(store, name, runs, arms, experiment, slices, missing + hwinfo_missing, run_files),
            encoding="utf-8")
        for rel, source in (extra or {}).items():  # files a caller adds (the research inbox: a loop's session list)
            shutil.copy2(source, temp / rel)
        put_in_place(temp, final, old)
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    return final


def bundle_run(store, run_id, sessions=False):
    """The bundle of one run (a trial's run included): `bundles/run-<id>`."""
    if store.run(run_id) is None:
        raise FileNotFoundError(f"no run {run_id}")
    return bundle_runs(store, [run_id], f"run-{run_id}", sessions=sessions)


def bundle_experiment(store, experiment_id, sessions=False):
    """The bundle of an experiment: its runs and its record, `bundles/experiment-<id>`."""
    if store.experiment(experiment_id) is None:
        raise FileNotFoundError(f"no experiment {experiment_id}")
    return bundle_runs(store, store.runs_of_experiment(experiment_id), f"experiment-{experiment_id}",
                       experiment_id=experiment_id, sessions=sessions)
