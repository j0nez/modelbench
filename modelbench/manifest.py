"""The run manifest: `<MODELBENCH_HOME>/runs/<id>/run.json`, the record of a run that names everything it used (model,
server, command, profile, suite, machine) and where its logs and readings are, so an agent finds them without
querying the database.

One builder, `build`, makes it from the run's database row and the files beside it; the run's start, its end and the
backfill of older runs all use it. A run's manifest is written when it starts and again when it ends, however it
ends (done, failed, cancelled, memory abort). A field the record could not know of a finished run is `null`, and
`unknown` says why. Written atomically: temp file, then `os.replace`.
"""

import json
import logging
import os
import threading
from datetime import UTC, datetime
from pathlib import Path

from . import config, hwinfo, proxy

SCHEMA = 1
NAME = "run.json"
UNFINISHED = ("queued", "running")
START_FIELDS = ("ram_pct", "ram_used_mib", "commit_mib", "gpu_used_mib", "gpu_total_mib")

log = logging.getLogger(__name__)


def path(run_id):
    return config.run_dir(run_id) / NAME


def _time(t):
    if t is None:
        return None
    moment = datetime.fromtimestamp(t, UTC)
    return {"utc": moment.isoformat(timespec="seconds").replace("+00:00", "Z"),
            "local": moment.astimezone().isoformat(timespec="seconds")}


def _hwinfo(store, run):
    """(span, why not): the rows of the HWiNFO log attached to the run (else the newest) that cover the run, as
    `hwinfo.attach` takes them."""
    pattern = store.setting("hwinfo_pattern", hwinfo.PATTERN)
    attached = store.hwinfo(run["id"])
    log_file = Path(attached[0]["source"]) if attached else hwinfo.newest(pattern)
    if log_file is None:
        return None, f"no HWiNFO log matches {pattern}"
    try:
        found = hwinfo.span(run, log_file)
    except OSError as exc:
        return None, f"{log_file.name} can't be read: {exc}"
    return found, None if found else f"{log_file.name} has no row of this run's minutes"


def build(store, run_id, backfilled=False):
    """The manifest of a run as its database row and files say now."""
    run = store.run(run_id)
    prov, result = run["provenance"] or {}, run["result"] or {}
    finished = run["status"] not in UNFINISHED
    unknown = {}

    def need(field, value, reason):
        if finished and value in (None, "", {}, []):
            unknown[field] = reason
        return value

    model_row = store.model_by_id(run["model_id"]) if run["model_id"] else None
    server_row = store.server_by_id(run["server_id"]) if run["server_id"] else None
    model = prov.get("model") or (store.model_provenance(model_row) if model_row else {})
    server = prov.get("server") or {}
    out = {"schema": SCHEMA,
           "run": {"id": run_id, "kind": run["kind"], "status": run["status"],
                   "end_reason": result.get("end") or run["status"] if finished else None,
                   "error": run["error"], "exit_code": run["exit_code"], "backfilled": backfilled}}
    out["model"] = {"id": run["model_id"], "name": model_row and model_row["name"], "path": model.get("path"),
                    "sha256": need("model.sha256", model.get("sha256"),
                                   "the model was never hashed, or its file changed since (`modelbench hash`)"),
                    "size_bytes": model.get("size_bytes"), "quant": model.get("quant")}
    out["server"] = {"id": run["server_id"], "name": server_row and server_row["name"],
                     "kind": server_row and server_row["kind"], "exe": server.get("exe") or
                     (server_row and server_row["exe"]),
                     "version": need("server.version", server.get("version"), "the run recorded no server version")}
    out["command"] = need("command", run["command"], "the run recorded no command")
    out["ctx"] = run["ctx"]
    profile = (run["config"] or {}).get("profile")
    out["profile"] = profile and {"name": profile, "version": None}
    suite = store.suite(run["suite"]) if run["suite"] else None
    out["suite"] = suite and {"name": suite["name"], "kind": suite["kind"], "version": None}
    if profile:
        unknown["profile.version"] = "profiles carry no version yet"
    if suite:
        unknown["suite.version"] = "suites carry no version yet"
    exp = store.experiment(run["experiment_id"]) if run["experiment_id"] else None
    arm = store.arm(run["arm_id"]) if run["arm_id"] else None
    out["experiment"] = exp and {"id": exp["id"], "question": exp["question"], "origin": exp["origin"],
                                 "show": f"modelbench experiment show {exp['id']}"}
    out["arm"] = arm and {"id": arm["id"], "label": arm["label"], "profile": arm["profile"],
                          "changes": arm["changes"], "repeat": run["config"].get("repeat"),
                          "seed": run["config"].get("seed")}
    out["baseline_version"] = None
    out["machine"] = need("machine", prov.get("machine"), "the run recorded no machine (before ticket 11)")
    ready = run["started_at"] + run["ready_s"] if run["ready_s"] is not None else None
    out["times"] = {"started": _time(run["started_at"]), "ready": need("times.ready", _time(ready),
                    "the server never became ready, or the run has no server to wait for"),
                    "ended": _time(run["ended_at"])}
    span, why = (_hwinfo(store, run) if finished and run["ended_at"] else (None, None))
    out["hwinfo"] = span
    if finished and span is None:
        unknown["hwinfo"] = why
    first = store.first_telemetry(run_id)
    out["at_start"] = need("at_start", first and {k: first[k] for k in START_FIELDS if first.get(k) is not None},
                           "no telemetry was stored for this run")
    out["idle_reading"] = need("idle_reading", run["idle_reading"], "no idle reading was taken")
    out["result"] = (need("result", result, "the run stored no result") if run["kind"] in ("suite", "bench")
                     else result or None)
    inspect = [(config.home() / "inspect" / name).as_posix() for name in result.get("logs") or []]
    out["logs"] = {"server_log": {"in": "database", "lines": store.line_count(run_id),
                                  "show": f"modelbench log {run_id}"},
                   "inspect": inspect, "request_proxy": _proxy_log(run_id)}
    if finished and run["kind"] == "suite" and out["logs"]["request_proxy"] is None:
        unknown["request_proxy"] = ("no request went through the request proxy (a run before ticket 04, or it "
                                    "ended first)")
    if run["kind"] == "trial":
        out["trial"] = _trial(run)
    out["unknown"] = unknown
    return out


def _trial(run):
    """A trial's part (ticket 22): its folder, what it was queued with, and the copies it ran with, each with its
    hash (`copies.json` in the trial folder, once the trial has started)."""
    cfg, folder = run["config"] or {}, config.trial_dir(run["id"])
    copies, state = folder / "copies.json", folder / "trial.json"
    return {"folder": folder.as_posix(), "brief": cfg.get("brief"), "workflow": cfg.get("workflow"),
            "profile": cfg.get("profile"), "arm": cfg.get("arm"), "notes": cfg.get("notes"), "tags": cfg.get("tags"),
            "network": cfg.get("network"), "network_mark": proxy.network_mark(cfg.get("network")),
            "time_limit_s": cfg.get("time_limit_s"),
            "copies": json.loads(copies.read_text(encoding="utf-8")) if copies.exists() else None,
            "server_run": (run["result"] or {}).get("server_run"),
            "state": json.loads(state.read_text(encoding="utf-8")).get("status") if state.exists() else None,
            "where": {"workspace": "workspace", "sessions": "sessions", "terminal_log": "terminal.log",
                      "requests": proxy.FILE, "network_log": proxy.NETWORK_FILE, "isolation": "isolation.json",
                      "intervened": "intervened.jsonl"}}


def _proxy_log(run_id):
    """Where the run's request proxy log is and how many requests it holds, or None when it has none."""
    file = proxy.log_path(run_id)
    if not file.exists():
        return None
    return {"file": file.as_posix(), "requests": len(proxy.read_log(file)), "show": f"modelbench requests {run_id}"}


def write(store, run_id, backfilled=False):
    """Build the run's manifest and put it in the run's folder, atomically: its path."""
    target = path(run_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f"{NAME}.{os.getpid()}.{threading.get_ident()}.tmp")
    temp.write_text(json.dumps(build(store, run_id, backfilled), indent=2, ensure_ascii=False, default=str) + "\n",
                    encoding="utf-8")
    os.replace(temp, target)
    return target


def record(store, run_id):
    """`write` for a run's start and end: a manifest that can't be written never stops or hides the run."""
    try:
        write(store, run_id)
    except Exception:  # noqa: BLE001 - whatever it is, the run's own result matters more
        log.warning("run %s: no manifest written", run_id, exc_info=True)


def load(store, run_id):
    """The run's manifest from its file, or one built now when it has none."""
    try:
        return json.loads(path(run_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return build(store, run_id)


def backfill(store):
    """Write a manifest for every finished run that has none, from the database: (written, kept). A run's own
    manifest, live or from an earlier backfill, is left as it is, so a second call writes nothing."""
    written = kept = 0
    for row in store.db.execute("SELECT id, status FROM runs ORDER BY id").fetchall():
        if row["status"] in UNFINISHED:
            continue
        if path(row["id"]).exists():
            kept += 1
        else:
            write(store, row["id"], backfilled=True)
            written += 1
    return written, kept
