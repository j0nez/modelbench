"""The Overview page (ticket 17) without the UI: every model x config x machine, how it did in each suite, the best
config per suite and per test, and the most balanced one.

A config is a run's profile; a run queued without one is its server, ctx and extra flags; a sweep's run is its base
profile with the swept value. Each config shows its latest done run per suite, and only runs of one suite version
(everything the suite set: tests, limits, lengths, ladder) sit side by side: per suite the version most configs ran
(the newest on a tie). A config that ran the suite only in another version says "other settings".

The balanced score (0-100) is the weighted mean of quality (the mean score over the quality and sessions suites in
view), speed (decode and prefill tok/s at the 4k prompt, each over the best on the page) and needs (VRAM peak + RAM
added + commit added, the least on the page over this one's). A config missing a suite in view isn't ranked overall,
only per suite. On the frontier: no other ranked config is at least as good on all three and better on one.
"""

import json
import statistics

from . import compare, machine, views
from .quality.scoring import PER_SAMPLE

SPEED_AT = 4096  # the prompt size the speed numbers are read at: the ladder's nearest
DEFAULT_WEIGHTS = {"quality": 1.0, "speed": 1.0, "needs": 1.0}
COMPONENTS = tuple(DEFAULT_WEIGHTS)
# a run's config keys that its config (profile, sweep, queue form) sets, not its suite: runs that differ only in these
# ran the same suite version
CONFIG_KEYS = {"profile", "sampler_source", "sampler", "thinking", "system_prompt", "flags", "port", "sweep",
               "sweep_value"}
MEMORY = ("gpu_used_mib", "ram_used_mib_net", "commit_mib_net")
OTHER = "other settings"


def suite_version(run):
    """What the suite set for this run, as one comparable string."""
    return json.dumps({k: v for k, v in (run.get("config") or {}).items() if k not in CONFIG_KEYS}, sort_keys=True)


def config_name(run, sweep_settings=None):
    """The run's config: its profile (with a sweep's value), else `server ctx N flags`; then ` · <sampler>` unless the
    sampler is the profile's (UI redesign ticket 10: runs at another sampler are another config)."""
    cfg = run.get("config") or {}
    if cfg.get("profile"):
        setting = (sweep_settings or {}).get(cfg.get("sweep"))
        name = cfg["profile"] + (f" {setting}={cfg.get('sweep_value')}" if setting else "")
    else:
        flags = views.flags_text(cfg.get("flags") or [])
        name = " ".join(filter(None, (run.get("server"), f"ctx {run.get('ctx')}", flags)))
    if cfg.get("sampler_source") in (None, "profile"):
        return name
    return f"{name} · {views.sampler_values(cfg.get('sampler'))}"


def this_machine():
    """This PC's machine label, the machine filter's default (read once per process, about a second the first time)."""
    return machine.facts()["label"]


def machine_of(run):
    return ((run.get("provenance") or {}).get("machine") or {}).get("label") or "unknown"


def _p50(rung, metric):
    return (rung.get(metric) or {}).get("p50")


def _cell(run, kind):
    result = run.get("result") or {}
    cell = {"run": run["id"], "state": "ok", "memory": {f: (result.get("memory") or {}).get(f) for f in MEMORY}}
    if kind == "speed":
        rungs = [r for r in result.get("rungs") or [] if r.get("rung")]
        at = min(rungs, key=lambda r: abs(r["rung"] - SPEED_AT)) if rungs else {}
        cell.update(rung=at.get("rung"), decode=_p50(at, "decode_tps"), prefill=_p50(at, "prefill_tps"),
                    points=[[r["prompt_tokens"], _p50(r, "decode_tps")] for r in rungs
                            if r.get("prompt_tokens") and _p50(r, "decode_tps") is not None])
    else:
        cell.update(score=result.get("score"), tests={t["test"]: t.get("score") for t in result.get("tests") or []})
    return cell


def build(store):
    """{suites: [{name, kind, tests}], units: [{key, model, server, config, machine, runs, cells}]}: every done suite
    run, grouped by model x server x config x machine; per suite a cell from the latest run of its reference version."""
    runs = sorted((r for r in store.runs(limit=1_000_000, status=("done",)) if r["suite"] and r["result"]),
                  key=lambda r: r["id"])
    kinds = {s["name"]: s["kind"] for s in store.suites()}
    sweep_settings = {s["id"]: s["setting"] for s in store.sweeps()}
    units, by_suite = {}, {}
    for run in runs:
        key = (run["model"], run["server"], config_name(run, sweep_settings), machine_of(run))
        unit = units.setdefault(key, {"key": " | ".join(map(str, key)), "model": key[0], "server": key[1],
                                      "config": key[2], "machine": key[3], "runs": [], "cells": {}})
        unit["runs"].append({"id": run["id"], "suite": run["suite"]})
        by_suite.setdefault(run["suite"], {}).setdefault(unit["key"], []).append(run)
    suites = []
    for name in sorted(by_suite, key=lambda n: (kinds.get(n) != "speed", n)):
        kind = kinds.get(name, "quality")
        versions = {}  # version -> (configs that ran it, newest run id)
        for unit_key, unit_runs in by_suite[name].items():
            for run in unit_runs:
                seen = versions.setdefault(suite_version(run), [set(), 0])
                seen[0].add(unit_key)
                seen[1] = max(seen[1], run["id"])
        reference = max(versions, key=lambda v: (len(versions[v][0]), versions[v][1]))
        tests = {}
        for unit in units.values():
            unit_runs = by_suite[name].get(unit["key"])
            if not unit_runs:
                continue
            same = [r for r in unit_runs if suite_version(r) == reference]
            unit["cells"][name] = _cell(same[-1], kind) if same else {"run": unit_runs[-1]["id"], "state": OTHER}
            tests.update(dict.fromkeys(unit["cells"][name].get("tests") or {}))
        suites.append({"name": name, "kind": kind, "tests": list(tests)})
    return {"suites": suites, "units": list(units.values())}


def suite_value(cell, kind, test=None):
    """A done cell's headline number: decode tok/s at 4k for a speed suite, else the score (0..1) of the suite or of
    one test; None for a cell that isn't comparable or has none."""
    if not cell or cell["state"] != "ok":
        return None
    if kind == "speed":
        return cell["decode"]
    return cell["score"] if test is None else cell["tests"].get(test)


def _mean(values):
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def _dominated(a, b):
    """Whether b is at least as good as a everywhere and better somewhere (higher is better)."""
    return all(y >= x for x, y in zip(a, b, strict=True)) and any(y > x for x, y in zip(a, b, strict=True))


def view(data, weights=None, models=(), servers=(), machines=(), suites=()):
    """The rows the filters keep, each with its quality, speed and needs, the scores scaled to the best on the page,
    the balanced score and whether it is on the frontier; best balanced first. An empty filter keeps everything."""
    shown = [s for s in data["suites"] if not suites or s["name"] in suites]
    names = [s["name"] for s in shown]
    rows = []
    for unit in data["units"]:
        cells = {n: unit["cells"][n] for n in names if n in unit["cells"]}
        if not cells or (models and unit["model"] not in models) or (servers and unit["server"] not in servers) or (
                machines and unit["machine"] not in machines):
            continue
        ok = {n: c for n, c in cells.items() if c["state"] == "ok"}
        peaks = {f: max((c["memory"][f] for c in ok.values() if c["memory"][f] is not None), default=None)
                 for f in MEMORY}
        rows.append({**unit, "cells": cells, "complete": len(ok) == len(names),
                     "quality": _mean(c.get("score") for c in ok.values() if "score" in c),
                     "decode": _mean(c.get("decode") for c in ok.values()),
                     "prefill": _mean(c.get("prefill") for c in ok.values()), **peaks,
                     "needs_mib": sum(max(v, 0) for v in peaks.values() if v is not None)
                     if peaks["gpu_used_mib"] is not None else None})

    def best(field, pick=max):
        return pick((r[field] for r in rows if r[field]), default=None)

    top_decode, top_prefill, least = best("decode"), best("prefill"), best("needs_mib", min)
    for r in rows:
        r["speed_score"] = _mean([r["decode"] / top_decode if r["decode"] and top_decode else None,
                                  r["prefill"] / top_prefill if r["prefill"] and top_prefill else None])
        r["needs_score"] = least / r["needs_mib"] if r["needs_mib"] and least else None
        r["values"] = {"quality": r["quality"], "speed": r["speed_score"], "needs": r["needs_score"]}

    kinds = {s["kind"] for s in shown}
    components = [c for c, there in (("quality", bool(kinds - {"speed"})), ("speed", "speed" in kinds),
                                     ("needs", any(r["needs_score"] is not None for r in rows))) if there]
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    total = sum(w[c] for c in components)
    if total <= 0:  # every weight at 0: equal weights
        w, total = dict.fromkeys(COMPONENTS, 1.0), len(components)
    ranked = []
    for r in rows:
        r["balanced"] = r["frontier"] = None
        if components and r["complete"] and all(r["values"][c] is not None for c in components):
            r["balanced"] = 100 * sum(w[c] * r["values"][c] for c in components) / total
            ranked.append(r)
    for r in ranked:
        mine = [r["values"][c] for c in components]
        r["frontier"] = not any(_dominated(mine, [o["values"][c] for c in components]) for o in ranked if o is not r)
    for suite in shown:
        tops = [(v, r["cells"][suite["name"]]["run"]) for r in rows
                if (v := suite_value(r["cells"].get(suite["name"]), suite["kind"])) is not None]
        top = max(tops)[1] if tops else None
        for r in rows:
            cell = r["cells"].get(suite["name"])
            if top is not None and suite_value(cell, suite["kind"]) is not None and cell["run"] != top:
                r.setdefault("vs_top", {})[suite["name"]] = [top, cell["run"]]
    rows.sort(key=lambda r: (r["balanced"] is None, -(r["balanced"] or 0), r["model"], r["config"]))
    return {"suites": shown, "rows": rows, "weights": w, "components": components}


# best for each suite and test

def _who(row, cell, value):
    return {"model": row["model"], "server": row["server"], "config": row["config"], "machine": row["machine"],
            "run": cell["run"], "value": value}


def best_for(store, page):
    """Per suite in view, and per test of a quality suite: the top config, the runner-up, the margin and whether the
    gap is real (compare's paired interval: `better` is a real lead, `no difference` inside the noise), and the runs
    to open in Compare (the runner-up as the reference run). A speed suite ranks by decode tok/s at the 4k prompt."""
    predictions = {}

    def preds(run_id):
        if run_id not in predictions:
            predictions[run_id] = store.predictions(run_id)
        return predictions[run_id]

    def verdict(kind, test, top, runner, rung):
        if kind == "sessions":  # one score per run, no samples to pair
            return "no paired test"
        if kind == "speed":
            deltas = [d for d in compare.paired_deltas(store.samples(runner), store.samples(top))
                      if d["metric"] == "decode_tps" and d["rung"] == rung]
        elif test is None:
            deltas = [d for d in compare.quality_deltas(compare.pooled(preds(runner)), compare.pooled(preds(top)))
                      if d["metric"] == "score"]
        else:
            deltas = [d for d in compare.quality_deltas(preds(runner), preds(top))
                      if d["metric"] == "score" and d["test"] == test]
        return deltas[0]["verdict"] if deltas else "too few pairs"

    out = []
    for suite in page["suites"]:
        name, kind = suite["name"], suite["kind"]
        for test in [None, *suite["tests"]] if kind in PER_SAMPLE else [None]:
            ranked = []
            for row in page["rows"]:
                cell = row["cells"].get(name)
                if (value := suite_value(cell, kind, test)) is not None:
                    ranked.append((value, row, cell))
            if not ranked:
                continue
            ranked.sort(key=lambda x: -x[0])
            (value, row, cell), runner = ranked[0], ranked[1] if len(ranked) > 1 else None
            entry = {"suite": name, "test": test, "kind": kind, "top": _who(row, cell, value), "runner_up": None,
                     "margin": None, "pct": None, "verdict": "only one config", "compare": None}
            if runner:
                r_value, r_row, r_cell = runner
                entry.update(runner_up=_who(r_row, r_cell, r_value), margin=value - r_value,
                             pct=100 * (value - r_value) / r_value if r_value else None,
                             verdict=verdict(kind, test, cell["run"], r_cell["run"], cell.get("rung")),
                             compare=[r_cell["run"], cell["run"]])
            out.append(entry)
    return out


# charts

def _frontier_2d(points):
    """The points no other beats on both decode and quality, by decode."""
    keep = [p for p in points if not any(_dominated([p["decode"], p["quality"]], [o["decode"], o["quality"]])
                                         for o in points)]
    return sorted(keep, key=lambda p: p["decode"])


def charts(page):
    """What the Overview's charts draw: score against decode speed per config (bubble: needs in GiB) with the frontier
    line, per suite each model's best config, and per model its fastest config's decode by prompt tokens."""
    rows = page["rows"]
    scatter = [{"model": r["model"], "config": r["config"], "server": r["server"], "machine": r["machine"],
                "decode": r["decode"], "quality": 100 * r["quality"],
                "needs_gib": None if r["needs_mib"] is None else r["needs_mib"] / 1024, "frontier": r["frontier"]}
               for r in rows if r["decode"] is not None and r["quality"] is not None]
    bars = []
    for suite in page["suites"]:
        best = {}
        for r in rows:
            value = suite_value(r["cells"].get(suite["name"]), suite["kind"])
            if value is not None and suite["kind"] != "speed":
                value *= 100
            if value is not None and (r["model"] not in best or value > best[r["model"]][0]):
                best[r["model"]] = (value, r["config"])
        models = sorted(best)
        bars.append({"suite": suite["name"], "kind": suite["kind"], "models": models,
                     "values": [best[m][0] for m in models], "configs": [best[m][1] for m in models]})
    speed = next((s["name"] for s in page["suites"] if s["kind"] == "speed"), None)
    fastest = {}
    for r in rows:
        cell = r["cells"].get(speed) if speed else None
        if cell and cell["state"] == "ok" and cell["decode"] is not None and (
                r["model"] not in fastest or cell["decode"] > fastest[r["model"]][0]):
            fastest[r["model"]] = (cell["decode"], r["config"], cell["points"])
    by_ctx = [{"model": m, "config": c, "points": p} for m, (_, c, p) in sorted(fastest.items())]
    return {"scatter": scatter, "frontier": _frontier_2d(scatter), "bars": bars, "by_ctx": by_ctx}
