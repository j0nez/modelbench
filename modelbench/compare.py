"""A reference run against 1-3 others, shaped for the Compare page without the UI.

Per prompt size and metric, each run's samples are aligned with the reference run's by (prompt size, repetition); the
delta is the mean of the paired differences. A paired t interval (95 %) of that mean that holds 0 makes it
"no difference":
a gain inside the noise is not a gain. With the suite's few repetitions a t interval is honest where a bootstrap is
not (three differences of one sign always bootstrap to "better").
"""

import csv
import io
import json
import statistics

from . import views
from .quality import sessions, workflow
from .quality.scoring import stopped

# two-sided 95 % quantiles of Student's t by degrees of freedom (pairs - 1); past the table, the normal's 1.96
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       12: 2.179, 15: 2.131, 20: 2.086, 30: 2.042}
# sample metric -> True when higher is better
SAMPLE_METRICS = {"decode_tps": True, "prefill_tps": True, "ttft_ms": False, "ttst_ms": False, "e2e_ms": False,
                  "itl_p50_ms": False, "itl_p99_ms": False}
# load time and memory peaks: one value per run, so a delta without an interval
RUN_METRICS = ("load_s", "ram_used_mib", "ram_used_mib_net", "commit_mib", "commit_mib_net", "gpu_used_mib",
               "proc_dedicated_mib", "proc_shared_mib")
# memory over time: telemetry field -> chart title
MEMORY_SERIES = {"ram_used_mib": "RAM used", "commit_mib": "Commit", "gpu_used_mib": "VRAM (card)",
                 "adapter_shared_mib": "Shared GPU memory"}
PERCENTILE_KEYS = ("p50", "p90", "p95", "p99")


def measured(samples):
    """{(rung, rep): sample} of the requests that count: no warmup, no error, no prompt cache."""
    return {(s["rung"], s["rep"]): s for s in samples if not s["warmup"] and not s["error"] and not s["nonconforming"]}


def t_interval(diffs):
    """The paired t 95 % interval of the mean of `diffs` (two or more)."""
    df = len(diffs) - 1
    t = next((T95[k] for k in sorted(T95) if k >= df), 1.96)  # the next table row up: a little wider, never narrower
    mean, half = statistics.fmean(diffs), t * statistics.stdev(diffs) / len(diffs) ** 0.5
    return mean - half, mean + half


def _verdict(lo, hi, higher_better):
    """better / worse when the interval lies on one side of 0, else no difference."""
    if lo <= 0 <= hi:
        return "no difference"
    return "better" if (lo > 0) == higher_better else "worse"


def _delta(rung, metric, base, other, pairs=1, ci=None, verdict="one value"):
    return {"rung": rung, "metric": metric, "base": base, "other": other, "delta": other - base,
            "pct": 100 * (other - base) / base if base else None, "pairs": pairs, "ci": ci, "verdict": verdict}


def paired_deltas(base_samples, other_samples):
    """Per (prompt size, metric) the paired delta of `other` against `base`: base and other means over the pairs,
    delta, %, the interval, the number of pairs and the verdict."""
    base, other = measured(base_samples), measured(other_samples)
    keys = sorted(base.keys() & other.keys())
    out = []
    for rung in sorted({k[0] for k in keys}):
        for metric, higher_better in SAMPLE_METRICS.items():
            pairs = [(base[k][metric], other[k][metric]) for k in keys
                     if k[0] == rung and base[k][metric] is not None and other[k][metric] is not None]
            if not pairs:
                continue
            b, o = statistics.fmean(p[0] for p in pairs), statistics.fmean(p[1] for p in pairs)
            if len(pairs) < 2:
                out.append(_delta(rung, metric, b, o, verdict="too few pairs"))
                continue
            ci = t_interval([p[1] - p[0] for p in pairs])
            out.append(_delta(rung, metric, b, o, len(pairs), ci, _verdict(*ci, higher_better)))
    return out


# quality per sample -> (value, True when higher is better)
QUALITY_METRICS = {"score": (lambda p: p["value"], True),
                   "loop_rate": (lambda p: float(((p["metrics"] or {}).get("loop") or {}).get("looped", False)),
                                 False)}


def quality_deltas(base_predictions, other_predictions):
    """Per quality test and metric (score, loop rate) the delta of `other` against `base`, samples paired by
    (test, sample id, epoch), with the same paired t interval and verdict as the speed deltas."""
    def keyed(predictions):
        return {(p["test"], p["sample_id"], p["epoch"]): p for p in predictions
                if p["value"] is not None and not stopped(p)}

    base, other = keyed(base_predictions), keyed(other_predictions)
    keys = sorted(base.keys() & other.keys())
    out = []
    for test in dict.fromkeys(k[0] for k in keys):
        for metric, (value, higher_better) in QUALITY_METRICS.items():
            pairs = [(value(base[k]), value(other[k])) for k in keys if k[0] == test]
            b, o = statistics.fmean(p[0] for p in pairs), statistics.fmean(p[1] for p in pairs)
            if len(pairs) < 2:
                out.append({**_delta(None, metric, b, o, verdict="too few pairs"), "test": test})
                continue
            ci = t_interval([p[1] - p[0] for p in pairs])
            out.append({**_delta(None, metric, b, o, len(pairs), ci, _verdict(*ci, higher_better)), "test": test})
    return out


def pooled(predictions):
    """Every test's predictions as one test, "all tests": the overall score's pairs."""
    return [{**p, "test": "all tests", "sample_id": f"{p['test']}/{p['sample_id']}"} for p in predictions]


def _run_value(run, metric):
    if metric == "load_s":
        return run.get("ready_s")
    return ((run.get("result") or {}).get("memory") or {}).get(metric)


def run_deltas(base, run):
    """Load time and memory peaks against the reference run's."""
    values = [(m, _run_value(base, m), _run_value(run, m)) for m in RUN_METRICS]
    return [_delta(None, m, b, o) for m, b, o in values if b is not None and o is not None]


def slots(run):
    """The server's parallel slots: the last --parallel / -np on its command line (`--parallel=N` too), else 1."""
    command = [part for arg in run.get("command") or [] for part in arg.split("=", 1)]
    value = 1
    for flag, arg in zip(command, command[1:], strict=False):
        if flag in ("--parallel", "-np") and arg.isdigit():
            value = int(arg)
    return value


def spilled(run):
    """Whether the run's VRAM spilled into shared memory (its result's spill check, or its flag)."""
    return bool((run.get("result") or {}).get("spill")) or "spill" in (run.get("flags") or [])


def label(run):
    """How a run is named in every table and chart: a spilled run says so."""
    return f"#{run['id']} {run.get('model')} @ {run.get('server')}" + (" [spill]" if spilled(run) else "")


PROVENANCE = ("model", "sha256", "quant", "server", "build", "backend", "launch", "ctx", "slots", "driver",
              "machine", "sampler")


def provenance(run):
    """The facts that make two runs comparable, one value per PROVENANCE field."""
    prov = run.get("provenance") or {}
    return {"model": run.get("model"), "sha256": (prov.get("model") or {}).get("sha256"),
            "quant": (prov.get("model") or {}).get("quant"), "server": run.get("server"),
            "build": (prov.get("server") or {}).get("version"), "backend": run.get("backend"),
            "launch": views.flags_text((prov.get("launch") or {}).get("flags") or []), "ctx": run.get("ctx"),
            "slots": slots(run), "driver": (prov.get("gpu") or {}).get("driver"),
            "machine": views.machine_label(prov),
            "sampler": _sampler_text(run)}


def _apart(base, run):
    """Why `run` can't be compared with `base`, or None."""
    if "nonconforming" in (run.get("flags") or []):
        return "a prompt cache served part of its prefills (nonconforming): never averaged in"
    if slots(run) != slots(base):
        return f"{slots(run)} slots, the reference run has {slots(base)}"
    if run.get("model") != base.get("model") and _sampler(run) != _sampler(base):
        # a sampler changes each model differently (UI redesign ticket 10); one model's samplers compare
        return (f"another model at another sampler ({_sampler_text(run)}; the reference run: {_sampler_text(base)}): "
                "two models compare only at the same sampler")
    return None


def _sampler(run):
    return (run.get("config") or {}).get("sampler") or {}


def _sampler_text(run):
    return views.sampler_note(run.get("config") or {}) or views.sampler_values(_sampler(run))


def compare(store, base_id, other_ids):
    """The comparison of run `base_id` with `other_ids`: {base, others (each with its deltas), apart (runs not
    compared and why), notes, provenance (a row per field, with the fields that differ), charts}."""
    runs = {r["id"]: r for r in store.runs(ids=[base_id, *other_ids])}
    base = runs[base_id]
    base_samples, base_predictions = store.samples(base_id), store.predictions(base_id)
    others, apart, notes = [], [], []
    if "nonconforming" in (base.get("flags") or []):
        notes.append(f"the reference run #{base_id} is nonconforming: its prompt-cache requests are left out of the "
                     "pairs")
    for i in other_ids:
        run = runs[i]
        if reason := _apart(base, run):
            apart.append({"run_id": i, "reason": reason})
            continue
        if run["ctx"] != base["ctx"]:
            notes.append(f"#{i} ran with context {run['ctx']}, the reference run with {base['ctx']}")
        others.append({"run": run, "label": label(run), "deltas": paired_deltas(base_samples, store.samples(i)),
                       "run_deltas": run_deltas(base, run),
                       "quality": quality_deltas(base_predictions, other_predictions := store.predictions(i)),
                       "quality_overall": quality_deltas(pooled(base_predictions), pooled(other_predictions))})
    shown = [base, *(o["run"] for o in others)]
    rows = [{"field": f, "values": [provenance(r)[f] for r in shown]} for f in PROVENANCE]
    return {"base": {"run": base, "label": label(base)}, "others": others, "apart": apart, "notes": notes,
            "provenance": {"rows": rows, "differs": {r["field"] for r in rows if len(set(map(str, r["values"]))) > 1}},
            "charts": charts(store, shown)}


# the short answer: each compared run against the reference run in a few plain sentences

# metric -> (topic, word when the value went up, word when it went down)
SUMMARY_SPEED = {"decode_tps": ("Writing speed", "faster", "slower"),
                 "prefill_tps": ("Reading speed", "faster", "slower"),
                 "ttft_ms": ("Wait for the first word", "longer", "shorter")}
# run metric -> (topic, unit scale, unit); lower is better for each
SUMMARY_RUN = {"gpu_used_mib": ("VRAM peak (graphics card)", 1 / 1024, "GiB"),
               "ram_used_mib_net": ("RAM the run added", 1 / 1024, "GiB"),
               "load_s": ("Load time", 1, "s")}
VERDICT_WORDS = {"better": "a real difference", "worse": "a real difference",
                 "no difference": "inside the noise: no real difference",
                 "too few pairs": "too few repetitions to tell",
                 "mixed": "better at some prompt sizes, worse at others",
                 "partly better": "a real gain at some prompt sizes, no difference at the others",
                 "partly worse": "a real loss at some prompt sizes, no difference at the others"}


def combined_verdict(verdicts):
    """One verdict from several prompt sizes': better or worse only when every size that tells says so."""
    told = [v for v in verdicts if v in ("better", "worse", "no difference")]
    if not told:
        return "too few pairs"
    if len(set(told)) == 1:
        return told[0]
    if "better" in told and "worse" in told:
        return "mixed"
    return "partly " + ("better" if "better" in told else "worse")


def summary(comparison):
    """Per compared run: [{topic, text, verdict}], the speed metrics over every prompt size, the memory peaks and load
    time, and the overall quality score."""
    out = []
    for other in comparison["others"]:
        lines = []
        for metric, (topic, up, down) in SUMMARY_SPEED.items():
            deltas = [d for d in other["deltas"] if d["metric"] == metric]
            if not deltas:
                continue
            verdict = combined_verdict([d["verdict"] for d in deltas])
            pcts = [d["pct"] for d in deltas if d["pct"] is not None]
            pct = statistics.fmean(pcts) if pcts else 0.0
            size = "1 prompt size" if len(deltas) == 1 else f"{len(deltas)} prompt sizes"
            change = f"{abs(pct):.0f} % {up if pct > 0 else down}" if round(abs(pct)) else "about the same"
            lines.append({"topic": topic, "verdict": verdict,
                          "text": f"{change} on average over {size}: {VERDICT_WORDS[verdict]}"})
        for d in other["run_deltas"]:
            if d["metric"] not in SUMMARY_RUN:
                continue
            topic, scale, unit = SUMMARY_RUN[d["metric"]]
            b, o = d["base"] * scale, d["other"] * scale
            verdict = "worse" if o > b * 1.05 else "better" if o < b * 0.95 else "same"
            lines.append({"topic": topic, "verdict": verdict,
                          "text": f"{b:.1f} → {o:.1f} {unit} ({o - b:+.1f} {unit}; lower is better; one measurement "
                                  "per run, so no noise check)"})
        for d in other.get("quality_overall") or []:
            if d["metric"] != "score":
                continue
            lines.append({"topic": "Quality score (all tests)", "verdict": d["verdict"],
                          "text": f"{100 * d['base']:.0f} % → {100 * d['other']:.0f} % over {d['pairs']} paired "
                                  f"samples: {VERDICT_WORDS.get(d['verdict'], d['verdict'])}"})
        out.append({"label": other["label"], "lines": lines})
    return out


def charts(store, runs):
    """What the charts draw, per run: tok/s by prompt tokens (p50), memory over time (seconds from the first tick
    after the idle reading), TTFT percentiles by prompt size, per test the quality score, its samples and how many
    passed, and the recall score per (length, depth) for the heatmap."""
    by_context, memory, ttft, quality = [], [], [], []
    for run in runs:
        name = label(run)
        rungs = [r for r in (run.get("result") or {}).get("rungs") or [] if r.get("prompt_tokens")]
        by_context.append({"label": name, **{
            key: [[r["prompt_tokens"], r[metric]["p50"]] for r in rungs
                  if (r.get(metric) or {}).get("p50") is not None]
            for key, metric in (("decode", "decode_tps"), ("prefill", "prefill_tps"))}})
        ticks = [t for t in store.telemetry(run["id"]) if t["phase"] != "idle"]
        t0 = ticks[0]["t"] if ticks else 0
        memory.append({"label": name, **{f: [[round(t["t"] - t0, 2), t[f]] for t in ticks if t.get(f) is not None]
                                         for f in MEMORY_SERIES}})
        ttft.append({"label": name, "rungs": [
            {"prompt": r["prompt_tokens"], **{k: (r.get("ttft_ms") or {}).get(k) for k in PERCENTILE_KEYS}}
            for r in rungs]})
        quality.append({"label": name, "tests": {t["test"]: {k: t.get(k) for k in ("score", "n", "passed")}
                                                 for t in (run.get("result") or {}).get("tests") or []},
                        "depth_grid": (run.get("result") or {}).get("depth_grid") or []})
    return {"by_context": by_context, "memory": memory, "ttft": ttft, "quality": quality}


# export

CSV_COLUMNS = ("run", "label", "reference", "prompt", "test", "metric", "base", "other", "delta", "pct", "ci_low",
               "ci_high", "pairs", "verdict")


def _csv(columns, rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v) if isinstance(v, list | dict) else v for k, v in row.items()})
    return out.getvalue()


def to_csv(comparison):
    """The delta table: a row per compared run, prompt size or quality test, and metric (memory and load as rows
    without either)."""
    base_id = comparison["base"]["run"]["id"]
    rows = [{"run": o["run"]["id"], "label": o["label"], "reference": base_id, "prompt": d["rung"],
             "test": d.get("test"), "metric": d["metric"], "base": d["base"], "other": d["other"],
             "delta": d["delta"], "pct": d["pct"],
             "ci_low": d["ci"][0] if d["ci"] else None, "ci_high": d["ci"][1] if d["ci"] else None,
             "pairs": d["pairs"], "verdict": d["verdict"]}
            for o in comparison["others"] for d in (*o["deltas"], *o["run_deltas"], *o["quality"])]
    return _csv(CSV_COLUMNS, rows)


def to_json(comparison):
    return json.dumps(comparison, default=lambda v: sorted(v) if isinstance(v, set) else str(v), indent=1)


def run_json(store, run_id):
    """A run with its samples, quality predictions with their scores, a sessions run's sessions, and telemetry."""
    return json.dumps({"run": store.run(run_id), "samples": store.samples(run_id),
                       "predictions": store.predictions(run_id), "sessions": store.sessions(run_id),
                       "telemetry": store.telemetry(run_id)}, default=str, indent=1)


def run_csv(store, run_id):
    """A run's samples, one row per request (warmups included, marked)."""
    samples = store.samples(run_id)
    return _csv(list(samples[0]) if samples else ["run_id"], samples)


# sessions runs: workflow variants side by side (agentic ticket 04)

MAX_SESSIONS_RUNS = 24
SAME_FACTS = ("project", "model", "server", "sampler")  # what every compared sessions run shares, or it stays apart
VARIANT_KEYS = (*workflow.DEFAULTS, "max_steps", "max_tokens", "session_cap", "session_time_limit_s", "time_cap_s",
                "context_tokens", "thinking", "system_prompt")
COST_KEYS = ("tokens_per_verified", "steps_per_verified", "seconds_per_verified")


def is_sessions(run):
    return "curve" in (run.get("result") or {})


def _same_facts(run):
    cfg = run.get("config") or {}
    return {"project": cfg.get("project"), "model": run.get("model"), "server": run.get("server"),
            "sampler": json.dumps(cfg.get("sampler") or {}, sort_keys=True)}


def _variant(run):
    """The settings that make a sessions run's variant, every key filled in."""
    cfg = {**sessions.DEFAULTS, **(run.get("config") or {})}
    out = {k: cfg.get(k) for k in VARIANT_KEYS}
    if out["fault"] == "none":  # where a fault would fall says nothing of a run without one
        out["fault_session"] = out["fault_step"] = None
    elif out["fault"] != "cut":
        out["fault_step"] = None
    return out


def _without_fault(settings):
    return {k: v for k, v in settings.items() if k not in ("fault", "fault_session", "fault_step")}


def mean_interval(values):
    """(mean, its 95 % t interval) of one variant's runs; the interval is None for fewer than two runs."""
    if not values:
        return None, None
    mean = statistics.fmean(values)
    return mean, (t_interval(values) if len(values) > 1 else None)


def _against(base, other):
    """better / worse when the two variants' intervals don't overlap, "no difference" when they do."""
    if base["interval"] is None or other["interval"] is None:
        return "too few runs"
    (blo, bhi), (lo, hi) = base["interval"], other["interval"]
    if lo > bhi:
        return "better"
    if hi < blo:
        return "worse"
    return "no difference"


def _mean_curve(curves):
    longest = max((len(c) for c in curves), default=0)
    return [round(statistics.fmean(c[i] for c in curves if len(c) > i), 3) for i in range(longest)]


def sessions_variants(store, run_ids):
    """Sessions runs grouped by their variant (the workflow settings and limits), on one project, model, server and
    sampler (the first run's; the others stay apart). Per variant: its runs, the share of all hidden tests passing at
    the end (mean, 95 % interval over its runs), the mean progress curve, cost per verified ticket, the fault's
    recovery; the verdict against the first variant ("no difference" when the intervals overlap); the settings that
    differ between the variants, listed first."""
    found = {r["id"]: r for r in store.runs(ids=list(run_ids))}
    runs = [found[i] for i in run_ids if i in found]
    apart, kept = [], []
    for r in runs:
        if not is_sessions(r):
            apart.append({"run_id": r["id"], "reason": "not a sessions run"})
        elif r["status"] in ("queued", "running"):
            apart.append({"run_id": r["id"], "reason": "still running"})
        elif kept and (differ := [k for k in SAME_FACTS if _same_facts(r)[k] != _same_facts(kept[0])[k]]):
            apart.append({"run_id": r["id"], "reason": f"its {', '.join(differ)} differ from #{kept[0]['id']}'s: "
                                                       "only variants on the same project, model, server and "
                                                       "sampler are compared"})
        else:
            kept.append(r)
    groups = {}
    for r in kept:
        groups.setdefault(json.dumps(_variant(r), sort_keys=True), []).append(r)
    settings = [_variant(rs[0]) for rs in groups.values()]
    differs = [k for k in VARIANT_KEYS if len({json.dumps(s[k]) for s in settings}) > 1]
    variants = []
    for i, (s, members) in enumerate(zip(settings, groups.values(), strict=True)):
        letter = chr(ord("A") + i)  # at most MAX_SESSIONS_RUNS variants
        results = [r["result"] or {} for r in members]
        finals = [x.get("test_score", x.get("score", 0.0)) for x in results]
        curves = [x.get("test_curve") or x.get("curve") or [] for x in results]
        mean, interval = mean_interval(finals)
        fault = [x["fault"] for x in results if x.get("fault")]
        variants.append({
            "letter": letter, "settings": s, "differs": {k: s[k] for k in differs}, "runs": [r["id"] for r in members],
            "labels": [label(r) for r in members], "finals": finals, "mean": mean, "interval": interval,
            "curves": curves, "mean_curve": _mean_curve(curves),
            "cost": {k: mean_interval([x[k] for x in results if x.get(k) is not None])[0] for k in COST_KEYS},
            "fault": {"kind": s["fault"], "session": s["fault_session"],
                      "two_later": mean_interval([f["tests_two_later"] for f in fault
                                                  if f.get("tests_two_later") is not None])[0],
                      "noticed": sum(1 for f in fault if f.get("noticed")), "runs": len(fault)}
            if s["fault"] != "none" else None,
            "leaks": sorted({leak for x in results for leak in x.get("leaks") or []})})
    if variants:
        for v in variants:
            v["verdict"] = "reference" if v is variants[0] else _against(variants[0], v)
            clean = next((c for c in variants if c["fault"] is None
                          and _without_fault(c["settings"]) == _without_fault(v["settings"])), None)
            if v["fault"] and clean:  # recovery: the share two sessions after the fault, against the same variant
                # without it
                at = v["fault"]["session"] + 1  # index of session fault_session + 2
                v["fault"]["without"] = clean["mean_curve"][at] if len(clean["mean_curve"]) > at else None
    told = [v["letter"] for v in variants if v["leaks"]]
    notes = [f"{', '.join(told)} told the agent which of its claims passed the hidden tests (lessons: verified): "
             "their oracle is not as hidden as the others', so read a gain there as partly the oracle's"
             ] if told and len(told) < len(variants) else []
    return {"variants": variants, "differs": differs, "apart": apart, "notes": notes,
            "same": _same_facts(kept[0]) if kept else None}
