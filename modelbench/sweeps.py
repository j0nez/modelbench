"""Sweeps (ticket 16): one setting of a base profile over several values, to find a model's best config.

A sweep queues one run per value and suite, value by value in the order given, each a run from the base profile with
that one value changed (`profiles.enqueue_profile`) and tagged `config.sweep` / `config.sweep_value`. One setting at a
time on purpose: two at once multiply the runs and hide which one helped. The sweep keeps the base profile's values
as they were, so "save the best as a profile" copies those, whatever the profile became since.

Its result is a row per value: decode and prefill tok/s and the quality score, each a mean with its 95 % interval, and
the memory peaks. Per metric the best value is marked, with the values whose interval overlaps the best's: "no real
difference" between them. A value whose run the memory guard stopped "doesn't fit" and is never best.
"""

import re
import statistics
from dataclasses import dataclass

from . import compare, profiles, request
from .quality.scoring import PER_SAMPLE, stopped
from .runs import RunError


@dataclass(frozen=True)
class Sweepable:
    """A setting a sweep can vary: where it lives in a profile, the values the form offers first, and llama-bench's
    flag for it when it only changes speed (llama-bench sweeps those itself, much faster)."""
    label: str
    where: str              # ctx | start | kv | sampler
    kind: str = "number"    # number | choice | switch, as profiles.Setting's
    presets: tuple = ()
    bench: str | None = None

    @property
    def speed_only(self):
        return self.bench is not None


PRESETS = {"ctx": ("8192", "16384", "32768"), "n_cpu_moe": ("20", "26", "32"), "kv_cache": ("q8_0", "f16"),
           "temperature": ("0", "0.6", "1.0")}
LLAMA_BATCHES = ("256", "512", "1024")
# llama.cpp start settings that change speed only -> llama-bench's flag for them
BENCH = {"ngl": "-ngl", "n_cpu_moe": "-ncmoe", "kv_cache": "-ctk", "cache_type_k": "-ctk", "cache_type_v": "-ctv",
         "flash_attn": "-fa", "batch": "-b", "ubatch": "-ub", "threads": "-t"}
DOES_NOT_FIT = "doesn't fit"
# metric -> True when higher is better
METRICS = {"decode_tps": True, "prefill_tps": True, "score": True, "vram_mib": False, "ram_mib": False,
           "commit_mib": False}
MEMORY = {"vram_mib": "gpu_used_mib", "ram_mib": "ram_used_mib", "commit_mib": "commit_mib"}
SAME_MEMORY = 0.05  # one reading per run, no interval: peaks this close to the lowest are no real difference


def settings(kind):
    """The settings a sweep on a `kind` server can vary, by key, in the order the form lists them."""
    out = {"ctx": Sweepable("context (ctx)", "ctx", presets=PRESETS["ctx"])}
    llama = kind == "llamacpp"
    for key, s in profiles.START.get(kind, {}).items():
        if llama and key == "cache_type_k":
            out["kv_cache"] = Sweepable("KV cache K and V", "kv", "choice", PRESETS["kv_cache"], BENCH["kv_cache"])
        presets = PRESETS.get(key) or (LLAMA_BATCHES if llama and key in ("batch", "ubatch") else
                                       ("on", "off") if s.kind == "switch" else tuple(map(str, s.values)))
        out[key] = Sweepable(s.label, "start", s.kind, presets, BENCH.get(key) if llama else None)
    for key in request.SAMPLER:
        out[key] = Sweepable(key, "sampler", presets=PRESETS.get(key, ()))
    return out


def _setting(kind, key):
    known = settings(kind)
    if key not in known:
        raise ValueError(f"{key}: not a setting a sweep on a {kind} server varies (its settings: {', '.join(known)})")
    return known[key]


def parse_value(key, sweepable, text):
    """A value as the owner typed it, as the profile holds it: ctx takes `16k`, a switch on/off."""
    text = str(text).strip()
    try:
        if sweepable.kind == "choice":
            return text
        if sweepable.kind == "switch":
            return {"on": True, "off": False}[text.lower()]
        if sweepable.where == "ctx" and text.lower().endswith("k"):
            return int(text[:-1]) * 1024
        if sweepable.where == "sampler" and not request.SAMPLER[key][2]:
            value = float(text)
            return int(value) if value.is_integer() and "." not in text else value
        return int(text)
    except (ValueError, KeyError):
        raise ValueError(f"{key}: {text!r} is not one of its values") from None


def apply(profile, key, sweepable, value):
    """A copy of `profile` with the one setting at `value`."""
    if sweepable.where == "ctx":
        return {**profile, "ctx": value}
    if sweepable.where == "kv":
        return {**profile, "start": {**profile["start"], "cache_type_k": value, "cache_type_v": value}}
    return {**profile, sweepable.where: {**profile[sweepable.where], key: value}}


def queue(store, profile_name, key, values, suites):
    """Queue a sweep: per value, in the order given, one run of each suite from the profile with `key` at that value;
    the sweep's id. Every value is checked first: a bad one queues nothing."""
    profile = store.profile(profile_name)
    if profile is None:
        raise RunError(f"no profile {profile_name!r}; `modelbench profiles` lists them")
    sweepable = _setting(profile["server_kind"], key)
    parsed = [parse_value(key, sweepable, v) for v in values]
    if not parsed:
        raise ValueError("values: one or more to sweep")
    if len(set(map(str, parsed))) < len(parsed):
        raise ValueError("values: each value once")
    if not suites:
        raise ValueError("suites: one or more to run per value")
    for name in suites:
        suite = store.suite(name)
        if suite is None:
            raise RunError(f"no suite {name!r}; `modelbench suites` lists them")
        if sweepable.where == "sampler" and suite["config"].get("sampler"):  # the pin beats the profile's
            raise RunError(f"suite {name!r} pins its sampler, so a sweep over {key} would run it the same each time")
    variants = [apply(profile, key, sweepable, v) for v in parsed]
    for value, variant in zip(parsed, variants, strict=True):
        try:
            profiles.check(variant)
        except ValueError as exc:
            raise ValueError(f"{key} {value}: {exc}") from exc
    store.db.execute("BEGIN")
    try:
        sweep_id = store.add_sweep(profile, key, parsed, list(suites))
        for value, variant in zip(parsed, variants, strict=True):
            for name in suites:
                profiles.enqueue_profile(store, name, variant, keep_ctx=sweepable.where == "ctx", sweep=sweep_id,
                                         sweep_value=value)
    except BaseException:
        store.db.execute("ROLLBACK")
        raise
    store.db.execute("COMMIT")
    return sweep_id


def bench_command(sweep, server="llama-bench"):
    """The `modelbench bench` command line that runs a llama.cpp sweep of a speed-only setting through llama-bench in
    one go (its comma lists), with the base profile's other speed-only settings; None when llama-bench can't."""
    base = sweep["base"]
    if base["server_kind"] != "llamacpp" or not settings("llamacpp")[sweep["setting"]].speed_only:
        return None
    start = apply(base, sweep["setting"], settings("llamacpp")[sweep["setting"]],
                  ",".join(map(str, sweep["values"])))["start"]
    flags = [arg for k, v in start.items() if k in BENCH for arg in (BENCH[k], str(v))]
    return ["modelbench", "bench", base["model"], "--server", server, "--", *flags]


# the result

def _stat(values):
    """{mean, ci (None under two values), n} of `values`, or None when there are none."""
    values = list(values)
    if not values:
        return None
    return {"mean": statistics.fmean(values), "ci": compare.t_interval(values) if len(values) > 1 else None,
            "n": len(values)}


def _speed(store, runs, metric):
    """Per repetition of each speed run the mean over the prompt sizes: the prompt size's own speed is no noise."""
    by_rep = {}
    for run in runs:
        for (_, rep), s in compare.measured(store.samples(run["id"])).items():
            if s[metric] is not None:
                by_rep.setdefault((run["id"], rep), []).append(s[metric])
    return [statistics.fmean(v) for v in by_rep.values()]


def _state(runs):
    statuses = {r["status"] for r in runs}
    for state in ("aborted-memory", "running", "queued", "failed", "interrupted", "cancelled"):
        if state in statuses:
            return DOES_NOT_FIT if state == "aborted-memory" else state
    return "done" if runs else "not queued"


def _value_row(store, value, runs):
    done = [r for r in runs if r["status"] == "done"]
    kinds = {r["id"]: (store.suite(r["suite"]) or {}).get("kind") for r in runs}
    speed = [r for r in done if kinds[r["id"]] == "speed"]
    scored = [p["value"] for r in done if kinds[r["id"]] in PER_SAMPLE for p in store.predictions(r["id"])
              if p["value"] is not None and not stopped(p)]
    scored += [r["result"]["score"] for r in done if kinds[r["id"]] == "sessions"  # a sessions run: one score each
               and (r.get("result") or {}).get("score") is not None]
    peaks = {m: max((v for r in runs if (v := ((r.get("result") or {}).get("memory") or {}).get(f)) is not None),
                    default=None) for m, f in MEMORY.items()}
    state = _state(runs)
    note = next((r["error"] for r in runs if r["status"] != "done" and r.get("error")), None)
    return {"value": value, "state": state, "note": note,
            "runs": [{"id": r["id"], "suite": r["suite"], "status": r["status"]} for r in runs],
            "decode_tps": _stat(_speed(store, speed, "decode_tps")),
            "prefill_tps": _stat(_speed(store, speed, "prefill_tps")),
            "score": _stat(scored), **peaks}


def _mean(row, metric):
    value = row[metric]
    return value["mean"] if isinstance(value, dict) else value


def _best(rows, metric, higher_better):
    """The best value of a metric among the values that ran, and the values no real difference apart from it."""
    ran = [r for r in rows if r["state"] == "done" and r[metric] is not None]
    if not ran:
        return None
    pick = max if higher_better else min
    best = pick(ran, key=lambda r: _mean(r, metric))
    if len(ran) == 1:
        return {"value": best["value"], "tied": [best["value"]], "verdict": "only one value"}
    if metric in MEMORY:
        b = best[metric]
        tied = [r["value"] for r in ran if abs(r[metric] - b) <= SAME_MEMORY * b]
    elif any(r[metric]["ci"] is None for r in ran):
        return {"value": best["value"], "tied": [best["value"]], "verdict": "too few repetitions to tell"}
    else:
        lo, hi = best[metric]["ci"]
        tied = [r["value"] for r in ran if r[metric]["ci"][0] <= hi and r[metric]["ci"][1] >= lo]
    return {"value": best["value"], "tied": tied, "verdict": "no real difference" if len(tied) > 1 else "best"}


def result(store, sweep_id):
    """The sweep's result: {sweep, rows (one per value, in its order), best (per metric: value, tied, verdict)}."""
    sweep = store.sweep(sweep_id)
    ids = store.runs_of_sweep(sweep_id)
    runs = sorted(store.runs(limit=max(len(ids), 1), ids=ids), key=lambda r: r["id"]) if ids else []
    rows = [_value_row(store, v, [r for r in runs if r["config"].get("sweep_value") == v]) for v in sweep["values"]]
    best = {m: b for m, higher in METRICS.items() if (b := _best(rows, m, higher))}
    return {"sweep": sweep, "rows": rows, "best": best}


def saved_name(sweep, value):
    """The name "save as a profile" offers: the base's with the setting and value (`9b-brain-ubatch-1024`)."""
    name = re.sub(r"[^A-Za-z0-9._-]", "-", f"{sweep['profile']}-{sweep['setting']}-{value}")
    return name[:40]


def save_profile(store, sweep_id, value, name=None):
    """A new profile: the sweep's base as it was, with the setting at `value`; the profile."""
    sweep = store.sweep(sweep_id)
    if value not in sweep["values"]:
        raise ValueError(f"{value!r} is not one of the sweep's values")
    base = sweep["base"]
    variant = apply(base, sweep["setting"], _setting(base["server_kind"], sweep["setting"]), value)
    return store.add_profile(name or saved_name(sweep, value), base["server"], base["model"], ctx=variant["ctx"],
                             start=variant["start"], flags=variant["flags"], sampler=variant["sampler"],
                             thinking=variant["thinking"], system_prompt=variant["system_prompt"],
                             notes=f"sweep #{sweep_id}: {base['name']} with {sweep['setting']} {value}")
