"""The quality suite: a queued run starts its server like the speed suite (runs.execute_suite: the idle reading, memory
guard, provenance), then runs inspect_ai against the server's OpenAI-compatible base URL (inspect's
`--model-base-url`), one task per test, one request at a time. inspect's .eval logs stay under
`<MODELBENCH_HOME>/inspect/run-<id>/` (inspect view opens them); each sample's prediction and score go to the database
apart, so `rescore` re-scores a run with the current scorer and no model.

The sampler is the suite's own, the same on every server (top_k, min_p, repeat penalty and DRY sent as llama.cpp's own
fields), or loop rates would rank samplers instead of models; a run queued from a profile may override it (profiles.py)
and then says so. A run's system prompt (from its profile) leads every sample's messages (request.with_system); a
recall sample's stored hash and `reconstruct` cover the sample's own messages without it.

A llama.cpp template that can't take tools (its `/props` `chat_template_caps`) is flagged `template-no-tools`:
llama.cpp then drops `tools` silently.

Recall tests are built once the server is up, at the suite's `lengths` in the server's own tokens (its /tokenize, or
two calibration requests' recorded prompt tokens: `tokens-calibrated`), `per_cell` samples per length and depth.
Queueing raises the run's ctx to fit the longest (`needs_ctx`, worker.enqueue); with a ctx given for the run, a length
that doesn't fit the context with `max_tokens` beside it is skipped (`lengths-skipped`). The result's
`depth_grid` is the score per (length, depth) over the depth-swept tests, the heatmap's data.

`thinking` off asks the server not to think (`chat_template_kwargs.enable_thinking = false`, llama.cpp's Jinja
templates: Qwen3, Qwen3.5 and others read it); a run that still got reasoning back is flagged `thinking-not-off`.
`limit` takes that many samples of a fixed-set test (datasets.pick); recall tests take `per_cell` per length and
depth instead. Samples a stop kept from running (a cancel, the memory guard) are left out of every number.
"""

import math
import re
import statistics
from collections import Counter
from pathlib import Path

from .. import config as app_config
from .. import manifest, request, runs, telemetry
from ..runs import RunError, Stopped
from ..speed import CTX_MARGIN, TokenCounter
from ..store import Store
from . import datasets, exercism, recall, scoring, tasks

DEFAULTS = {"limit": 25, "max_tokens": 2048, "logprobs": False, "lengths": list(recall.LENGTHS),
            "depths": list(recall.DEPTHS), "per_cell": 2, "recall_seed": 1234, "thinking": "on", **tasks.DEFAULTS}
THINKING = request.THINKING
REQUEST_TIMEOUT_S = 1800  # one reply of a thinking model on a streamed MoE can take many minutes
OPENAI_FIELDS = ("temperature", "top_p", "seed", "frequency_penalty", "presence_penalty")


def _whole(value, minimum=1):
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def check_config(config):
    """A quality suite's config as edited, or ValueError naming the bad key."""
    tests = config.get("tests")
    if not tests or not isinstance(tests, list):
        raise ValueError("tests: one or more quality tests")
    unknown = [t for t in tests if t not in datasets.tests()]
    if unknown:
        raise ValueError(f"tests: no test {', '.join(unknown)}; the tests are: {', '.join(datasets.tests())}")
    for key in ("limit", "max_tokens", "max_steps", "max_errors", "sample_time_limit_s", "per_cell", "attempts"):
        if key in config and not _whole(config[key]):
            raise ValueError(f"{key}: a whole number, 1 or more")
    if config.get("edit_format", "whole") not in exercism.EDIT_FORMATS:
        raise ValueError(f"edit_format: {' or '.join(exercism.EDIT_FORMATS)}")
    if config.get("thinking", "on") not in THINKING:
        raise ValueError("thinking: on (the model's default) or off")
    if "recall_seed" in config and not _whole(config["recall_seed"], 0):
        raise ValueError("recall_seed: a whole number")
    lengths, depths = config.get("lengths", [4096]), config.get("depths", [0.5])
    if not lengths or not isinstance(lengths, list) or not all(_whole(n, 256) for n in lengths):
        raise ValueError("lengths: one or more prompt sizes in tokens, 256 or more")
    if not depths or not isinstance(depths, list) or not all(
            isinstance(d, int | float) and not isinstance(d, bool) and 0 <= d <= 1 for d in depths):
        raise ValueError("depths: one or more positions from 0 (the context's start) to 1 (its end)")
    request.check_sampler(config.get("sampler") or {})
    return config


def generate_args(config):
    """inspect's generation settings for a run: the pinned sampler, the reply limit, one request at a time."""
    sampler = config.get("sampler") or {}
    args = {k: sampler[k] for k in OPENAI_FIELDS if k in sampler}
    extra = {**{k: sampler[k] for k in request.LLAMACPP_FIELDS if k in sampler}, **request.thinking_fields(config)}
    if extra:
        args["extra_body"] = extra
    args.update(max_tokens=config.get("max_tokens", DEFAULTS["max_tokens"]), max_connections=1, max_retries=0,
                timeout=REQUEST_TIMEOUT_S)
    if config.get("logprobs"):
        args.update(logprobs=True, top_logprobs=5)
    return args


def template_flags(info):
    """`template-no-tools` when llama.cpp says its chat template can't take tools."""
    caps = (info or {}).get("chat_template_caps") if isinstance(info, dict) else None
    return {"template-no-tools"} if caps and caps.get("supports_tools") is False else set()


def logs_root():
    return app_config.home() / "inspect"


def model_id(name):
    """The model as inspect names it: `openai-api/<service>/<model>`, any OpenAI-compatible server. The name is what
    the request's `model` says, so a server that serves many models gets its own name for it (`qwen3:8b`,
    `qwen/qwen3-8b`)."""
    return "openai-api/modelbench/" + re.sub(r"[^A-Za-z0-9._:/-]", "_", name or "model")


def prompt_tokens(adapter, text):
    """The prompt tokens the server records for one chat request with `text` (a calibration request)."""
    response = adapter.client.post(adapter.base_url + "/chat/completions", timeout=REQUEST_TIMEOUT_S, json={
        "messages": [{"role": "user", "content": text}], "max_tokens": 1, "temperature": 0, "stream": False,
        **adapter.model_fields()})
    response.raise_for_status()
    return (response.json().get("usage") or {}).get("prompt_tokens")


def fitting_lengths(lengths, max_tokens, ctx):
    """The lengths whose prompt fits the context with the reply beside it, and those that don't."""
    fits = [n for n in lengths if n + max_tokens + CTX_MARGIN <= ctx]
    return fits, [n for n in lengths if n not in fits]


def needs_ctx(config):
    """The context the suite's longest prompt needs with its replies beside it: (tokens, that prompt's length), or None
    when no test needs more than a short prompt. A recall test: its longest length and one reply. An edit test: the
    longest exercise and a reply for each of `max_steps` turns (its prompt grows by every turn)."""
    cfg = {**DEFAULTS, **config}
    tests = cfg.get("tests") or []
    needs = []
    if any(datasets.is_sized(t) for t in tests):
        needs.append((max(cfg["lengths"]) + cfg["max_tokens"] + CTX_MARGIN, max(cfg["lengths"])))
    if any(datasets.is_edit(t) for t in tests):
        longest = exercism.LONGEST_EXERCISE_TOKENS
        needs.append((longest + cfg["max_tokens"] * cfg["max_steps"] + CTX_MARGIN, longest))
    return max(needs, default=None)


def server_ctx(info, launch_ctx):
    """The context the server says it runs (llama.cpp's /props), else the one it was started with."""
    n_ctx = ((info or {}).get("default_generation_settings") or {}).get("n_ctx") if isinstance(info, dict) else None
    return n_ctx if isinstance(n_ctx, int) and n_ctx > 0 else launch_ctx


def load_tests(suite, cfg, store, run_id):
    """{test: samples} of the run, and the flags the loading earns: recall tests sized by the server's count."""
    flags, sizing = set(), None
    if any(datasets.is_sized(t) for t in cfg["tests"]):
        ctx = server_ctx(suite.info, suite.launch.ctx)
        lengths, skipped = fitting_lengths(cfg["lengths"], cfg["max_tokens"], ctx)
        if not lengths:
            raise ValueError(f"no recall length fits context {ctx} with {cfg['max_tokens']} reply tokens: start the "
                             "server with a larger --ctx, or lower the suite's lengths or max_tokens")
        if skipped:
            suite.capture.event(f"recall lengths {skipped} skipped: with {cfg['max_tokens']} reply tokens they "
                                f"don't fit context {ctx}")
            flags.add("lengths-skipped")
        counter = TokenCounter(suite.adapter.tokenize, lambda text: prompt_tokens(suite.adapter, text))
        sizing = {"lengths": lengths, "depths": cfg["depths"], "per_cell": cfg["per_cell"],
                  "seed": cfg["recall_seed"], "count": counter}
    loaded = {}
    for test in cfg["tests"]:
        if suite.stop_reason():
            raise Stopped(suite.stop_reason())
        if datasets.is_sized(test):
            store.set_progress(run_id, current=f"{test}: building prompts at {sizing['lengths']} tokens")
            loaded[test] = datasets.load(test, sizing)
        else:
            loaded[test] = datasets.pick(test, datasets.load(test), cfg["limit"])
    if sizing and sizing["count"].calibrated:
        flags.add("tokens-calibrated")
    return {t: s for t, s in loaded.items() if s}, flags


def measure(store, run_id, suite):
    """Every test of the run through inspect against the run's server; the flags the run earns."""
    from inspect_ai import eval as inspect_eval

    cfg = {**DEFAULTS, **suite.config}
    settings = {k: cfg[k] for k in tasks.DEFAULTS}
    loaded, flags = load_tests(suite, cfg, store, run_id)
    done = 0
    store.set_progress(run_id, done=done, total=sum(map(len, loaded.values())), unit="samples")

    def progress(test, finished):  # from inspect's solvers: a connection of their own, whatever thread they're on
        nonlocal done
        done += finished
        with Store(store.path) as s:
            s.set_progress(run_id, done=done, current=test)

    built = []
    for test, samples in loaded.items():
        suite.capture.event(f"quality test {test}: {len(samples)} samples")
        samples = [{**x, "messages": request.with_system(x["messages"], cfg.get("system_prompt"))} for x in samples]
        built.append(tasks.build(test, samples, settings, stop=suite.stop_reason, progress=progress))
    log_dir = logs_root() / f"run-{run_id}"
    model = store.model_by_id(store.run(run_id)["model_id"])
    served = suite.adapter.served or (model and model["name"])
    logs = inspect_eval(built, model=model_id(served), model_base_url=suite.adapter.base_url,
                        model_args={"api_key": "none"}, display="none", log_dir=str(log_dir), max_tasks=1,
                        max_samples=1, fail_on_error=False, retry_on_error=0, **generate_args(cfg))
    for log in logs:
        store.add_predictions(run_id, tasks.rows(log))
    store.update_run(run_id, result={"logs": [Path(log.location).relative_to(logs_root()).as_posix() for log in logs]})
    if suite.stop_reason():
        raise Stopped(suite.stop_reason())
    flags |= template_flags(suite.info)
    predictions = [p for p in store.predictions(run_id) if not scoring.stopped(p)]
    if any(p["error"] or p["prediction"].get("error") for p in predictions):
        flags.add("sample-errors")
    if cfg.get("thinking") == "off" and any(p["prediction"].get("reasoning") for p in predictions):
        flags.add("thinking-not-off")
    return flags


def _mean(values, digits=3):
    values = [v for v in values if v is not None]
    return round(statistics.fmean(values), digits) if values else None


def _looped(metrics, part):
    return bool((metrics.get(part) or {}).get("text_loop"))


def summarize(predictions):
    """A run's quality result: per test the score, passes with their 95 % interval over the samples, errors, replies
    cut at max_tokens before an answer, loop rates, terminations, turns, tokens and time, in the order
    datasets.tests() lists them, and the score over every sample. Samples a stop kept from running count nowhere;
    `not_run` says how many there were."""
    ran = [p for p in predictions if not scoring.stopped(p)]
    not_run = Counter(p["test"] for p in predictions if scoring.stopped(p))
    by_test = {p["test"]: [] for p in predictions}
    for p in ran:
        by_test[p["test"]].append(p)
    order = {t: i for i, t in enumerate(datasets.tests())}
    out = []
    for test in sorted(by_test, key=lambda t: order.get(t, len(order))):
        group = by_test[test]
        metrics = [p["metrics"] or {} for p in group]
        terminations = Counter(m["termination"] for m in metrics if m.get("termination"))
        out.append({
            "test": test, "n": len(group), "not_run": not_run[test], "score": _mean(p["value"] for p in group),
            "passed": sum(1 for p in group if p["passed"]),
            "interval": wilson(sum(1 for p in group if p["passed"]), len(group)),
            "cut": sum(1 for p in group if scoring.cut(p["prediction"])),
            "errors": sum(1 for p in group if p["error"] or p["prediction"].get("error")),
            "loop_rate": _mean(float((m.get("loop") or {}).get("looped", False)) for m in metrics),
            "text_loop_rate": _mean(float(_looped(m, "answer") or _looped(m, "reasoning")) for m in metrics),
            "terminations": dict(terminations), "turns": _mean(m.get("turns") for m in metrics),
            "output_tokens": _mean((p["output_tokens"] for p in group), 0), "time_s": _mean(p["time_s"] for p in group),
            **_strict(group), **_base(group), **_by_length(group), **_edits(group),
        })
    return {"tests": out, "score": _mean(p["value"] for p in ran), "n": len(ran), "not_run": sum(not_run.values()),
            **({"depth_grid": grid} if (grid := depth_grid(ran)) else {})}


def wilson(passed, n, z=1.96):
    """The 95 % Wilson interval of a pass rate over `n` samples (problems): [low, high], None without samples."""
    if not n:
        return None
    p = passed / n
    centre, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((centre - half) / (1 + z * z / n), 3), round((centre + half) / (1 + z * z / n), 3)]


def _base(group):
    """A code test's score on the original HumanEval/MBPP tests alone, beside the plus score."""
    values = [float(bool((p["metrics"] or {}).get("base"))) for p in group
              if (p["target"] or {}).get("kind") == "evalplus"]
    return {"base": _mean(values)} if values else {}


def _edits(group):
    """An edit test's pass@1 and pass@2 and its tool-call errors per sample, beside the score."""
    metrics = [p["metrics"] or {} for p in group if (p["target"] or {}).get("kind") == "exercism"]
    if not metrics:
        return {}
    return {"pass_1": _mean(float(m.get("pass_1", False)) for m in metrics),
            "pass_2": _mean(float(m.get("pass_2", False)) for m in metrics),
            "tool_errors": _mean(m.get("tool_errors", 0) for m in metrics)}


def _strict(group):
    """IFEval's strict score beside the loose one, when the test has it: a sample without an answer to check (cut,
    an error) fails it too."""
    values = [(p["metrics"] or {}).get("strict", 0.0) for p in group if (p["target"] or {}).get("kind") == "ifeval"]
    return {"strict": _mean(values)} if values else {}


def _by_length(group):
    """A recall test's score per length, with the mean prompt tokens the server recorded."""
    cells = {}
    for p in group:
        if (p["target"] or {}).get("length"):
            cells.setdefault(p["target"]["length"], []).append(p)
    return {"by_length": [{"length": n, "n": len(ps), "score": _mean(p["value"] for p in ps),
                           "prompt_tokens": _mean((p["input_tokens"] or None for p in ps), 0)}
                          for n, ps in sorted(cells.items())]} if cells else {}


def depth_grid(predictions):
    """The score per (length, depth) over every depth-swept sample: [{length, depth, n, score}]."""
    cells = {}
    for p in predictions:
        target = p["target"] or {}
        if target.get("length") and target.get("depth") is not None:
            cells.setdefault((target["length"], target["depth"]), []).append(p["value"])
    return [{"length": n, "depth": d, "n": len(v), "score": _mean(v)} for (n, d), v in sorted(cells.items())]


def conclude(store, run_id, finished):
    """The finished run's result: the quality summary beside the logs, memory peaks and the spill check."""
    rows = store.telemetry(run_id)
    spilled, evidence = telemetry.spill_check(rows)
    result = {**(finished["result"] or {}), **summarize(store.predictions(run_id)),
              "memory": telemetry.peaks(rows, finished["idle_reading"]), "spill": evidence if spilled else None}
    return result, {"spill"} if spilled else set()


def execute(store, run_id, probe=None):
    """Run a queued quality-suite run: its final status."""
    return runs.execute_suite(store, run_id, lambda suite: measure(store, run_id, suite), conclude, probe)


def rescore(store, run_id):
    """Score a run's stored predictions again with the current scorer (no server, no model); the new result."""
    run = store.run(run_id)
    predictions = store.predictions(run_id) if run else []
    if not predictions:
        raise RunError(f"run {run_id} has no quality predictions to score")
    store.set_scores(run_id, [(p["seq"], scoring.score(p["target"], p["prediction"])) for p in predictions])
    result = {**(run["result"] or {}), **summarize(store.predictions(run_id))}
    store.update_run(run_id, result=result)
    manifest.record(store, run_id)
    return result
