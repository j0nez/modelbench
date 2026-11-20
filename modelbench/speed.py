"""The speed suite: what a model on a server delivers, measured from the client the way a user meets it.

A prompt ladder (512 / 4k / 12k real tokens by default) of fixed Shakespeare text, byte-identical on every server, each
request behind a random prefix so no prompt cache serves it; one discarded warmup per prompt size; N repetitions of a
fixed-length decode (256+ tokens). Each request is streamed and timed per chunk: TTFT (to the first chunk carrying
output, a role-only chunk skipped), TTST, inter-token latency, prefill and decode tok/s; the server's own numbers for
the same request are kept beside them, and the run states how far the two differ.

`execute` runs one queued suite run end to end: the idle reading (telemetry with the server stopped), start, ready,
the ladder, stop, result. The memory guard (telemetry.Sampler) stops the server from its own thread when RAM or commit
reach their limit, which also ends a request in flight.
"""

import re
import secrets
import statistics
import time
from pathlib import Path

from . import request, runs, telemetry
from .chat import split_inline_reasoning

PERCENTILES = (50, 90, 95, 99)
MIN_DECODE = 256  # shorter decodes on bmoe measure its expert cache warming up
# what a speed suite started empty runs (UI redesign ticket 10)
DEFAULTS = {"ladder": [512, 4096, 12288], "output_tokens": 256, "repetitions": 3, "warmup": True}
CTX_MARGIN = 64   # tokens the chat template and the random prefix add around a prompt

PIECES = re.findall(r"\S+\s*", (Path(__file__).with_name("shakespeare.txt")).read_text(encoding="utf-8"))
INSTRUCTION = "\n\nContinue the text above in the same style."


Stopped = runs.Stopped


def _whole(value):
    return isinstance(value, int) and not isinstance(value, bool)


def check_config(config):
    """A speed suite's config as edited: the same config with the ladder sorted, or ValueError naming the bad key."""
    ladder = config.get("ladder")
    if not ladder or not all(_whole(n) and n > 0 for n in ladder):
        raise ValueError("ladder: one or more prompt sizes in tokens, each above 0")
    for key in ("repetitions", "output_tokens"):
        if not _whole(config.get(key)) or config[key] < 1:
            raise ValueError(f"{key}: a whole number, 1 or more")
    request.check_sampler(config.get("sampler") or {})
    return {**config, "ladder": sorted(ladder)}


def needs_ctx(config):
    """The context the ladder's longest prompt needs with the output beside it: (tokens, that prompt's size), or None
    without a ladder."""
    ladder = config.get("ladder")
    if not ladder or not config.get("output_tokens"):
        return None
    return max(ladder) + config["output_tokens"] + CTX_MARGIN, max(ladder)


def corpus(words):
    """The first `words` words of the corpus, cycled: the same bytes for the same length, on every server."""
    return "".join(PIECES[i % len(PIECES)] for i in range(words)).rstrip()


def words_of(text):
    return len(text.split())


class TokenCounter:
    """Token counts from the server: its /tokenize, or else a line fitted through two calibration requests' recorded
    prompt tokens (words → tokens). Never a client-side tokenizer."""

    def __init__(self, tokenize, calibrate):
        self.tokenize, self.calibrate = tokenize, calibrate
        self.fit = None  # (tokens per word, fixed overhead) once calibrated

    @property
    def calibrated(self):
        return self.fit is not None

    def __call__(self, text):
        if self.fit is None:
            exact = self.tokenize(text)
            if exact is not None:
                return exact
            (w1, t1), (w2, t2) = [(n, self.calibrate(corpus(n))) for n in (30, 300)]
            if not t1 or not t2:
                raise ValueError("the server reports no prompt token counts; the ladder can't be sized")
            slope = (t2 - t1) / (w2 - w1)
            self.fit = (slope, t1 - slope * w1)
        # the text's own tokens, as /tokenize counts them: the template, prefix and instruction are the overhead
        slope, _overhead = self.fit
        return round(words_of(text) * slope)


def fit_prompt(target, count):
    """Corpus text of `target` tokens (within 0.5 %), and its count."""
    ratio = count(corpus(200)) / 200
    n = max(1, round(target / ratio))
    for _ in range(8):
        tokens = count(corpus(n))
        if abs(tokens - target) <= max(1, target // 200):
            break
        n = max(1, n + round((target - tokens) / ratio))
    return corpus(n), tokens


def percentile(values, p):
    """Linear interpolation between closest ranks (numpy's default)."""
    values = sorted(values)
    if not values:
        return None
    k = (len(values) - 1) * p / 100
    lo = int(k)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def distribution(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    out = {f"p{p}": round(percentile(values, p), 3) for p in PERCENTILES}
    out["mean"], out["n"] = round(statistics.fmean(values), 3), len(values)
    return out


def measure(adapter, capture, content, max_tokens, fields=None, system=None):
    """One streamed request: a sample row (without its rung, rep and warmup columns). `fields` are the run's request
    fields (sampler, thinking), `system` its system prompt."""
    body = {"messages": request.with_system([{"role": "user", "content": content}], system), "max_tokens": max_tokens,
            "stream": True, **(fields or {}), **adapter.model_fields(), **adapter.request_extra()}
    kind = adapter.timings_kind
    before = capture.seen(kind)[0] if kind else 0
    sent = time.time()
    s = adapter.stream(body)
    logged = None
    if kind and capture.wait_for(lambda: capture.seen(kind)[0] > before, timeout=5):
        logged = capture.seen(kind)[1]
    server = adapter.server_numbers(s, logged)
    usage = s["usage"] or {}
    times, t0 = s["times"], s["t0"]
    prompt_tokens = usage.get("prompt_tokens") or (server or {}).get("prompt_tokens")
    output_tokens = usage.get("completion_tokens") or (server or {}).get("output_tokens") or len(times)
    itl = [round((b - a) * 1000, 3) for a, b in zip(times, times[1:], strict=False)]
    ttft = (times[0] - t0) * 1000 if times else None
    reasoning, answer = split_inline_reasoning(s["reasoning"], s["answer"])
    details = usage.get("completion_tokens_details") or {}
    error = None
    if s["finish_reason"] == "stop" and not answer.strip():
        error = "empty answer with finish_reason stop"
    elif not times:
        error = "no output tokens"
    return {
        "t": sent, "prompt_tokens": prompt_tokens, "output_tokens": output_tokens,
        "cache_n": (server or {}).get("cache_n"),
        "ttft_ms": ttft, "ttst_ms": (times[1] - t0) * 1000 if len(times) > 1 else None,
        "e2e_ms": (s["end"] - t0) * 1000,
        "prefill_tps": prompt_tokens / (ttft / 1000) if prompt_tokens and ttft else None,
        "decode_tps": (output_tokens - 1) / (times[-1] - times[0]) if len(times) > 1 and times[-1] > times[0]
        else None,
        **{f"itl_p{p}_ms": percentile(itl, p) for p in PERCENTILES}, "itl_ms": itl,
        "reasoning_tokens": details.get("reasoning_tokens", s["reasoning_chunks"]),
        "reasoning_text": reasoning, "answer_text": answer, "finish_reason": s["finish_reason"],
        "server_timings": server, "error": error,
    }


def prompt_of(text):
    """The request's content: a random prefix (no prompt cache can serve it), the corpus text, the instruction."""
    return f"[{secrets.token_hex(8)}]\n{text}{INSTRUCTION}"


def run_ladder(store, run_id, adapter, capture, config, ctx, sampler):
    """The ladder's requests, each stored as a sample; the flags they earn."""
    out_tokens, reps = config["output_tokens"], config["repetitions"]
    fields = {**(config.get("sampler") or {}), **request.thinking_fields(config)}
    flags = set()

    def ask(content, max_tokens):
        if sampler.tripped:
            raise Stopped(sampler.tripped[1])
        return measure(adapter, capture, content, max_tokens, fields, config.get("system_prompt"))

    counter = TokenCounter(adapter.tokenize, lambda text: ask(prompt_of(text), 1)["prompt_tokens"])
    first = -1 if config.get("warmup", True) else 0
    fitting = [rung for rung in config["ladder"] if rung + out_tokens + CTX_MARGIN <= ctx]
    done = 0
    store.set_progress(run_id, done=done, total=len(fitting) * (reps - first), unit="requests")
    for rung in config["ladder"]:
        if rung not in fitting:
            capture.event(f"skip prompt size {rung}: with {out_tokens} output tokens it doesn't fit context {ctx}")
            continue
        store.set_progress(run_id, current=f"prompt {rung} tokens: sizing the prompt")
        text, tokens = fit_prompt(rung, counter)
        capture.event(f"prompt size {rung}: {tokens} tokens of corpus text")
        for rep in range(first, reps):
            warm = rep < 0
            store.set_progress(run_id, current=f"prompt {rung} tokens, "
                               + ("warmup" if warm else f"repetition {rep + 1} of {reps}"))
            sample = ask(prompt_of(text), out_tokens)
            sample["nonconforming"] = int(not warm and bool(sample["cache_n"]))
            store.add_sample(run_id, {"rung": rung, "rep": rep, "warmup": int(warm), **sample})
            done += 1
            store.set_progress(run_id, done=done)
            if not warm and sample["output_tokens"] < out_tokens:
                flags.add("short-decode")
    if counter.calibrated:
        flags.add("tokens-calibrated")
    if out_tokens < MIN_DECODE:
        flags.add("short-decode")
    return flags


def _median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def summarize(samples, rows, idle_reading):
    """A run's result from its samples and telemetry: per prompt size the percentiles of every metric (warmups and
    failed requests left out), the client-against-server timing check, memory peaks and the spill check."""
    measured = [s for s in samples if not s["warmup"] and not s["error"]]
    rungs = []
    for rung in sorted({s["rung"] for s in measured}):
        group = [s for s in measured if s["rung"] == rung]
        rungs.append({
            "rung": rung, "n": len(group),
            "prompt_tokens": _median(s["prompt_tokens"] for s in group),
            "output_tokens": _median(s["output_tokens"] for s in group),
            **{m: distribution(s[m] for s in group) for m in ("ttft_ms", "ttst_ms", "e2e_ms", "prefill_tps",
                                                              "decode_tps")},
            "itl_ms": distribution(gap for s in group for gap in s["itl_ms"] or []),
        })
    check = {}
    for metric in ("ttft_ms", "prefill_tps", "decode_tps"):  # TTFT only where the server measures it (Lemonade)
        client = _median(s[metric] for s in measured if s["server_timings"])
        server = _median((s["server_timings"] or {}).get(metric) for s in measured)
        if client and server:
            check[metric] = {"client": round(client, 2), "server": round(server, 2),
                             "diff_pct": round(100 * (client - server) / server, 1)}
    spilled, evidence = telemetry.spill_check(rows)
    return {"rungs": rungs, "timing_check": check, "failed": sum(1 for s in samples if s["error"]),
            "nonconforming": sum(s["nonconforming"] for s in samples),
            "memory": telemetry.peaks(rows, idle_reading), "spill": evidence if spilled else None}


def conclude(store, run_id, finished):
    """The speed result of a finished run and the flags it earns."""
    result = summarize(store.samples(run_id), store.telemetry(run_id), finished["idle_reading"])
    flags = ({"spill"} if result["spill"] else set()) | ({"nonconforming"} if result["nonconforming"] else set())
    return result, flags


def execute(store, run_id, probe=None):
    """Run a queued speed-suite run: its final status. `probe` reads telemetry (default: this machine)."""
    def measure(suite):
        return run_ladder(store, run_id, suite.adapter, suite.capture, suite.config, suite.launch.ctx, suite.sampler)

    return runs.execute_suite(store, run_id, measure, conclude, probe)
