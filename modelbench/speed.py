"""The speed suite: what a model on a server delivers, measured from the client the way a user meets it.

A prompt ladder (512 / 4k / 12k real tokens by default) of fixed Shakespeare text, byte-identical on every server, each
request behind a random prefix so no prompt cache serves it; one discarded warmup per prompt size; N repetitions of a
fixed-length decode (256+ tokens). Each request is streamed and timed per chunk: TTFT (to the first chunk carrying
output, a role-only chunk skipped), TTST, inter-token latency, prefill and decode tok/s; the server's own numbers for
the same request are kept beside them, and the run states how far the two differ.

`execute` runs one queued suite run end to end: telemetry baseline with the server stopped, start, ready, the ladder,
stop, result. The memory guard (telemetry.Sampler) stops the server from its own thread when RAM or commit reach
their limit, which also ends a request in flight.
"""

import json
import re
import secrets
import statistics
import time
from pathlib import Path

import httpx

from . import runs, telemetry
from .adapters import Launch, NotReady, ServerExited, argv_of
from .capture import LogCapture
from .procs import Busy

PERCENTILES = (50, 90, 95, 99)
MIN_DECODE = 256  # shorter decodes on bmoe measure its expert cache warming up
CTX_MARGIN = 64   # tokens the chat template and the random prefix add around a prompt
REQUEST_TIMEOUT = httpx.Timeout(30.0, read=1800.0)  # a 12k prefill on a streamed MoE can take many minutes

PIECES = re.findall(r"\S+\s*", (Path(__file__).with_name("shakespeare.txt")).read_text(encoding="utf-8"))
INSTRUCTION = "\n\nContinue the text above in the same style."


class Stopped(RuntimeError):
    """The memory guard or a cancel stopped the run between two requests."""


SAMPLER_KEYS = {"temperature", "top_p", "seed", "repeat_penalty", "dry_multiplier", "frequency_penalty",
                "presence_penalty"}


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
    sampler = config.get("sampler") or {}
    for key, value in sampler.items():
        if key not in SAMPLER_KEYS:
            raise ValueError(f"sampler: unknown setting {key!r}")
        if key == "seed" and not _whole(value):
            raise ValueError("seed: a whole number")
        if isinstance(value, bool) or not isinstance(value, int | float) or value < 0:
            raise ValueError(f"{key}: a number, 0 or more")
    return {**config, "ladder": sorted(ladder)}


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


# the streaming client

REASONING_FIELDS = ("reasoning_content", "reasoning", "thinking")


def stream_chat(client, url, body):
    """POST a streamed chat request; every chunk's arrival time (perf_counter seconds) and what it carried."""
    t0 = time.perf_counter()
    times, reasoning, answer = [], [], []
    reasoning_chunks, in_think = 0, False
    finish = usage = timings = None
    with client.stream("POST", url, json=body, timeout=REQUEST_TIMEOUT) as response:
        if response.status_code >= 400:
            response.read()
            raise httpx.HTTPStatusError(f"{response.status_code} from {url}: {response.text[:300]}",
                                        request=response.request, response=response)
        for line in response.iter_lines():
            now = time.perf_counter()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            usage = chunk.get("usage") or usage
            timings = chunk.get("timings") or timings
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                think = next((delta[f] for f in REASONING_FIELDS if delta.get(f)), "")
                content = delta.get("content") or ""
                if think or content:
                    times.append(now)
                    if think:
                        reasoning.append(think)
                    if content:
                        answer.append(content)
                    # a model that writes <think> inline: its tags arrive as content
                    if "<think>" in content:
                        in_think = True
                    if think or in_think:
                        reasoning_chunks += 1
                    if "</think>" in content:
                        in_think = False
                finish = choice.get("finish_reason") or finish
    return {"t0": t0, "end": time.perf_counter(), "times": times, "reasoning": "".join(reasoning),
            "answer": "".join(answer), "reasoning_chunks": reasoning_chunks, "finish_reason": finish,
            "usage": usage, "timings": timings}


def split_inline_reasoning(reasoning, answer):
    """Move a `<think>...</think>` block written inline in the answer into the reasoning."""
    match = re.search(r"<think>(.*?)(?:</think>|$)", answer, re.DOTALL)
    if not match:
        return reasoning, answer
    return (reasoning + match.group(1)).strip(), (answer[:match.start()] + answer[match.end():]).strip()


def server_numbers(timings, logged):
    """The server's own view of a request, as {prompt_tokens, prefill_tps, output_tokens, decode_tps, cache_n}: from
    llama.cpp's `timings`, else from a summary line in its log (bmoe-server's `bmoe: answer:`)."""
    if timings:
        return {"prompt_tokens": timings.get("prompt_n"), "prefill_tps": timings.get("prompt_per_second"),
                "output_tokens": timings.get("predicted_n"), "decode_tps": timings.get("predicted_per_second"),
                "cache_n": timings.get("cache_n")}
    if logged:
        prefill = logged["prompt_tokens"] / logged["prefill_s"] if logged.get("prefill_s") else logged.get(
            "prefill_tps")
        return {"prompt_tokens": logged.get("prompt_tokens"), "prefill_tps": prefill,
                "output_tokens": logged.get("tokens"), "decode_tps": logged.get("tps"), "cache_n": None}
    return None


def measure(adapter, capture, content, max_tokens, sampler=None):
    """One streamed request: a sample row (without its rung, rep and warmup columns)."""
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "stream": True,
            **(sampler or {}), **adapter.request_extra()}
    kind = adapter.timings_kind
    before = capture.seen(kind)[0] if kind else 0
    sent = time.time()
    s = stream_chat(adapter.client, adapter.base_url + "/chat/completions", body)
    logged = None
    if kind and capture.wait_for(lambda: capture.seen(kind)[0] > before, timeout=5):
        logged = capture.seen(kind)[1]
    server = server_numbers(s["timings"], logged)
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
    knobs = config.get("sampler") or {}
    flags = set()

    def ask(content, max_tokens):
        if sampler.tripped:
            raise Stopped(sampler.tripped[1])
        return measure(adapter, capture, content, max_tokens, knobs)

    counter = TokenCounter(adapter.tokenize, lambda text: ask(prompt_of(text), 1)["prompt_tokens"])
    for rung in config["ladder"]:
        if rung + out_tokens + CTX_MARGIN > ctx:
            capture.event(f"skip prompt size {rung}: with {out_tokens} output tokens it doesn't fit context {ctx}")
            continue
        text, tokens = fit_prompt(rung, counter)
        capture.event(f"prompt size {rung}: {tokens} tokens of corpus text")
        for rep in range(-1 if config.get("warmup", True) else 0, reps):
            sample = ask(prompt_of(text), out_tokens)
            warm = rep < 0
            sample["nonconforming"] = int(not warm and bool(sample["cache_n"]))
            store.add_sample(run_id, {"rung": rung, "rep": rep, "warmup": int(warm), **sample})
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


def summarize(samples, rows, baseline):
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
    for metric in ("prefill_tps", "decode_tps"):
        client = _median(s[metric] for s in measured if s["server_timings"])
        server = _median((s["server_timings"] or {}).get(metric) for s in measured)
        if client and server:
            check[metric] = {"client": round(client, 2), "server": round(server, 2),
                             "diff_pct": round(100 * (client - server) / server, 1)}
    spilled, evidence = telemetry.spill_check(rows)
    return {"rungs": rungs, "timing_check": check, "failed": sum(1 for s in samples if s["error"]),
            "nonconforming": sum(s["nonconforming"] for s in samples),
            "memory": telemetry.peaks(rows, baseline), "spill": evidence if spilled else None}


def execute(store, run_id, probe=None):
    """Run a queued speed-suite run: its final status. `probe` reads telemetry (default: this machine)."""
    run = store.run(run_id)
    config = run["config"]
    server, model = store.server_by_id(run["server_id"]), store.model_by_id(run["model_id"])
    argv = argv_of(server["exe"])
    launch = Launch(Path(model["path"]), run["ctx"], server["host"], config.get("port") or server["port"],
                    [*server["flags"], *config.get("flags", [])])
    capture = LogCapture(store.path, run_id, run["family"])
    adapter = runs.make_adapter(server, argv, launch, capture)
    store.update_run(run_id, status="running", started_at=time.time(), command=adapter.command())
    own_probe = probe is None
    probe = probe or telemetry.Probe()
    sampler = telemetry.Sampler(store.path, run_id, probe.read, pid=lambda: adapter.pid,
                                ram_limit_pct=store.setting("ram_limit_pct", 85),
                                commit_limit_pct=store.setting("commit_limit_pct", 90),
                                on_trip=lambda status: adapter.kill())
    status, error, info, interrupted, flags = "failed", None, None, False, set()
    try:
        baseline = sampler.baseline(store)
        store.update_run(run_id, baseline=baseline)
        sampler.start()
        adapter.ensure_loaded()
        store.update_run(run_id, ready_s=adapter.wait_ready(store.setting("ready_timeout_s", 600)))
        sampler.steady()
        info = adapter.info()
        flags = run_ladder(store, run_id, adapter, capture, config, launch.ctx, sampler)
        status = "done"
    except (Busy, ServerExited, NotReady, Stopped, httpx.HTTPError, ValueError, OSError) as exc:
        error = str(exc) or type(exc).__name__
    except KeyboardInterrupt:
        status, error, interrupted = "interrupted", "stopped by the owner", True
    except BaseException as exc:  # a bug or a SystemExit: the run still says why it failed, and it still raises
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        sampler.stopping()
        code = adapter.stop()
        sampler.stop()
        capture.close()
        if sampler.tripped:  # whatever the request in flight raised, the guard or the cancel is the reason
            status, error = sampler.tripped
        provenance = runs.provenance(store, server, model, argv, launch, info)
        provenance["gpu"] = probe.facts() if hasattr(probe, "facts") else None
        if own_probe:
            probe.close()
        store.finish_run(run_id, status, exit_code=code, error=error, provenance=provenance)
        finished = runs.finalize(store, run_id)
        result = summarize(store.samples(run_id), store.telemetry(run_id), finished["baseline"])
        flags |= {"spill"} if result["spill"] else set()
        flags |= {"nonconforming"} if result["nonconforming"] else set()
        store.update_run(run_id, result=result, flags=[*finished["flags"], *sorted(flags - set(finished["flags"]))])
    if interrupted:
        raise KeyboardInterrupt
    return status
