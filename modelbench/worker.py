"""The run queue: suite runs and trials (`trials.py`) wait as `queued` rows and one worker runs them one at a
time (one GPU), oldest first.

The worker is whichever app process holds the `worker` setting (its pid and start time); a second process only
queues, and the holder takes its run when it gets there. A holder that died left its lock and maybe a run `running`:
the next worker takes the lock over and marks that run `interrupted`; queued runs wait through a restart and run
when a worker drains the queue again.
"""

import math
import os
import time

import psutil

from . import gguf, manifest, runs, speed
from .quality import brain_evals, sessions
from .quality import suite as quality
from .runs import RunError

EXECUTORS = {"speed": speed.execute, "quality": quality.execute, "sessions": sessions.execute,
             brain_evals.KIND: brain_evals.execute}
REQUIRED = {"speed": ("ladder", "output_tokens", "repetitions"), "quality": ("tests",),  # config keys a run needs
            "sessions": ("project",), brain_evals.KIND: ("brain_suites",)}
# overrides a kind has no use for: refused rather than kept in a config they would only seem to change
_SPEED_AND_TESTS = ("ladder", "repetitions", "output_tokens", "warmup", "limit", "tests", "per_cell")
UNUSED = {"sessions": _SPEED_AND_TESTS, brain_evals.KIND: _SPEED_AND_TESTS}
CANCELLABLE = ("queued", "running")
QUEUED_KINDS = ("suite", "trial")  # the runs the queue runs: suite runs and trials (ticket 22)
NEEDS_CTX = {"speed": speed.needs_ctx, "quality": quality.needs_ctx,  # (tokens, longest prompt) or None
             "sessions": sessions.needs_ctx, brain_evals.KIND: brain_evals.needs_ctx}
CTX_STEP = 256  # a raised ctx is rounded up to this


def _me():
    return {"pid": os.getpid(), "created": psutil.Process().create_time()}


def _alive(holder):
    try:
        return psutil.Process(holder["pid"]).create_time() == holder["created"]
    except (psutil.Error, KeyError, TypeError):
        return False


def worker(store):
    """The live worker's {pid, created}, or None."""
    holder = store.setting("worker")
    return holder if holder and _alive(holder) else None


def _acquire(store):
    """Take the worker lock: None when it is ours now, else the live holder."""
    store.db.execute("BEGIN IMMEDIATE")  # no other process reads and writes the lock in between
    try:
        holder = store.setting("worker")
        if holder and _alive(holder) and holder["pid"] != os.getpid():
            return holder
        store.set_setting("worker", _me())
        return None
    finally:
        store.db.execute("COMMIT")


def _release(store):
    holder = store.setting("worker")
    if holder and holder.get("pid") == os.getpid():
        store.db.execute("DELETE FROM settings WHERE key = 'worker'")


def _interrupted(store, ids):
    """The run.json of each interrupted run, and a trial's trial.json too (ticket 22)."""
    from . import research_inbox, trials  # trials queues through profiles, which import this module
    for run_id in ids:
        is_trial = store.run(run_id)["kind"] == trials.KIND
        if is_trial:
            trials.mark(run_id, "interrupted", "the app stopped while this trial was running")
        manifest.record(store, run_id)
        if is_trial:  # ticket 41: a trial cut off by a restart reaches research too, once
            research_inbox.deliver_async(store, run_id)


def recover(store):
    """Runs left `running` by a worker that is gone are `interrupted`; their ids. Nothing while a worker lives."""
    ids = [] if worker(store) else store.mark_interrupted()
    _interrupted(store, ids)
    return ids


def tokens_text(n):
    """A prompt size as the owner says it: `24k`, else `5,000`."""
    return f"{n // 1024}k" if n % 1024 == 0 else f"{n:,}"


def needs_ctx(kind, config):
    """The context a suite's config needs, as (tokens, its longest prompt), or None."""
    return NEEDS_CTX[kind](config)


def rounded_ctx(tokens):
    """The ctx a raise to `tokens` gives: rounded up to CTX_STEP."""
    return math.ceil(tokens / CTX_STEP) * CTX_STEP


def _fit_ctx(suite_name, kind, config, model, ctx, given):
    """The run's ctx and config. A `given` ctx is kept, and one too small for the suite recorded as
    `config.ctx_short`; else `ctx` is raised to what the suite needs (rounded_ctx, at most the GGUF's trained context),
    the raise recorded as `config.ctx_raised`; RunError when the need is above the trained context."""
    need = needs_ctx(kind, config)
    if need is None or need[0] <= ctx:
        return ctx, config
    tokens, longest = need
    why = f"{suite_name}'s {tokens_text(longest)} prompts"
    if given:
        return ctx, {**config, "ctx_short": why}
    trained = gguf.trained_ctx(model["path"])
    if trained and tokens > trained:
        what = {"speed": "ladder or output_tokens", "sessions": "context_tokens"}.get(kind, "lengths or max_tokens")
        raise RunError(f"suite {suite_name!r} needs ctx {tokens:,} for its {tokens_text(longest)} prompts, above the "
                       f"{trained:,} {model['name']} was trained for: lower the suite's {what}")
    raised = min(rounded_ctx(tokens), trained) if trained else rounded_ctx(tokens)
    return raised, {**config, "ctx_raised": {"from": ctx, "for": why}}


def run_sampler(store, pin, profile_sampler=None):
    """A run's `sampler` and where it came from, `sampler_source` (UI redesign ticket 10): the suite's pin and nothing
    else when it has one (`suite`); else the profile's, set over the default sampler (`profile`); else the default
    sampler, the `default_sampler` setting (`default`)."""
    if pin:
        return {"sampler": dict(pin), "sampler_source": "suite"}
    default = store.setting("default_sampler") or {}
    if profile_sampler:
        return {"sampler": {**default, **profile_sampler}, "sampler_source": "profile"}
    return {"sampler": dict(default), "sampler_source": "default"}


def enqueue(store, suite_name, server_name, model_name, ctx=None, port=None, flags=(), profile_ctx=None,
            profile_sampler=None, **overrides):
    """Queue a suite run: its id. `overrides` replace the suite's config keys (ladder, repetitions, tests, limit,
    ...). `ctx` is the run's as given (a suite's longer prompts are then skipped); without it the run takes the
    profile's (`profile_ctx`), the model's or the default, raised to what the suite needs (`needs_ctx`). The sampler
    is `run_sampler`'s, with the profile's (`profile_sampler`) when queued from one."""
    suite = store.suite(suite_name)
    if suite is None:
        raise RunError(f"no suite {suite_name!r}; `modelbench suites` lists them")
    if unused := [k for k in UNUSED.get(suite["kind"], ()) if overrides.get(k) is not None]:
        raise RunError(f"suite {suite_name!r} is a {suite['kind']} suite: {', '.join(unused)} mean nothing for it")
    server, model = runs.resolve(store, server_name, model_name, runs.ADAPTERS)
    config = {**suite["config"], **run_sampler(store, suite["config"].get("sampler"), profile_sampler),
              **{k: v for k, v in overrides.items() if v is not None}}
    if flags:
        config["flags"] = list(flags)
    if port:
        config["port"] = port
    for key in REQUIRED[suite["kind"]]:
        if key not in config:
            raise RunError(f"suite {suite_name!r} has no {key}")
    if suite["kind"] == "quality":
        try:
            config = quality.check_config(config)
        except ValueError as exc:
            raise RunError(f"suite {suite_name!r}: {exc}") from exc
        if overrides.get("limit") is not None and all(quality.datasets.is_sized(t) for t in config["tests"]):
            raise RunError(f"suite {suite_name!r}: limit counts samples of the fixed-set tests, and every test here "
                           "is a generated recall test: a shorter run takes per_cell 1, fewer lengths or depths, or "
                           "fewer tests")
    if suite["kind"] == "sessions":
        try:
            config = sessions.check_config(config)
        except ValueError as exc:
            raise RunError(f"suite {suite_name!r}: {exc}") from exc
    if suite["kind"] == brain_evals.KIND:  # ticket 43: the server, brain_dir and brain_python checked before it waits
        try:
            config = brain_evals.check_queue(config, server)
        except ValueError as exc:
            raise RunError(f"suite {suite_name!r}: {exc}") from exc
    ctx, config = _fit_ctx(suite_name, suite["kind"], config, model,
                           ctx or profile_ctx or model["ctx"] or runs.DEFAULT_CTX, given=bool(ctx))
    return store.new_run("suite", status="queued", suite=suite_name, config=config, model_id=model["id"],
                         server_id=server["id"], family=runs.FAMILIES[server["kind"]],
                         ctx=ctx, queued_at=time.time())


CONTINUABLE = ("interrupted", "failed", "aborted-memory", "cancelled")


def continue_run(store, run_id):
    """Queue a new run that carries a cut-off sessions run on from its last stored session (agentic ticket 12): the
    same config, server, model and ctx, with `continue_from`. The old run is left as it is. Its id."""
    run = store.run(run_id)
    if run is None:
        raise RunError(f"no run {run_id}")
    suite = store.suite(run["suite"]) if run["kind"] == "suite" and run["suite"] else None
    if (suite or {}).get("kind") != "sessions":
        raise RunError(f"run {run_id} is not a sessions run: only a sessions run can be continued")
    if run["status"] in CANCELLABLE:
        raise RunError(f"run {run_id} is still {run['status']}: let it finish or cancel it first")
    if run["status"] not in CONTINUABLE:
        end = (run["result"] or {}).get("end") or run["status"]
        raise RunError(f"run {run_id} can't be continued: it finished ({end}); only a run cut off by a hang, a stop, "
                       "an error or the memory guard can")
    sessions.check_continuable(store, run)
    config = {**run["config"], "continue_from": run_id}
    return store.new_run("suite", status="queued", suite=run["suite"], config=config, model_id=run["model_id"],
                         server_id=run["server_id"], family=run["family"], ctx=run["ctx"], queued_at=time.time())


def drain(store, probe=None, stop=lambda: False):
    """Run queued runs until none is left or `stop()` says so: (the ids run, None), or (None, the live worker's
    {pid, created}) when another process is the worker. A Ctrl+C ends the current run as `interrupted` and leaves the
    rest queued."""
    holder = _acquire(store)
    if holder:
        return None, holder
    ran = []
    try:
        from . import trials
        # the previous worker died with this run in its hands
        _interrupted(store, [*store.mark_interrupted("suite"), *store.mark_interrupted(trials.KIND)])
        while not stop() and (run_id := store.next_queued()) is not None:
            run = store.run(run_id)
            if run["kind"] == trials.KIND:
                trials.execute(store, run_id, probe=probe)
            else:
                EXECUTORS[store.suite(run["suite"])["kind"]](store, run_id, probe=probe)
            ran.append(run_id)
    finally:
        _release(store)
    return ran, None


def cancel(store, run_id):
    """Cancel a queued run now, or ask a running one to stop (its worker stops the server within a second)."""
    run = store.run(run_id)
    if run is None or run["kind"] not in QUEUED_KINDS or run["status"] not in CANCELLABLE:
        status = run and f"a {run['kind']} run, {run['status']}"
        raise RunError(f"run {run_id} is {status or 'not there'}; only a queued or running suite run or trial can be "
                       "cancelled")
    started = store.db.execute("UPDATE runs SET status = 'cancelled', ended_at = ?, error = ? "
                               "WHERE id = ? AND status = 'queued'",
                               (time.time(), "cancelled before it started", run_id)).rowcount == 0
    if started:  # its worker reads the flag every tick
        store.update_run(run_id, cancel_requested=1)
    else:
        manifest.record(store, run_id)
    return store.run(run_id)
