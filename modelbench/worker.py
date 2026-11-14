"""The run queue: suite runs wait as `queued` rows and one worker runs them one at a time (one GPU), oldest first.

The worker is whichever app process holds the `worker` setting (its pid and start time); a second process only
queues, and the holder takes its run when it gets there. A holder that died left its lock and maybe a run `running`:
the next worker takes the lock over and marks that run `interrupted`; queued runs wait through a restart and run
when a worker drains the queue again.
"""

import os
import time

import psutil

from . import runs, speed
from .quality import suite as quality
from .runs import RunError

EXECUTORS = {"speed": speed.execute, "quality": quality.execute}
REQUIRED = {"speed": ("ladder", "output_tokens", "repetitions"), "quality": ("tests",)}  # config keys a run needs
CANCELLABLE = ("queued", "running")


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


def recover(store):
    """Runs left `running` by a worker that is gone are `interrupted`; their ids. Nothing while a worker lives."""
    return [] if worker(store) else store.mark_interrupted()


def enqueue(store, suite_name, server_name, model_name, ctx=None, port=None, flags=(), **overrides):
    """Queue a suite run: its id. `overrides` replace the suite's config keys (ladder, repetitions, tests, limit,
    ...)."""
    suite = store.suite(suite_name)
    if suite is None:
        raise RunError(f"no suite {suite_name!r}; `modelbench suites` lists them")
    server, model = runs.resolve(store, server_name, model_name, runs.ADAPTERS)
    config = {**suite["config"], **{k: v for k, v in overrides.items() if v is not None}}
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
    return store.new_run("suite", status="queued", suite=suite_name, config=config, model_id=model["id"],
                         server_id=server["id"], family=runs.FAMILIES[server["kind"]],
                         ctx=ctx or model["ctx"] or runs.DEFAULT_CTX, queued_at=time.time())


def drain(store, probe=None, stop=lambda: False):
    """Run queued runs until none is left or `stop()` says so: (the ids run, None), or (None, the live worker's
    {pid, created}) when another process is the worker. A Ctrl+C ends the current run as `interrupted` and leaves the
    rest queued."""
    holder = _acquire(store)
    if holder:
        return None, holder
    ran = []
    try:
        store.mark_interrupted("suite")  # the previous worker died with this run in its hands
        while not stop() and (run_id := store.next_queued()) is not None:
            run = store.run(run_id)
            EXECUTORS[store.suite(run["suite"])["kind"]](store, run_id, probe=probe)
            ran.append(run_id)
    finally:
        _release(store)
    return ran, None


def cancel(store, run_id):
    """Cancel a queued run now, or ask a running one to stop (its worker stops the server within a second)."""
    run = store.run(run_id)
    if run is None or run["kind"] != "suite" or run["status"] not in CANCELLABLE:
        status = run and f"a {run['kind']} run, {run['status']}"
        raise RunError(f"run {run_id} is {status or 'not there'}; only a queued or running suite run can be cancelled")
    started = store.db.execute("UPDATE runs SET status = 'cancelled', ended_at = ?, error = ? "
                               "WHERE id = ? AND status = 'queued'",
                               (time.time(), "cancelled before it started", run_id)).rowcount == 0
    if started:  # its worker reads the flag every tick
        store.update_run(run_id, cancel_requested=1)
    return store.run(run_id)
