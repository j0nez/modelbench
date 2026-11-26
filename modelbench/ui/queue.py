"""The queue and sweeps: what waits to run, and one setting run over several values."""

from nicegui import ui

from .. import app, profiles, sweeps, views, worker
from ..runs import ADAPTERS, RunError
from .shared import (
    LIVE,
    SAVE_PNG,
    SESSIONS,
    THINKING,
    _echart,
    _int,
    _notify_error,
    _progress_text,
    _sweep_title,
)


def queue_page(profile: str = "", model: str = "", server: str = "", suite: str = ""):
    """`profile`, or `model` and `server` (Home's "Benchmark instead"), and `suite` (the Suites page's Run…)
    start the forms chosen."""
    ui.label("Queue").classes("text-xl")
    with app.store() as s:
        about = {x["name"]: x["notes"] for x in s.suites()}
        kinds = {x["name"]: x["kind"] for x in s.suites()}
        suites = views.suite_labels(s)
        models = [m["name"] for m in s.models()]
        servers = [x["name"] for x in s.servers() if x["kind"] in ADAPTERS]
        saved = [p["name"] for p in s.profiles()]

    with ui.card().classes("w-full"):
        ui.label("Queue from profiles: every profile with every suite, in the order picked")
        with ui.row().classes("items-end gap-4 w-full"):
            chosen = ui.select(saved, label="profiles", multiple=True,
                               value=[profile] if profile in saved else []).props("use-chips").classes(
                "min-w-[20rem]").mark("queue-profiles")
            picked = ui.select(suites, label="suites", multiple=True, value=[suite] if suite in suites else []).props(
                "use-chips").classes("min-w-[20rem]").mark("queue-suites")

            def add_pairs():
                if not chosen.value or not picked.value:
                    _notify_error("pick one or more profiles and one or more suites")
                    return
                queued = []
                try:
                    with app.store() as s:
                        for name in chosen.value:
                            for suite_name in picked.value:
                                queued.append(profiles.enqueue(s, suite_name, name))
                except (RunError, ValueError) as exc:
                    _notify_error(f"{exc}" + (f" (queued before it: runs {queued})" if queued else ""))
                else:
                    ui.notify(f"queued {len(queued)} run{'s' if len(queued) > 1 else ''}")
                queue_list.refresh()

            ui.button("Queue", on_click=add_pairs).mark("queue-profiles-add")
        if not saved:
            ui.label("No profiles yet: the Profiles page makes them.").classes("text-sm text-gray-600")

    with ui.card().classes("w-full"):
        ui.label("Queue a one-off run")
        with ui.row().classes("items-end gap-4"):
            suite = ui.select(suites, label="suite", value=suite if suite in suites else next(iter(suites), None)
                              ).classes("w-64").mark("queue-suite")
            model = ui.select(models, label="model", with_input=True,
                              value=model if model in models else None).classes("w-64").mark("queue-model")
            server = ui.select(servers, label="server", value=server if server in servers else None).classes(
                "w-48").mark("queue-server")
            ctx = ui.number("ctx (default: the model's)", format="%d").classes("w-48")
            ladder = ui.input("ladder (default: the suite's)", placeholder="512, 4096, 12288").classes("w-56")
            reps = ui.number("repetitions", format="%d").classes("w-28")
            out = ui.number("output tokens", format="%d").classes("w-32")
            limit = ui.number("samples per test (tool use, instructions)", format="%d").classes("w-64")
            for field in (ladder, reps, out, limit):  # a sessions suite has none of these
                field.bind_visibility_from(suite, "value", backward=lambda name: kinds.get(name) != "sessions")
            thinking = ui.select({"": "the suite's", **THINKING}, label="thinking", value="").classes("w-56")
        flags = ui.input("extra server flags for this run", placeholder="--n-cpu-moe 30").classes("w-full")
        description = ui.label().classes("text-sm text-gray-600 max-w-[60rem]").mark("queue-suite-about")
        description.bind_text_from(suite, "value", lambda name: about.get(name) or "")

        def add():
            shown = kinds.get(suite.value) != "sessions"  # the hidden fields' values are not the run's
            try:
                with app.store() as s:
                    run_id = worker.enqueue(
                        s, suite.value, server.value, model.value, ctx=_int(ctx.value),
                        flags=views.parse_flags(flags.value or ""),
                        ladder=[int(x) for x in ladder.value.replace(",", " ").split()] if shown and ladder.value
                        else None, repetitions=_int(reps.value) if shown else None,
                        output_tokens=_int(out.value) if shown else None,
                        limit=_int(limit.value) if shown else None, thinking=thinking.value or None)
            except (RunError, ValueError) as exc:
                _notify_error(exc)
                return
            ui.notify(f"queued run {run_id}")
            queue_list.refresh()

        ui.button("Queue", on_click=add).mark("queue-add")

    @ui.refreshable
    def queue_list():
        with app.store() as s:
            holder = worker.worker(s)
            running = s.runs(limit=20, status=("running",))
            order = s.queued()
            queued = {r["id"]: r for r in s.runs(limit=500, status=("queued",))}
        paused = SESSIONS.any_running()
        ui.label(("worker: process " + str(holder["pid"]) if holder else "worker: idle") +
                 (" (waits while a server started from the Servers page runs)" if paused else "")).classes("text-sm")
        for r in running:
            with ui.card().props("flat bordered").classes("w-full p-3 gap-1"):
                with ui.row().classes("items-center gap-4"):
                    ui.link(f"run {r['id']}", f"/run/{r['id']}")
                    ui.label(f"running: {r['kind']} {r['suite'] or ''} {r['model'] or ''} on {r['server'] or ''}, "
                             f"{views.duration(views.took(r))} so far")
                    if r["kind"] in worker.QUEUED_KINDS:
                        ui.button("Stop", icon="stop", on_click=lambda r=r: _cancel(r["id"])).props(
                            "flat dense color=negative")
                p = views.progress(r)
                ui.label(_progress_text(p)).classes("text-sm text-gray-600")
                bar = ui.linear_progress(p["fraction"] or 0, show_value=False, size="8px").props("rounded")
                if p["fraction"] is None:
                    bar.props("indeterminate")
        for place, run_id in enumerate(order):
            r = queued[run_id]
            with ui.row().classes("items-center gap-2"):
                ui.label(f"{place + 1}.")
                ui.link(f"run {run_id}", f"/run/{run_id}")
                what = views.queued_what(r["config"])
                profile = f" (profile {r['config']['profile']})" if r["config"].get("profile") else ""
                ui.label(f"queued: {r['suite']} {r['model']} on {r['server']}{profile}, {what}"
                         + (f", flags {views.flags_text(r['config']['flags'])}" if r["config"].get("flags") else "")
                         + (f", {note}" if (note := views.ctx_note(r)) else ""))
                ui.button(icon="arrow_upward", on_click=lambda i=run_id: _move(i, -1)).props("flat dense")
                ui.button(icon="arrow_downward", on_click=lambda i=run_id: _move(i, 1)).props("flat dense")
                ui.button("Cancel", on_click=lambda i=run_id: _cancel(i)).props("flat dense color=negative")
        if not running and not order:
            ui.label("Nothing queued or running.")

    def _move(run_id, step):
        with app.store() as s:
            s.move_queued(run_id, step)
        queue_list.refresh()

    def _cancel(run_id):
        try:
            with app.store() as s:
                worker.cancel(s, run_id)
        except RunError as exc:
            _notify_error(exc)
        queue_list.refresh()

    queue_list()
    ui.timer(2.0, queue_list.refresh)


SWEEP_METRICS = {"decode_tps": ("decode tok/s", 1), "prefill_tps": ("prefill tok/s", 0), "score": ("quality score", 3),
                 "vram_mib": ("VRAM peak GiB", 1), "ram_mib": ("RAM peak GiB", 1), "commit_mib": ("commit peak GiB", 1)}
SWEEP_COLUMNS = ("value", "state", "runs", *(label for label, _ in SWEEP_METRICS.values()), "note")
SWEEP_VERDICTS = {"best": "the best, apart from the rest", "too few repetitions to tell": "too few repetitions to tell",
                  "only one value": "the only value that ran"}


def _sweep_cell(row, best, metric, digits):
    """A metric's mean ± half its interval (memory in GiB), with the best value marked and the ones tied with it."""
    value = row[metric]
    if value is None:
        return "-"
    if isinstance(value, dict):
        text = f"{value['mean']:.{digits}f}"
        if value["ci"]:
            text += f" ±{(value['ci'][1] - value['ci'][0]) / 2:.{digits}f}"
    else:
        text = f"{value / 1024:.{digits}f}"
    b = best.get(metric)
    if b and row["value"] == b["value"]:
        text += " ★ best"
    elif b and row["value"] in b["tied"]:
        text += " (= best)"
    return text


def _sweep_chart(result, metric, title, digits):
    """The metric against the value: a bar per value (its mean) and its 95 % interval as two ticks."""
    rows = result["rows"]
    scale = 1 / 1024 if metric in sweeps.MEMORY else 1

    def mean(r):
        v = r[metric]
        return None if v is None else round((v["mean"] if isinstance(v, dict) else v) * scale, digits)

    def end(r, i):
        v = r[metric]
        return round(v["ci"][i], digits) if isinstance(v, dict) and v["ci"] else None

    categories = [str(r["value"]) + (" (doesn't fit)" if r["state"] == sweeps.DOES_NOT_FIT else "") for r in rows]
    tick = {"type": "scatter", "symbol": "rect", "symbolSize": [18, 2], "color": "#5f6368", "z": 3}
    return _echart({
        "title": {"text": title, "textStyle": {"fontSize": 13}}, "animation": False,
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}}, "toolbox": SAVE_PNG,
        "grid": {"left": 60, "right": 20, "top": 45, "bottom": 40},
        "xAxis": {"type": "category", "data": categories, "name": result["sweep"]["setting"]},
        "yAxis": {"type": "value", "min": 0},
        "series": [{"name": title, "type": "bar", "data": [mean(r) for r in rows],
                    "label": {"show": True, "position": "insideTop", "fontSize": 11}},
                   {**tick, "name": "95 % interval, low", "data": [end(r, 0) for r in rows]},
                   {**tick, "name": "95 % interval, high", "data": [end(r, 1) for r in rows]}],
    }).classes("w-full h-64")


def sweep_page(sweep_id: str):
    with app.store() as s:
        sweep = s.sweep(_int(sweep_id))
    if sweep is None:
        ui.label(f"No sweep {sweep_id}.")
        return
    base = sweep["base"]
    ui.label(f"Sweep {_sweep_title(sweep)}").classes("text-xl")
    ui.label(f"base: {base['server']} · {base['model']} · ctx {base['ctx'] or 'the model'}"
             f"'s · {views.flags_text(profiles.flags(base)) or '(no flags)'}").classes("text-sm font-mono")
    if command := sweeps.bench_command(sweep):
        ui.label(f"faster through llama-bench (speed only): {views.flags_text(command)}").classes(
            "text-sm text-gray-600 font-mono")

    @ui.refreshable
    def body():
        with app.store() as s:
            result = sweeps.result(s, sweep["id"])
        best = result["best"]
        rows = [{"value": str(r["value"]), "state": r["state"], "runs": " ".join(f"#{x['id']}" for x in r["runs"]),
                 "note": r["note"] or "", **{label: _sweep_cell(r, best, m, d)
                                            for m, (label, d) in SWEEP_METRICS.items()}} for r in result["rows"]]
        ui.table(columns=[{"name": c, "label": c, "field": c, "align": "left"} for c in SWEEP_COLUMNS],
                 rows=rows).props("dense flat").classes("w-full").mark("sweep-table")
        ui.label("Means with their 95 % interval. ★ best per metric; '(= best)': its interval overlaps the best's, "
                 "no real difference. Memory is one peak per run: within 5 % of the lowest is no real difference. "
                 "A value the memory guard stopped doesn't fit and is never best.").classes(
            "text-sm text-gray-500 max-w-[60rem]")
        for m, b in best.items():
            others = ", ".join(str(v) for v in b["tied"] if v != b["value"])
            text = f"no real difference to {others}" if b["verdict"] == "no real difference" else \
                SWEEP_VERDICTS[b["verdict"]]
            ui.label(f"{SWEEP_METRICS[m][0]}: {b['value']}, {text}").classes("text-sm")
        if best:
            with ui.row().classes("items-end gap-4"):
                by = ui.select({m: SWEEP_METRICS[m][0] for m in best}, label="best by",
                               value=next(iter(best))).classes("w-56").mark("sweep-save-by")

                def save():
                    value = best[by.value]["value"]
                    try:
                        with app.store() as s:
                            saved = sweeps.save_profile(s, sweep["id"], value)
                    except ValueError as exc:
                        _notify_error(f"not saved: {exc}")
                        return
                    ui.notify(f"{saved['name']} saved: {sweep['profile']} with {sweep['setting']} {value}")

                ui.button("Save the best as a profile", on_click=save).mark("sweep-save")
        for m, (label, digits) in SWEEP_METRICS.items():
            if any(r[m] is not None for r in result["rows"]):
                _sweep_chart(result, m, label, digits)
        return any(r["state"] in LIVE for r in result["rows"])

    if body():
        ui.timer(5.0, body.refresh)
