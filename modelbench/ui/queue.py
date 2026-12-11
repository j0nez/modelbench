"""The queue and sweeps: what waits to run, and one setting run over several values."""

from nicegui import ui

from .. import app, profiles, sweeps, views, worker
from ..runs import ADAPTERS, RunError
from . import style
from .shared import (
    LIVE,
    SAVE_PNG,
    SESSIONS,
    STATUS_COLOURS,
    THINKING,
    _echart,
    _int,
    _notify_error,
    _progress_text,
    _sweep_title,
)

CSS = """
.mb-qform{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:14px 14px;width:100%;
  align-items:start}
.mb-qform>*{min-width:0}
.mb-qform .wide{grid-column:1/-1}
.mb-qpick{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr) auto;gap:14px;width:100%;align-items:start}
@media (max-width:900px){.mb-qpick{grid-template-columns:minmax(0,1fr)}}
.mb-qpick>*{min-width:0}
.mb-about{background:var(--sunken);border:1px solid var(--border);border-radius:8px;padding:12px 14px;width:100%}
.mb-about .txt{color:var(--text-2);font-size:12.5px;line-height:1.55;max-width:100ch}
.mb-qstat{display:flex;align-items:center;gap:10px;width:100%;flex-wrap:wrap}
.mb-qitem{display:grid;grid-template-columns:1.6rem 3.6rem minmax(0,1fr) auto;gap:4px 12px;align-items:center;
  padding:10px 2px;width:100%}
.mb-qitem+.mb-qitem{border-top:1px solid var(--border)}
.mb-qitem .pos{color:var(--text-3);font-variant-numeric:tabular-nums;text-align:right}
.mb-qitem .id{font-family:"Cascadia Mono",Consolas,monospace;font-size:12.5px;text-decoration:none}
.mb-qitem .what{font-weight:600}
.mb-qitem .full{grid-column:3/-1}
.mb-sweep-charts{display:grid;grid-template-columns:repeat(auto-fill,minmax(440px,1fr));gap:16px;width:100%}
.mb-sweep-charts>*{min-width:0}
.mb-verdicts{display:flex;flex-direction:column;gap:6px}
.mb-verdicts .q-icon{color:var(--good)}
"""

# what each of the one-off form's settings means, for its tooltip
TIPS = {
    "ctx": "The context window, in tokens, the server starts with. Blank: the model's own. A suite whose prompts "
           "need more raises it for the run; a ctx typed here is kept, and prompts that don't fit are skipped.",
    "ladder": "Speed suites: the prompt sizes to time, in tokens, comma separated. Each size is one rung of the "
              "ladder: decode and prefill speed are measured at each.",
    "reps": "Speed suites: how many times each prompt size is timed. More repetitions give a narrower 95 % "
            "interval, so smaller differences between two runs count as real.",
    "out": "Speed suites: how many tokens the model writes per request. Decode speed is measured over these.",
    "limit": "Test suites: how many samples of each test to run (the same first N every run). Fewer is quicker "
             "and less certain.",
    "thinking": "Whether a reasoning model thinks before it answers. Blank: as the suite says.",
    "flags": "Extra command-line flags for the inference server, for this run only, e.g. --n-cpu-moe 30.",
}


def _field(element, hint, tip):
    """A form field with its short hint under it and its meaning as a tooltip."""
    element.props(f'hint="{hint}"').tooltip(tip)
    return element


def queue_page(profile: str = "", model: str = "", server: str = "", suite: str = ""):
    """`profile`, or `model` and `server` (Home's "Benchmark instead"), and `suite` (the Suites page's Run…)
    start the forms chosen."""
    ui.add_css(CSS)
    with app.store() as s:
        every = {x["name"]: x for x in s.suites()}
        stats = s.suite_runs()
        suites = views.suite_labels(s)
        models = [m["name"] for m in s.models()]
        servers = [x["name"] for x in s.servers() if x["kind"] in ADAPTERS]
        saved = [p["name"] for p in s.profiles()]
    about = {name: x["notes"] for name, x in every.items()}
    kinds = {name: x["kind"] for name, x in every.items()}

    page = ui.column().classes("mb-page")
    with page:
        with style.header("Queue", "Line up benchmark runs. A run is one suite (a set of tests) on one model and "
                                   "server; the queue runs them one at a time, in this order."):
            ui.button("Suites", icon="science", on_click=lambda: ui.navigate.to("/suites"), color=None).props(
                "flat")
            ui.button("Profiles", icon="tune", on_click=lambda: ui.navigate.to("/profiles"), color=None).props(
                "outline")

        style.section("In the queue")
        status = ui.column().classes("mb-card gap-0")

        style.section("Queue from profiles", "Profiles", "/profiles")
        with style.card():
            style.hint("A profile is a saved model, server and server flags. Every profile picked runs every suite "
                       "picked, in the order picked: two profiles and three suites queue six runs.")
            with ui.element("div").classes("mb-qpick"):
                chosen = ui.select(saved, label="Profiles", multiple=True,
                                   value=[profile] if profile in saved else []).props("use-chips").mark(
                    "queue-profiles")
                picked = ui.select(suites, label="Suites", multiple=True,
                                   value=[suite] if suite in suites else []).props("use-chips").mark("queue-suites")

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

                ui.button("Queue", icon="playlist_add", on_click=add_pairs).classes("h-10").mark(
                    "queue-profiles-add")
            if not saved:
                style.empty("info", "No profiles yet: the Profiles page makes them.")

        style.section("Queue a one-off run", "Suites", "/suites")
        with style.card():
            style.hint("Pick a suite, a model and a server. The rest is optional: a blank field keeps the suite's or "
                       "the model's own setting. Hover a field for what it does.")
            with ui.element("div").classes("mb-qform"):
                suite = ui.select(suites, label="Suite", value=suite if suite in suites else next(iter(suites), None)
                                  ).mark("queue-suite")
                model = ui.select(models, label="Model", with_input=True,
                                  value=model if model in models else None).mark("queue-model")
                server = ui.select(servers, label="Server", value=server if server in servers else None).mark(
                    "queue-server")

            @ui.refreshable
            def suite_about(name):
                suite_row = every.get(name)
                if not suite_row:
                    return
                with ui.row().classes("items-center gap-2 w-full"):
                    ui.icon("science", size="16px").classes("text-[var(--text-3)]")
                    ui.label(name).classes("font-semibold")
                    style.pill(views.measures(suite_row, every), "primary")
                    ui.space()
                    took = stats.get(name, {})
                    ui.label(f"typical run {views.duration(took.get('took_s'))} · {took.get('runs', 0)} runs so far"
                             ).classes("mb-small").tooltip("The median time of this suite's finished runs on this PC, "
                                                           "and how many runs it has.")
                ui.label(about.get(name) or "No description.").classes("txt").mark("queue-suite-about")

            with ui.column().classes("mb-about gap-1"):
                suite_about(suite.value)
            suite.on_value_change(lambda e: suite_about.refresh(e.value))

            ui.label("Optional settings").classes("mb-lab mt-1")

            def speed_only(name):
                return kinds.get(name) == "speed"

            def tests_only(name):
                return kinds.get(name) == "quality"

            with ui.element("div").classes("mb-qform"):
                ctx = _field(ui.number("Context (ctx)", format="%d"), "blank: the model's", TIPS["ctx"])
                thinking = _field(ui.select({"": "the suite's", **THINKING}, label="Thinking", value=""),
                                  "on or off for reasoning models", TIPS["thinking"])
                ladder = _field(ui.input("Prompt sizes (ladder)", placeholder="512, 4096, 12288"),
                                "tokens; blank: the suite's", TIPS["ladder"])
                reps = _field(ui.number("Repetitions", format="%d"), "per prompt size; blank: the suite's",
                              TIPS["reps"])
                out = _field(ui.number("Output tokens", format="%d"), "per request; blank: the suite's", TIPS["out"])
                limit = _field(ui.number("Samples per test", format="%d"), "blank: the suite's", TIPS["limit"])
                for field in (ladder, reps, out):
                    field.bind_visibility_from(suite, "value", backward=speed_only)
                limit.bind_visibility_from(suite, "value", backward=tests_only)
                flags = _field(ui.input("Extra server flags", placeholder="--n-cpu-moe 30"),
                               "for this run only", TIPS["flags"]).classes("wide")

            def add():
                # a hidden field's value isn't the run's
                speed, tests = speed_only(suite.value), tests_only(suite.value)
                try:
                    with app.store() as s:
                        run_id = worker.enqueue(
                            s, suite.value, server.value, model.value, ctx=_int(ctx.value),
                            flags=views.parse_flags(flags.value or ""),
                            ladder=[int(x) for x in ladder.value.replace(",", " ").split()] if speed and ladder.value
                            else None, repetitions=_int(reps.value) if speed else None,
                            output_tokens=_int(out.value) if speed else None,
                            limit=_int(limit.value) if tests else None, thinking=thinking.value or None)
                except (RunError, ValueError) as exc:
                    _notify_error(exc)
                    return
                ui.notify(f"queued run {run_id}")
                queue_list.refresh()

            with ui.row().classes("items-center gap-3"):
                ui.button("Queue", icon="playlist_add", on_click=add).mark("queue-add")
                ui.label("It starts when the runs before it are done.").classes("mb-small")

    @ui.refreshable
    def queue_list():
        with app.store() as s:
            holder = worker.worker(s)
            running = s.runs(limit=20, status=("running",))
            order = s.queued()
            queued = {r["id"]: r for r in s.runs(limit=500, status=("queued",))}
        paused = SESSIONS.any_running()
        with ui.element("div").classes("mb-qstat"):
            if holder:
                style.pill("worker busy", "primary").tooltip(f"The queue's worker, process {holder['pid']}, is "
                                                             "running the queue.")
            else:
                style.pill("worker idle", "grey").tooltip("No run is being worked on. The app's worker checks the "
                                                          "queue every few seconds and starts the next run.")
            if paused:
                style.pill("waiting", "warning").tooltip("A server started from the Servers page runs: the queue "
                                                         "waits until it stops, so two models never share the PC.")
            ui.space()
            ui.label(f"{len(running)} running · {len(order)} queued").classes("mb-small")
        if not running and not order:
            with ui.element("div").classes("mt-2"):
                style.empty("inbox", "Nothing queued or running. Queue a run below; it starts within seconds.")
            return
        for r in running:
            with ui.element("div").classes("mb-qitem"):
                ui.icon("play_circle", size="18px").classes("pos text-[var(--accent)]")
                ui.link(f"#{r['id']}", f"/run/{r['id']}").classes("id")
                with ui.row().classes("items-center gap-2 min-w-0"):
                    ui.label(r["suite"] or r["kind"]).classes("what")
                    ui.label(f"{r['model'] or '-'} on {r['server'] or '-'}")
                    style.pill("running", STATUS_COLOURS["running"])
                    ui.label(f"{views.duration(views.took(r))} so far").classes("mb-small")
                with ui.row().classes("gap-1 no-wrap"):
                    if r["kind"] in worker.QUEUED_KINDS:
                        ui.button("Stop", icon="stop", on_click=lambda r=r: _cancel(r["id"])).props(
                            "flat dense color=negative")
                p = views.progress(r)
                with ui.column().classes("full gap-1"):
                    bar = ui.linear_progress(p["fraction"] or 0, show_value=False, size="6px").props("rounded")
                    if p["fraction"] is None:
                        bar.props("indeterminate")
                    ui.label(_progress_text(p)).classes("mb-small")
        for place, run_id in enumerate(order):
            r = queued[run_id]
            what = views.queued_what(r["config"])
            details = [what]
            if r["config"].get("flags"):
                details.append(f"flags {views.flags_text(r['config']['flags'])}")
            if note := views.ctx_note(r):
                details.append(note)
            with ui.element("div").classes("mb-qitem"):
                ui.label(f"{place + 1}.").classes("pos")
                ui.link(f"#{run_id}", f"/run/{run_id}").classes("id")
                with ui.column().classes("gap-0 min-w-0"):
                    with ui.row().classes("items-center gap-2 min-w-0"):
                        ui.label(r["suite"] or r["kind"]).classes("what")
                        ui.label(f"{r['model']} on {r['server']}")
                        style.pill("queued", "grey")
                        if r["config"].get("profile"):
                            style.pill(f"profile {r['config']['profile']}", "primary")
                    ui.label(", ".join(details)).classes("mb-small")
                with ui.row().classes("gap-0 no-wrap"):
                    ui.button(icon="arrow_upward", on_click=lambda i=run_id: _move(i, -1)).props(
                        "flat dense round").tooltip("Run it earlier")
                    ui.button(icon="arrow_downward", on_click=lambda i=run_id: _move(i, 1)).props(
                        "flat dense round").tooltip("Run it later")
                    ui.button("Cancel", on_click=lambda i=run_id: _cancel(i)).props("flat dense color=negative")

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

    with status:
        queue_list()
    ui.timer(2.0, queue_list.refresh)


SWEEP_METRICS = {"decode_tps": ("decode tok/s", 1), "prefill_tps": ("prefill tok/s", 0), "score": ("quality score", 3),
                 "vram_mib": ("VRAM peak GiB", 1), "ram_mib": ("RAM peak GiB", 1), "commit_mib": ("commit peak GiB", 1)}
SWEEP_COLUMNS = ("value", "state", "runs", *(label for label, _ in SWEEP_METRICS.values()), "note")
SWEEP_VERDICTS = {"best": "the best, apart from the rest", "too few repetitions to tell": "too few repetitions to tell",
                  "only one value": "the only value that ran"}
SWEEP_TIPS = {"decode tok/s": "Writing speed: tokens the model generates per second (higher is better).",
              "prefill tok/s": "Reading speed: prompt tokens processed per second (higher is better).",
              "quality score": "The share of test samples passed, 0 to 1 (higher is better).",
              "VRAM peak GiB": "The most graphics-card memory in use during the run (lower is better).",
              "RAM peak GiB": "The most system memory in use during the run (lower is better).",
              "commit peak GiB": "The most committed memory (RAM plus page file) during the run (lower is better); "
                                 "near the commit limit a PC can crash."}
STATE_SLOT = ("""<q-td :props="props"><span :class="'mb-pill ' + props.row.state_colour">"""
              "{{ props.value }}</span></q-td>")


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
        "grid": {"left": 50, "right": 20, "top": 45, "bottom": 50},
        "xAxis": {"type": "category", "data": categories, "name": result["sweep"]["setting"],
                  "nameLocation": "middle", "nameGap": 28},
        "yAxis": {"type": "value", "min": 0},
        "series": [{"name": title, "type": "bar", "data": [mean(r) for r in rows], "barMaxWidth": 56,
                    "label": {"show": True, "position": "insideTop", "fontSize": 11}},
                   {**tick, "name": "95 % interval, low", "data": [end(r, 0) for r in rows]},
                   {**tick, "name": "95 % interval, high", "data": [end(r, 1) for r in rows]}],
    }).classes("w-full h-64")


def sweep_page(sweep_id: str):
    ui.add_css(CSS)
    with app.store() as s:
        sweep = s.sweep(_int(sweep_id))
    page = ui.column().classes("mb-page")
    if sweep is None:
        with page:
            style.header("Sweep")
            with style.card():
                style.empty("search_off", f"No sweep {sweep_id}.")
        return
    base = sweep["base"]
    with page:
        style.header(f"Sweep {_sweep_title(sweep)}",
                     f"One setting ({sweep['setting']}) run at several values, everything else held fixed: which "
                     "value is best for speed, quality and memory.")
        style.section("Held fixed")
        with style.card():
            style.kv([("profile", sweep["profile"]), ("server", base["server"]), ("model", base["model"]),
                      ("ctx", f"{base['ctx']:,}" if base["ctx"] else "the model's"),
                      ("flags", views.flags_text(profiles.flags(base)) or "(no flags)"),
                      ("swept", f"{sweep['setting']}: {', '.join(map(str, sweep['values']))}"),
                      ("suites", ", ".join(sweep["suites"]))])
            if command := sweeps.bench_command(sweep):
                ui.label("Faster through llama-bench (speed only), as one command:").classes("mb-small")
                ui.label(views.flags_text(command)).classes("mb-cmd w-full")

    @ui.refreshable
    def body():
        with app.store() as s:
            result = sweeps.result(s, sweep["id"])
        best = result["best"]
        rows = [{"value": str(r["value"]), "state": r["state"], "runs": " ".join(f"#{x['id']}" for x in r["runs"]),
                 "note": r["note"] or "", "state_colour": STATUS_COLOURS.get(r["state"], "negative" if r["state"] ==
                                                                             sweeps.DOES_NOT_FIT else "grey"),
                 **{label: _sweep_cell(r, best, m, d) for m, (label, d) in SWEEP_METRICS.items()}}
                for r in result["rows"]]
        style.section("Per value")
        style.hint("Means with their 95 % interval. ★ best per metric; (= best): its interval overlaps the best's, "
                   "so no real difference. Memory is one peak per run: within 5 % of the lowest is no real "
                   "difference. A value the memory guard stopped doesn't fit and is never best.")
        table = ui.table(columns=[{"name": c, "label": c, "field": c, "align": "left",
                                   "headerStyle": "white-space:normal;vertical-align:bottom",
                                   **({"headerClasses": "cursor-help"} if c in SWEEP_TIPS else {}),
                                   **({"style": "white-space:normal;min-width:9rem"} if c == "note" else {})}
                                  for c in SWEEP_COLUMNS], rows=rows).props("dense").classes(
            "w-full mt-2").mark("sweep-table")
        table.add_slot("body-cell-state", STATE_SLOT)
        for column, tip in SWEEP_TIPS.items():
            table.add_slot(f"header-cell-{column}", f'<q-th :props="props" title="{tip}">{{{{ props.col.label }}}}'
                                                    "</q-th>")
        if best:
            style.section("Best value")
            with style.card():
                with ui.element("div").classes("mb-verdicts"):
                    for m, b in best.items():
                        others = ", ".join(str(v) for v in b["tied"] if v != b["value"])
                        text = f"no real difference to {others}" if b["verdict"] == "no real difference" else \
                            SWEEP_VERDICTS[b["verdict"]]
                        with ui.row().classes("items-center gap-2 no-wrap"):
                            ui.icon("emoji_events", size="16px")
                            ui.label(f"{SWEEP_METRICS[m][0]}: {b['value']}, {text}")
                with ui.row().classes("items-end gap-3 mt-1"):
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

                    ui.button("Save the best as a profile", icon="bookmark_add", on_click=save).classes("h-10").mark(
                        "sweep-save")
                style.hint(f"A new profile: {sweep['profile']} with {sweep['setting']} at the value best by the "
                           "metric picked.")
        charts = [(m, label, digits) for m, (label, digits) in SWEEP_METRICS.items()
                  if any(r[m] is not None for r in result["rows"])]
        if charts:
            style.section("Charts")
            with ui.element("div").classes("mb-sweep-charts"):
                for m, label, digits in charts:
                    with ui.column().classes("mb-card p-2"):
                        _sweep_chart(result, m, label, digits)
        return any(r["state"] in LIVE for r in result["rows"])

    with page:
        live = body()
    if live:
        ui.timer(5.0, body.refresh)
