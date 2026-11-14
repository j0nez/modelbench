"""The results table and one run's page: live while it runs, stored afterwards."""

from nicegui import run, ui

from .. import app, compare, views, worker
from ..quality import viewer
from ..runs import RunError
from .shared import (
    DEPTH_ABOUT,
    HWINFO_HINT,
    LEVEL_COLOURS,
    LIVE,
    REFRESH,
    SESSIONS,
    LiveChart,
    _depth_heatmap,
    _notify_error,
    _progress_text,
)

# (field, header, align): every column the results table can show; DEFAULT_COLUMNS are on until the owner picks
RESULT_COLUMNS = [
    ("id", "Run", "right"), ("started", "Started", "left"), ("status", "Status", "left"), ("what", "Suite", "left"),
    ("model", "Model", "left"), ("quant", "Quant", "left"), ("server", "Server", "left"),
    ("backend", "Backend", "left"), ("ctx", "Ctx", "right"), ("took_s", "Took", "right"),
    ("decode_tps", "Decode tok/s p50", "right"), ("prefill_tps", "Prefill tok/s p50", "right"),
    ("ttft_ms", "TTFT ms p50", "right"), ("prompts", "Prompt tokens", "right"),
    ("decode_first", "Decode (1st)", "right"),
    ("quality", "Quality score", "right"), ("load_s", "Load s", "right"), ("ram_pct", "RAM peak %", "right"),
    ("ram_net_gib", "RAM +GiB", "right"), ("commit_pct", "Commit peak %", "right"),
    ("commit_net_gib", "Commit +GiB", "right"), ("vram_gib", "VRAM peak GiB", "right"),
    ("gpu_temp", "GPU °C peak", "right"), ("cpu_temp", "CPU °C peak", "right"), ("spill", "Spill", "left"),
    ("flags", "Run flags", "left"), ("launch", "Launch flags", "left"), ("build", "Build", "left"),
    ("driver", "Driver", "left"), ("machine", "Machine", "left"), ("profile", "Profile", "left"),
    ("sha256", "SHA-256", "left"),
    ("error", "Error", "left"),
]
DEFAULT_COLUMNS = ["id", "started", "status", "what", "model", "quant", "server", "took_s", "decode_tps",
                   "prefill_tps", "quality", "ram_pct", "vram_gib", "gpu_temp", "machine", "flags"]

QUALITY_COLUMNS = [
    ("id", "Run", 70), ("started", "Started", 130), ("test", "Test", 190), ("model", "Model", 170),
    ("quant", "Quant", 80), ("server", "Server", 120), ("backend", "Backend", 85), ("ctx", "Ctx", 75),
    ("n", "Samples", 85), ("score", "Score", 80), ("passed", "Passed", 80), ("errors", "Errors", 75),
    ("loop_rate", "Loop rate", 90), ("text_loop_rate", "Text loop rate", 120), ("turns", "Turns", 75),
    ("ends", "Ended by", 170), ("output_tokens", "Output tokens", 115), ("time_s", "s per sample", 105),
    ("status", "Status", 90), ("flags", "Run flags", 160), ("launch", "Launch flags", 260), ("build", "Build", 200),
    ("machine", "Machine", 150), ("sha256", "SHA-256", 90),
]

# a run's status as a badge (Quasar colours); its words always beside the colour
STATUS_COLOURS = {"done": "positive", "running": "primary", "queued": "grey-6", "failed": "negative",
                  "aborted-memory": "negative", "cancelled": "warning", "interrupted": "warning"}
_STATUS_JS = ", ".join(f"'{k}': '{v}'" for k, v in STATUS_COLOURS.items())
STATUS_BADGE = f"""<q-td :props="props">
    <q-badge :color="({{{_STATUS_JS}}})[props.value] || 'grey'" :label="props.value" />
    <q-tooltip v-if="props.row.error" max-width="40rem">{{{{ props.row.error }}}}</q-tooltip></q-td>"""
TOOK_FORMAT = ("v => v == null ? '' : v < 60 ? Math.round(v) + ' s' : v < 3600 ? Math.floor(v / 60) + ' m ' + "
               "String(Math.round(v % 60)).padStart(2, '0') + ' s' : Math.floor(v / 3600) + ' h ' + "
               "String(Math.floor(v % 3600 / 60)).padStart(2, '0') + ' m'")


def _table_columns(columns):
    out = []
    for field, header, align in columns:
        column = {"name": field, "label": header, "field": field, "align": align, "sortable": True}
        if field == "took_s":
            column[":format"] = TOOK_FORMAT
        out.append(column)
    return out


def _rows(runs):
    """(a row per run, a row per quality test of each run)."""
    return ([{**views.result_row(r), "what": r["suite"] or r["kind"]} for r in runs],
            [row for r in runs for row in views.quality_rows(r)])


def _matches(row, text):
    return not text or text.lower() in " ".join(str(v) for v in row.values() if v is not None).lower()


def results_page():
    with app.store() as s:
        rows, test_rows = _rows(s.runs(limit=1000))
        shown = s.setting("results_columns") or DEFAULT_COLUMNS
    data = {"rows": rows, "tests": test_rows}

    with ui.row().classes("w-full items-center gap-4"):
        ui.label("Results").classes("text-xl")
        ui.space()
        compare_button = ui.button("Compare ticked runs").props("unelevated")
    with ui.row().classes("w-full items-end gap-4"):
        search = ui.input("search model, server, flags, error…").props("clearable dense outlined").classes("w-80")
        statuses = ui.select(list(STATUS_COLOURS), label="status", multiple=True).props(
            "dense outlined use-chips clearable").classes("w-64")
        suites = ui.select(sorted({r["what"] for r in rows}), label="suite", multiple=True).props(
            "dense outlined use-chips clearable").classes("w-56")
        machines = ui.select(sorted({r["machine"] for r in rows if r["machine"]}), label="machine", multiple=True
                             ).props("dense outlined use-chips clearable").classes("w-56")
        with_results = ui.switch("only runs with results", value=True)
        ui.space()
        columns = ui.select({f: h for f, h, _ in RESULT_COLUMNS}, label="columns", multiple=True, value=shown).props(
            "dense outlined options-dense max-values=40").classes("w-72")

    with ui.tabs().props("align=left dense").classes("w-full") as tabs:
        runs_tab, tests_tab = ui.tab("Runs"), ui.tab("Quality per test")
    with ui.tab_panels(tabs, value=runs_tab).classes("w-full"):
        with ui.tab_panel(runs_tab).classes("p-0"):
            table = ui.table(columns=_table_columns(RESULT_COLUMNS), rows=[], row_key="id", selection="multiple",
                             pagination={"rowsPerPage": 50, "sortBy": "id", "descending": True}).props(
                "dense flat bordered wrap-cells").classes("w-full").mark("results-table")
            table.add_slot("body-cell-status", STATUS_BADGE)
            table.add_slot("body-cell-id", """<q-td :props="props">
                <a :href="'/run/' + props.value" class="text-primary">#{{ props.value }}</a></q-td>""")
            table.on("rowClick", lambda e: ui.navigate.to(f"/run/{e.args[1]['id']}"))
            empty = ui.label("").classes("text-sm text-gray-500 p-2")
        with ui.tab_panel(tests_tab).classes("p-0"):
            tests_table = ui.table(columns=[{"name": f, "label": h, "field": f, "align": "left", "sortable": True}
                                            for f, h, _ in QUALITY_COLUMNS], rows=[], row_key="key",
                                   pagination={"rowsPerPage": 50, "sortBy": "id", "descending": True}).props(
                "dense flat bordered").classes("w-full")
            tests_table.add_slot("body-cell-status", STATUS_BADGE)
            tests_table.on("rowClick", lambda e: ui.navigate.to(f"/run/{e.args[1]['id']}"))

    def apply():
        text = search.value or ""
        keep = [r for r in data["rows"] if (not statuses.value or r["status"] in statuses.value)
                and (not suites.value or r["what"] in suites.value)
                and (not machines.value or r["machine"] in machines.value)
                and (not with_results.value or r["status"] in ("running", "queued") or r["decode_tps"].strip(" -/")
                     or r["quality"] is not None)
                and _matches(r, text)]
        table.rows = keep
        hidden = len(data["rows"]) - len(keep)
        empty.text = f"{hidden} runs hidden by the filters above" if hidden else ""
        tests_table.rows = [{**r, "key": f"{r['id']}-{r['test']}"} for r in data["tests"] if _matches(r, text)]

    def set_columns():
        table.props["visible-columns"] = list(columns.value or DEFAULT_COLUMNS)
        table.update()
        with app.store() as s:
            s.set_setting("results_columns", list(columns.value or DEFAULT_COLUMNS))

    for control in (search, statuses, suites, machines, with_results):
        control.on_value_change(apply)
    columns.on_value_change(set_columns)
    table.props["visible-columns"] = list(shown)
    apply()

    async def compare_selected():
        ids = sorted(row["id"] for row in table.selected)
        if not 2 <= len(ids) <= 4:
            ui.notify("tick 2 to 4 runs: the oldest is the baseline (the Compare page can change it)")
            return
        ui.navigate.to(f"/compare/{','.join(map(str, ids))}")

    compare_button.on_click(compare_selected)

    def refresh():  # runs finish and new ones start while the page is open
        with app.store() as s:
            fresh, fresh_tests = _rows(s.runs(limit=1000))
        if fresh != data["rows"] or fresh_tests != data["tests"]:
            data["rows"], data["tests"] = fresh, fresh_tests
            apply()

    ui.timer(5.0, refresh)


# chart -> (title, y axis, [(series, unit, telemetry field)]); one quantity per chart, never two y scales
RUN_CHARTS = {
    "memory": ("RAM and commit", "%", [("RAM", "%", "ram_pct"), ("commit", "%", "commit_pct")]),
    "vram": ("VRAM", "MiB", [("card", "MiB", "gpu_used_mib"), ("server dedicated", "MiB", "proc_dedicated_mib"),
                             ("server shared", "MiB", "proc_shared_mib")]),
    "load": ("Load", "%", [("GPU", "%", "gpu_util_pct"), ("server GPU", "%", "proc_gpu_util_pct"),
                           ("CPU", "%", "cpu_pct")]),
    "temp": ("Temperatures", "°C", [("GPU", "°C", "gpu_temp_c"), ("CPU", "°C", "cpu_temp_c")]),
    "power": ("Power", "W", [("GPU", "W", "gpu_power_w"), ("CPU package", "W", "cpu_power_w")]),
    "clock": ("Clocks", "MHz", [("GPU core", "MHz", "gpu_clock_mhz"), ("GPU memory", "MHz", "gpu_mem_clock_mhz"),
                                ("CPU avg", "MHz", "cpu_clock_mhz")]),
}


def _stop_target(r):
    """How the run page stops this run: ('suite', run id), ('serve', server name) or None."""
    if r["kind"] == "suite" and r["status"] in worker.CANCELLABLE:
        return "suite", r["id"]
    for name, session in SESSIONS.by_server.items():
        if session.run_id == r["id"] and session.running:
            return "serve", name
    return None


def run_page(run_id: str):
    run_id = int(run_id)
    with app.store() as s:
        first = s.run(run_id)
        if first is None:
            ui.label(f"No run {run_id}.")
            return
        limits = (s.setting("ram_limit_pct", 85), s.setting("commit_limit_pct", 90))
        speed_suite = bool(first["suite"]) and (s.suite(first["suite"]) or {}).get("kind") == "speed"
    state = {"tick": -1, "line": -1, "sample": 0, "status": first["status"]}

    async def stop_run():
        with app.store() as s:
            target = _stop_target(s.runs(ids=[run_id])[0])
        if target is None:
            ui.notify("this run isn't running")
            return
        with ui.dialog() as dialog, ui.card():
            ui.label(f"Stop run {run_id}? The server is stopped and the run is kept as cancelled with what it measured "
                     "so far.")
            with ui.row():
                ui.button("Stop the run", on_click=lambda: dialog.submit(True)).props("color=negative").mark(
                    "stop-confirm")
                ui.button("Keep it running", on_click=lambda: dialog.submit(False)).props("flat")
        if not await dialog:
            return
        kind, ref = target
        try:
            if kind == "suite":
                with app.store() as s:
                    worker.cancel(s, ref)
            else:
                await run.io_bound(SESSIONS.stop, ref)
        except RunError as exc:
            _notify_error(exc)
            return
        ui.notify(f"stopping run {run_id}: the server stops within a second")

    @ui.refreshable
    def header():
        with app.store() as s:
            r = s.runs(ids=[run_id])[0]
        row = views.result_row(r)
        with ui.row().classes("w-full items-center gap-3"):
            ui.label(f"Run {run_id}").classes("text-xl")
            ui.label(r["suite"] and f"{r['suite']} suite" or r["kind"]).classes("text-xl text-gray-600")
            ui.badge(r["status"], color=STATUS_COLOURS.get(r["status"], "grey")).classes("text-sm")
            ui.space()
            if _stop_target(r):
                ui.button("Cancel run" if r["status"] == "queued" else "Stop run", icon="stop",
                          on_click=stop_run).props("color=negative unelevated").mark("stop-run")
            ui.button("JSON", icon="download", on_click=lambda: _export_run(
                compare.run_json, run_id, f"modelbench-run-{run_id}.json")).props("flat dense")
            ui.button("CSV", icon="download", on_click=lambda: _export_run(
                compare.run_csv, run_id, f"modelbench-run-{run_id}.csv")).props("flat dense")
        ui.label(f"{row['model'] or '-'} {row['quant'] or ''} on {row['server'] or '-'}"
                 f"{' (' + row['backend'] + ')' if row['backend'] else ''}, "
                 f"{views.ctx_note(r) or 'ctx ' + str(row['ctx'] or '-')}").classes(
            "text-gray-700")
        if r["error"]:
            ui.label(r["error"]).classes("text-negative")
        with ui.row().classes("w-full gap-4 items-stretch"):
            with ui.card().props("flat bordered").classes("p-3 min-w-[18rem]"):
                ui.label("Time").classes("text-sm font-medium")
                timing_grid()
            with ui.card().props("flat bordered").classes("p-3 flex-1"):
                ui.label("Setup").classes("text-sm font-medium")
                with ui.grid(columns="auto 1fr auto 1fr").classes("gap-x-4 gap-y-0 text-sm"):
                    for label, key in (("build", "build"), ("driver", "driver"), ("launch flags", "launch"),
                                       ("run flags", "flags"), ("machine", "machine"), ("sha256", "sha256"),
                                       ("spill", "spill"), ("profile", "profile"), ("sampler", "sampler")):
                        ui.label(label).classes("text-gray-500")
                        ui.label(row[key] if row[key] not in (None, "") else "-").classes("break-all")
        rungs = (r["result"] or {}).get("rungs") or []
        if rungs:
            ui.label("Speed per prompt size").classes("text-lg mt-2")
            ui.table(columns=[{"name": c, "label": c, "field": c} for c in
                              ("prompt", "n", "TTFT p50", "TTFT p90", "TTST p50", "prefill t/s", "decode t/s",
                               "ITL p50", "ITL p99", "E2E p50")],
                     rows=[{"prompt": rr.get("prompt_tokens"), "n": rr["n"],
                            "TTFT p50": _p(rr, "ttft_ms"), "TTFT p90": _p(rr, "ttft_ms", "p90"),
                            "TTST p50": _p(rr, "ttst_ms"), "prefill t/s": _p(rr, "prefill_tps"),
                            "decode t/s": _p(rr, "decode_tps"), "ITL p50": _p(rr, "itl_ms", digits=2),
                            "ITL p99": _p(rr, "itl_ms", "p99", 2), "E2E p50": _p(rr, "e2e_ms", digits=0)}
                           for rr in rungs]).props("dense flat bordered")
        for metric, c in ((r["result"] or {}).get("timing_check") or {}).items():
            ui.label(f"check {metric}: client {c['client']}, server {c['server']} ({c['diff_pct']:+} %)").classes(
                "text-sm")
        _quality_detail(r)

    @ui.refreshable
    def timing_grid():
        with app.store() as s:
            r = s.run(run_id)
        times = views.run_times(r)
        with ui.grid(columns="auto 1fr").classes("gap-x-4 gap-y-0 text-sm"):
            for label in ("took", "load", "measuring", "started", "ended", "queued", "waited"):
                if times[label] not in ("-", ""):
                    ui.label(label).classes("text-gray-500")
                    ui.label(times[label]).classes("font-mono" + (" font-bold" if label == "took" else "")).mark(
                        f"time-{label}")

    header()

    progress_card = ui.card().props("flat bordered").classes("w-full p-3 gap-1")
    with progress_card:
        progress_label = ui.label("").classes("text-sm").mark("progress-text")
        progress_bar = ui.linear_progress(0, show_value=False, size="10px").props("rounded")

    def show_progress(r):
        p = views.progress(r)
        progress_card.visible = r["status"] in LIVE or p["total"] is not None
        progress_label.text = _progress_text(p)
        progress_bar.value = p["fraction"] or 0
        progress_bar.props(f"color={'primary' if r['status'] in LIVE else STATUS_COLOURS.get(r['status'], 'grey')}")
        if p["fraction"] is None and r["status"] in LIVE:  # loading: no count yet
            progress_bar.props("indeterminate")
        else:
            progress_bar.props(remove="indeterminate")

    ui.label("Memory against the abort limits").classes("text-lg mt-2")
    with ui.row().classes("w-full gap-8"):
        ram_label, commit_label = ui.label("RAM -"), ui.label("commit -")
    with ui.row().classes("w-full gap-8 no-wrap"):
        ram_bar = ui.linear_progress(0, show_value=False).classes("w-1/2")
        commit_bar = ui.linear_progress(0, show_value=False).classes("w-1/2")

    with ui.grid(columns=2).classes("w-full gap-3"):
        charts = {name: LiveChart(title, [(n, unit) for n, unit, _ in series], y_name,
                                  (("RAM limit", limits[0]), ("commit limit", limits[1])) if name == "memory" else ())
                  for name, (title, y_name, series) in RUN_CHARTS.items()}
        source = "each request, as the client timed it" if speed_suite else "each request, as the server logged it"
        decode = LiveChart(f"Decode tok/s: {source}", [("decode", "tok/s")], "tok/s", points=True, summary="median")
        prefill = LiveChart(f"Prefill tok/s: {source}", [("prefill", "tok/s")], "tok/s", points=True,
                            summary="median")
    hint = ui.label(HWINFO_HINT).classes("text-xs text-gray-500")

    ui.label("Log").classes("text-lg mt-2")
    with ui.row().classes("items-center gap-4"):
        log_filter = ui.input("filter: raw lines and parsed fields").props("clearable dense").classes("w-96")
        follow = ui.checkbox("follow", value=first["status"] in LIVE)
    log_grid = ui.aggrid({
        "columnDefs": [{"field": "t_rel", "headerName": "s", "width": 90},
                       {"field": "stream", "headerName": "stream", "width": 80},
                       {"field": "kind", "headerName": "kind", "width": 110},
                       {"field": "text", "headerName": "line", "flex": 3, "cellStyle": {"fontFamily": "monospace"}},
                       {"field": "fields", "headerName": "parsed", "flex": 1}],
        "rowData": [],
    }).classes("w-full").style("height: 50vh")
    log_filter.on_value_change(lambda e: log_grid.run_grid_method("setGridOption", "quickFilterText", e.value or ""))

    def poll():
        with app.store() as s:
            r = s.run(run_id)
            ticks = s.telemetry(run_id, after=state["tick"])
            lines = s.lines(run_id, after=state["line"])
            samples = s.samples(run_id)[state["sample"]:] if speed_suite else []
        started = r["started_at"]
        show_progress(r)
        if r["status"] in LIVE:
            timing_grid.refresh()
        if ticks:
            state["tick"] = ticks[-1]["seq"]
            measured = [t for t in ticks if t["phase"] != "baseline"]
            for name, (_, _, series) in RUN_CHARTS.items():
                for i, (_, _, field) in enumerate(series):
                    charts[name].extend(i, [[round(t["t"] - started, 2), round(t[field], 1)] for t in measured
                                            if t.get(field) is not None])
            hint.visible = not charts["temp"].chart.options["series"][1]["data"]  # no CPU temperature yet
            status = views.memory_status(ticks[-1], *limits)
            ram, commit = status["ram"], status["commit"]
            ram_label.text = f"RAM {ram['pct']} % of the {ram['limit']} % limit ({ram['level']})"
            commit_label.text = (f"commit {commit['gib']} of {commit['limit_gib']} GiB: {commit['pct']} % of the "
                                 f"{commit['limit']} % limit ({commit['level']})")
            ram_bar.value = (ram["pct"] or 0) / 100
            commit_bar.value = (commit["pct"] or 0) / 100
            ram_bar.props(f"color={LEVEL_COLOURS[ram['level']]}")
            commit_bar.props(f"color={LEVEL_COLOURS[commit['level']]}")
        if samples:
            state["sample"] += len(samples)
            done = [x for x in samples if not x["warmup"] and not x["error"]]
            decode.extend(0, [[round(x["t"] - started, 2), round(x["decode_tps"], 1)] for x in done
                              if x["decode_tps"]])
            prefill.extend(0, [[round(x["t"] - started, 2), round(x["prefill_tps"], 1)] for x in done
                               if x["prefill_tps"]])
        if lines:
            state["line"] = lines[-1]["seq"]
            if not speed_suite:
                speeds = [(round(line["t"] - started, 2), sp) for line in lines if (sp := views.request_speed(line))]
                decode.extend(0, [[t, round(d, 1)] for t, (d, _) in speeds if d])
                prefill.extend(0, [[t, round(p, 1)] for t, (_, p) in speeds if p])
            rows = [_log_row(line) for line in lines]
            log_grid.options["rowData"].extend(rows)  # what a reconnecting page renders
            log_grid.run_grid_method("applyTransaction", {"add": rows})
            if follow.value:
                log_grid.run_grid_method("ensureIndexVisible", len(log_grid.options["rowData"]) - 1)
        for chart in (*charts.values(), decode, prefill):
            if r["status"] not in LIVE:
                chart.settle()
            chart.flush()
        if r["status"] != state["status"]:
            state["status"] = r["status"]
            header.refresh()
        if r["status"] not in LIVE:
            timer.active = False

    timer = ui.timer(REFRESH, poll, immediate=True)


def _quality_detail(r):
    """A quality run's tests, and a button per .eval log that opens it in inspect view."""
    result = r["result"] or {}
    tests = views.quality_rows(r)
    if tests:
        ui.label(f"Quality: score {result.get('score')} over {result.get('n')} samples").classes("text-lg mt-2")
        shown = ("test", "n", "score", "passed", "errors", "loop_rate", "text_loop_rate", "turns", "ends",
                 "output_tokens", "time_s")
        ui.table(columns=[{"name": f, "label": h, "field": f, "align": "left"} for f, h, _ in QUALITY_COLUMNS
                          if f in shown], rows=tests).props("dense flat")
    if result.get("depth_grid"):
        ui.label("Recall by depth and length").classes("text-lg mt-2")
        ui.label(DEPTH_ABOUT).classes("text-sm text-gray-500 max-w-[60rem]")
        _depth_heatmap("", result["depth_grid"]).classes("max-w-[40rem]")
    logs = result.get("logs") or []
    if logs:
        with ui.row().classes("items-center gap-2"):
            ui.label("inspect view (conversation, tool calls and score per sample):").classes("text-sm")
            names = (r["config"] or {}).get("tests") or []
            for i, log in enumerate(logs):
                ui.button(names[i] if i < len(names) else log, on_click=lambda log=log: _open_inspect(log)).props(
                    "dense flat no-caps").mark(f"inspect-{i}")


async def _open_inspect(log):
    with app.store() as s:
        port = s.setting("inspect_view_port", viewer.DEFAULT_PORT)
    try:
        await run.io_bound(viewer.ensure, port)
    except RuntimeError as exc:
        _notify_error(exc)
        return
    ui.navigate.to(viewer.url(port, log), new_tab=True)


def _log_row(line):
    fields = line["fields"]
    return {"t_rel": round(line["t_rel"], 3), "stream": line["stream"], "kind": line["kind"] or "",
            "text": line["text"], "fields": "" if fields is None else views.compact_json(fields)}


def _p(rung, metric, key="p50", digits=1):
    value = (rung.get(metric) or {}).get(key)
    return None if value is None else round(value, digits)


def _export_run(export, run_id, filename):
    """Hand the viewer a run's export (compare.run_json or run_csv) as a file to save."""
    with app.store() as s:
        ui.download.content(export(s, run_id), filename)
