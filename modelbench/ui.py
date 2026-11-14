"""The app's pages (NiceGUI): results, a run's live and stored detail, the queue, models, servers, profiles, suites,
settings.

Pages read and write through the same Store, worker and runs calls the CLI uses; anything slow (a server's start, a
model's hash, the file picker) runs on a thread so the page stays live. A running run's page polls the database every
second for new telemetry ticks, samples and log lines (the sampler and the log capture write them as they come).
"""

import asyncio
import statistics
import threading

from nicegui import run, ui

from . import app, compare, config, gguf, hwinfo, overview, profiles, request, speed, sweeps, telemetry, views, worker
from .procs import Busy, running_model_servers
from .quality import datasets as quality_tests
from .quality import suite as quality_suite
from .quality import viewer
from .runs import ADAPTERS, RunError, Session

REFRESH = 1.0  # seconds between two looks at a running run
LIVE = ("queued", "running")
LEVEL_COLOURS = {"ok": "positive", "near": "warning", "over": "negative"}
VERDICT_COLOURS = {"better": "positive", "worse": "negative"}
SELECTION_COLUMN = "ag-Grid-SelectionColumn"  # AG Grid's own tick-box column
SAVE_PNG = {"top": 18, "right": 0, "feature": {"saveAsImage": {"title": "PNG", "pixelRatio": 2}}}  # ECharts' own
SETTINGS = {
    "ram_limit_pct": "abort a run when RAM reaches this % (85 keeps a margin under the 90 % pc.md calls the limit)",
    "commit_limit_pct": "abort a run when commit reaches this % of the commit limit (RAM + page file)",
    "ready_timeout_s": "seconds a server may take from start to ready",
    "ui_port": "this app's port (not 8080/8081, 8765 or 9931); takes effect at the next start",
    "inspect_view_port": "inspect view's port, where a quality run's page opens its logs",
    "brain_models_json": "the brain's model profiles, for Import",
    "hwinfo_pattern": "HWiNFO's CSV logs, newest first (read-only)",
}


class Sessions:
    """The servers the owner started from the Servers page, by server name; the queue waits while one is up."""

    def __init__(self):
        self._lock = threading.Lock()
        self.by_server = {}

    def any_running(self):
        with self._lock:
            return any(s.running for s in self.by_server.values())

    def start(self, server_name, model_name, ctx=None, flags=(), system_prompt=None):
        """Start and wait until ready (on a thread: it may take minutes); Busy or the start's error otherwise."""
        session = Session(config.db_path(), server_name, model_name, ctx=ctx, flags=flags, system_prompt=system_prompt)
        with self._lock:
            if server_name in self.by_server:
                raise Busy(f"{server_name} is already running from here")
            self.by_server[server_name] = session
        try:
            session.start()
        except BaseException:
            with self._lock:
                self.by_server.pop(server_name, None)
            raise
        return session

    def stop(self, server_name):
        """Stop a server started from here; one still loading is killed and its start stores the run failed."""
        with self._lock:
            session = self.by_server.pop(server_name, None)
        if session is None:
            return
        if session.loading:
            session.adapter.kill()
        else:
            session.stop()

    def stop_all(self):
        for name in list(self.by_server):
            self.stop(name)


SESSIONS = Sessions()


def _notify_error(exc):
    ui.notify(str(exc), type="negative", multi_line=True, close_button=True, timeout=0)


def _dark():
    """Whether the owner chose dark mode (the settings table's `dark_mode`)."""
    with app.store() as s:
        return bool(s.setting("dark_mode", False))


def _set_dark(on):
    with app.store() as s:
        s.set_setting("dark_mode", on)
    ui.navigate.reload()  # charts take their theme when built


# ECharts' colours for dark mode: light ink on the page's dark background
_AXIS_DARK = {"axisLine": {"lineStyle": {"color": "#5f6368"}}, "axisTick": {"lineStyle": {"color": "#5f6368"}},
              "axisLabel": {"color": "#a8adb3"}, "splitLine": {"lineStyle": {"color": "#33363b"}},
              "nameTextStyle": {"color": "#a8adb3"}}
DARK_CHARTS = {"backgroundColor": "transparent", "textStyle": {"color": "#c8ccd2"},
               "title": {"textStyle": {"color": "#e8eaed"}},
               "legend": {"textStyle": {"color": "#c8ccd2"}, "pageTextStyle": {"color": "#c8ccd2"}},
               "tooltip": {"backgroundColor": "#2b2e33", "borderColor": "#45494f", "textStyle": {"color": "#e8eaed"}},
               "toolbox": {"iconStyle": {"borderColor": "#a8adb3"}},
               **{f"{kind}Axis": _AXIS_DARK for kind in ("value", "category", "time", "log")}}


def _echart(options):
    """An ECharts chart in the page's colour mode."""
    return ui.echart(options, theme=DARK_CHARTS if _dark() else None)


def _nav(dark):
    with ui.header().classes("items-center gap-4 py-2"):
        ui.label("modelbench").classes("text-lg font-bold")
        for label, path in (("Results", "/"), ("Overview", "/overview"), ("Compare", "/compare"), ("Queue", "/queue"),
                            ("System", "/system"), ("Models", "/models"), ("Servers", "/servers"),
                            ("Profiles", "/profiles"), ("Suites", "/suites"), ("Settings", "/settings")):
            ui.link(label, path).classes("text-white no-underline")
        ui.space()
        ui.button(icon="light_mode" if dark else "dark_mode", on_click=lambda: _set_dark(not dark)).props(
            "flat round dense color=white").tooltip("light mode" if dark else "dark mode").mark("dark-mode")


def root():
    dark = _dark()
    ui.dark_mode(dark)
    _nav(dark)
    ui.sub_pages({"/": results_page, "/overview": overview_page, "/run/{run_id}": run_page, "/compare": compare_page,
                  "/compare/{ids}": compare_page, "/queue": queue_page, "/system": system_page, "/models": models_page,
                  "/servers": servers_page, "/profiles": profiles_page, "/sweep/{sweep_id}": sweep_page,
                  "/suites": suites_page,
                  "/settings": settings_page}).classes("w-full")


# results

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


# one run: live while it runs, stored afterwards

SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")  # the dataviz reference palette, slots 1-4, in this order
LIMIT_COLOUR = "#b3261e"


def _fmt(value, unit=""):
    if value is None:
        return "-"
    digits = 0 if abs(value) >= 100 else 1
    return f"{value:,.{digits}f} {unit}".strip()


class LiveChart:
    """A chart of one quantity (one y axis), each series' value beside its title in ink with a swatch of the series'
    colour (the legend), and ECharts' PNG save. The readouts show the latest value while the data is live and, once
    `settle` says it ended, each series' `summary` ('peak' or 'median'). `series`: [(name, unit)]; `x` 'value'
    (seconds since the run started) or 'time' (clock time, ms); `points` draws each value as a dot (one request
    each) instead of a line."""

    def __init__(self, title, series, y_name, limits=(), x="value", height="h-52", points=False, summary="peak"):
        self.series, self.summary, self.dirty = series, summary, False
        self.values = []
        with ui.card().classes("w-full p-3 gap-1").props("flat bordered"):
            with ui.row().classes("w-full items-start no-wrap gap-5"):
                with ui.column().classes("gap-0"):
                    ui.label(title).classes("text-sm font-medium")
                    self.caption = ui.label("now").classes("text-xs text-gray-500")
                ui.space()
                for i, (name, _unit) in enumerate(series):
                    with ui.column().classes("items-end gap-0"):
                        with ui.row().classes("items-center gap-1 no-wrap"):
                            ui.element("span").style(f"display:inline-block;width:12px;height:3px;border-radius:2px;"
                                                     f"background:{SERIES[i]}")
                            ui.label(name).classes("text-xs text-gray-600")
                        self.values.append(ui.label("-").classes("text-lg font-mono leading-tight").mark(
                            f"live-{title}-{name}"))
            options = {
                "animation": False, "color": list(SERIES), "toolbox": {**SAVE_PNG, "top": 0},
                "tooltip": {"trigger": "axis"}, "grid": {"left": 55, "right": 20, "top": 22, "bottom": 28},
                "xAxis": {"type": x, **({"name": "s"} if x == "value" else {})},
                "yAxis": {"type": "value", "name": y_name, "scale": True},
                "series": [{"name": name, "type": "scatter", "symbolSize": 7, "data": []} if points else
                           {"name": name, "type": "line", "showSymbol": False, "lineStyle": {"width": 2}, "data": []}
                           for name, _ in series],
            }
            if limits:
                options["series"][0]["markLine"] = {
                    "symbol": "none", "lineStyle": {"type": "dashed", "color": LIMIT_COLOUR},
                    "label": {"formatter": "{b}", "position": "insideEndTop", "color": LIMIT_COLOUR},
                    "data": [{"yAxis": v, "name": label} for label, v in limits]}
            self.chart = _echart(options).classes(f"w-full {height}")

    def extend(self, i, points, keep=None):
        if not points:
            return
        data = self.chart.options["series"][i]["data"]
        data.extend(points)
        if keep and len(data) > keep:
            del data[:len(data) - keep]
        self.values[i].text = _fmt(points[-1][1], self.series[i][1])
        self.dirty = True

    def settle(self):
        """The data has ended: each readout shows its series' summary instead of the last value (a teardown's)."""
        for i, series in enumerate(self.chart.options["series"]):
            values = [point[1] for point in series["data"]]
            if values:
                value = max(values) if self.summary == "peak" else statistics.median(values)
                self.values[i].text = _fmt(value, self.series[i][1])
        self.caption.text = self.summary

    def flush(self):
        if self.dirty:
            self.chart.update()
            self.dirty = False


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
HWINFO_HINT = ("CPU temperature, power and clock come from HWiNFO's CSV log (HWiNFO → Sensors → Logging start, to "
               "D:/temp/hwinfoN.CSV): none while it doesn't log.")


def _progress_text(p):
    count = f"{p['done']} of {p['total']} {p['unit']}" if p["total"] else ""
    eta = f"about {views.duration(p['eta_s'])} left" if p["eta_s"] is not None else ""
    return " · ".join(x for x in (p["phase"], count, p["current"] and f"on {p['current']}", eta) if x)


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


# comparing runs

MAX_OTHERS = 3
DELTA_COLUMNS = ("run", "prompt", "metric", "baseline", "this run", "delta", "%", "95 % interval", "pairs", "verdict")


def _num(value, digits=1):
    return None if value is None else round(value, digits)


def _delta_row(name, d):
    digits = 0 if d["metric"].endswith("_mib") else 2 if d["metric"].startswith("itl") else 1
    return {"run": name, "prompt": d["rung"] or "-", "metric": d["metric"], "baseline": _num(d["base"], digits),
            "this run": _num(d["other"], digits), "delta": _num(d["delta"], digits),
            "%": None if d["pct"] is None else f"{d['pct']:+.1f}",
            "95 % interval": f"{d['ci'][0]:+.{digits}f} .. {d['ci'][1]:+.{digits}f}" if d["ci"] else "-",
            "pairs": d["pairs"], "verdict": d["verdict"]}


QUALITY_DELTA_COLUMNS = ("run", "test", "metric", "baseline", "this run", "delta", "95 % interval", "pairs",
                         "verdict")


def _quality_delta_row(name, d):
    return {"run": name, "test": d["test"], "metric": d["metric"], "baseline": _num(d["base"], 3),
            "this run": _num(d["other"], 3), "delta": _num(d["delta"], 3),
            "95 % interval": f"{d['ci'][0]:+.3f} .. {d['ci'][1]:+.3f}" if d["ci"] else "-", "pairs": d["pairs"],
            "verdict": d["verdict"]}


def _delta_table(rows, columns=DELTA_COLUMNS):
    table = ui.table(columns=[{"name": c, "label": c, "field": c, "align": "left"} for c in columns],
                     rows=rows).props("dense flat").classes("w-full")
    colours = ", ".join(f"{k}: '{v}'" for k, v in VERDICT_COLOURS.items())
    table.add_slot("body-cell-verdict", f"""<q-td :props="props">
        <q-badge :color="({{{colours}}})[props.value] || 'grey'" :label="props.value" /></q-td>""")
    return table


def _overlay(title, x_name, y_name, series):
    """Several runs' lines over time on one set of axes, with its own PNG save."""
    return _echart({
        "title": {"text": title, "textStyle": {"fontSize": 13}}, "animation": False, "tooltip": {"trigger": "axis"},
        "legend": {"type": "scroll", "bottom": 0}, "toolbox": SAVE_PNG, "color": list(SERIES),
        "grid": {"left": 60, "right": 30, "top": 45, "bottom": 60},
        "xAxis": {"type": "value", "name": x_name}, "yAxis": {"type": "value", "name": y_name, "scale": True},
        "series": series,
    }).classes("w-full h-72")


def _bars(title, categories, names, values, y_name, digits=0):
    """Grouped bars from 0, a group per category and a bar per run in the run's colour, each bar's value on top:
    `values[i]` is run i's value per category (None where it has none)."""
    return _echart({
        "title": {"text": title, "textStyle": {"fontSize": 13}}, "animation": False,
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}}, "legend": {"type": "scroll", "bottom": 0},
        "toolbox": SAVE_PNG, "color": list(SERIES), "grid": {"left": 60, "right": 20, "top": 45, "bottom": 60},
        "xAxis": {"type": "category", "data": categories}, "yAxis": {"type": "value", "name": y_name, "min": 0},
        "series": [{"name": n, "type": "bar", "data": [None if v is None else round(v, digits) for v in vs],
                    "label": {"show": True, "position": "top", "fontSize": 11}}
                   for n, vs in zip(names, values, strict=True)],
    }).classes("w-full h-72")


def _line(name, data, axis=0, dashed=False, points=True):
    return {"name": name, "type": "line", "showSymbol": points, "data": data, "yAxisIndex": axis,
            **({"lineStyle": {"type": "dashed"}} if dashed else {})}


def _section(title, explanation):
    """A section heading with what it measures in plain words."""
    ui.label(title).classes("text-xl font-medium mt-8")
    ui.label(explanation).classes("text-sm text-gray-500 max-w-[60rem]")


def _rung_values(run, metric, key="p50"):
    """{prompt size: the metric's percentile} of a speed run."""
    return {r["rung"]: (r.get(metric) or {}).get(key) for r in (run.get("result") or {}).get("rungs") or []}


# a summary verdict -> (Quasar colour, what the badge says)
SUMMARY_BADGES = {"better": ("positive", "better"), "worse": ("negative", "worse"),
                  "no difference": ("grey-6", "no difference"), "same": ("grey-6", "about the same"),
                  "too few pairs": ("grey-6", "can't tell"), "mixed": ("warning", "mixed"),
                  "partly better": ("positive", "partly better"), "partly worse": ("negative", "partly worse")}
# score -> a cell's tint: red at 0, amber at 0.5, green at 1, translucent so it reads in light and dark mode
SCORE_TINTS = ((0.0, (214, 64, 69)), (0.5, (237, 161, 0)), (1.0, (27, 175, 122)))
GLOSSARY = [
    ("token", "a piece of a word, about 3/4 of an English word on average; models read and write tokens"),
    ("reading speed (prefill)", "tokens per second the model reads the prompt at, before it answers: what makes a "
                                "long document or chat history slow to start"),
    ("writing speed (decode)", "tokens per second the model writes its answer at: what you see as text streaming in; "
                               "about 10 tok/s is reading pace, 30+ feels fast"),
    ("time to first token (TTFT)", "how long you wait from sending until the first word appears (mostly the reading "
                                   "of the prompt)"),
    ("p50 / p90 / p99", "the median / the value 90 % / 99 % of requests stayed under: p50 is the typical case, p99 "
                        "the bad one"),
    ("VRAM", "the graphics card's own memory; a model that fits in it runs fast"),
    ("spill / shared GPU memory", "what doesn't fit in VRAM goes to normal RAM over the slower bus: a run marked "
                                  "[spill] is much slower than it would be on a bigger card"),
    ("RAM / commit", "the PC's memory and the memory Windows has promised to programs (RAM + page file); runs stop "
                     "when either gets near its limit"),
    ("baseline", "the run every other run is measured against: its numbers are the 0 of every difference"),
    ("real difference / no difference", "each test is repeated; a difference counts as real only when the repeats "
                                        "agree on it (a 95 % interval that doesn't include 0). Otherwise it is noise."),
    ("thinking", "a reasoning model writes its reasoning before the answer; a quality suite can turn it off, so the "
                 "score measures the answer and not how much room the reasoning got"),
    ("cut", "a reply that hit its token limit (max_tokens) before any answer: it fails; usually a thinking model "
            "that ran out of room"),
    ("not run", "samples a cancel or the memory guard kept from running; they count nowhere"),
]


def _tint(score):
    for (x0, c0), (x1, c1) in zip(SCORE_TINTS, SCORE_TINTS[1:], strict=False):
        if score <= x1:
            f = max(0.0, (score - x0) / (x1 - x0))
            r, g, b = (round(a + (z - a) * f) for a, z in zip(c0, c1, strict=True))
            return f"rgba({r},{g},{b},0.28)"
    return "rgba(27,175,122,0.28)"


def _run_card(letter, i, name, note):
    with ui.card().classes("p-3 gap-1 min-w-[16rem]").props("flat bordered"):
        with ui.row().classes("items-center gap-2 no-wrap"):
            ui.element("span").style(f"display:inline-block;width:14px;height:14px;border-radius:3px;"
                                     f"background:{SERIES[i]}")
            ui.label(letter).classes("font-bold")
            ui.badge(note).props("outline")
        ui.label(name).classes("text-sm")


def _speed_about(run):
    cfg = run.get("config") or {}
    ladder = ", ".join(f"{n:,}" for n in cfg.get("ladder") or []) or "several sizes of"
    return (f"The speed suite sends prompts of {ladder} tokens, each {cfg.get('repetitions', 'a few')} times "
            f"(after one warm-up request that doesn't count), and has the model write "
            f"{cfg.get('output_tokens', 256)} tokens each time, with the same fixed sampler on every server. "
            "It measures how fast the model reads the prompt, how long until the first word, and how fast it "
            "writes. Bigger prompts show how a model slows down with a long context.")


QUALITY_ABOUT = ("The tool-use suite checks tool use: given a request and a list of functions (tools), does the model "
                 "call the right one with the right arguments, call several when asked, and call none when nothing "
                 "fits? Each test is a set of samples from public benchmarks (BFCL, xLAM, AgentDojo), the same first "
                 "N on every run, each passed or failed by a strict checker. The score is the share passed. It also "
                 "watches for loops: a model repeating the same call or text over and over. The instructions "
                 "suite (IFEval, IFBench) checks whether a reply keeps rules like \"no commas\" or \"exactly 3 "
                 "bullet points\", by code. The recall suite hides facts in long prompts (4k, 12k and 24k tokens by "
                 "the server's own count) at several depths and asks for them back; the depth sweep shows where in a "
                 "long prompt the model loses track. Long documents (LongBench) and look-alike replies (MRCR) need "
                 "`modelbench fetch-data` once.")


def compare_page(ids: str = ""):
    """A baseline and 1-3 runs on one page: the short answer, then speed, memory and quality, each with what it
    measures; what the tests do, a glossary, and the full numbers at the end."""
    chosen = list(dict.fromkeys(int(i) for i in ids.split(",") if i.strip().isdigit()))  # the baseline once
    dropped = chosen[MAX_OTHERS + 1:]
    chosen = chosen[:MAX_OTHERS + 1]
    with app.store() as s:
        candidates = {r["id"]: compare.label(r) for r in s.runs(limit=1000)
                      if (r["result"] or {}).get("rungs") or (r["result"] or {}).get("tests")}
        known = {r["id"] for r in s.runs(ids=chosen)} if chosen else set()
    ui.label("Compare").classes("text-2xl")
    ui.label("Pick one run as the baseline (the reference) and up to three runs to measure against it.").classes(
        "text-sm text-gray-500")
    with ui.row().classes("items-end gap-4"):
        base = ui.select(candidates, label="baseline", value=chosen[0] if chosen[:1] and chosen[0] in candidates
                         else None).classes("w-96")
        others = ui.select(candidates, label=f"runs to compare (1-{MAX_OTHERS})", multiple=True,
                           value=[i for i in chosen[1:] if i in candidates]).props("use-chips").classes("w-[40rem]")

        def go():
            picked = [i for i in others.value if i != base.value]
            if base.value is None or not 1 <= len(picked) <= MAX_OTHERS:
                ui.notify(f"choose a baseline and 1 to {MAX_OTHERS} other runs")
                return
            ui.navigate.to(f"/compare/{','.join(map(str, [base.value, *picked]))}")

        ui.button("Compare", on_click=go)
    if len(chosen) < 2:
        ui.label("Choose a baseline and the runs to set against it, or tick runs on the Results page.").classes(
            "text-sm text-gray-500")
        _about_tests(None)
        return
    if missing := [i for i in chosen if i not in known]:
        ui.label(f"No run {', '.join(map(str, missing))}.")
        return
    with app.store() as s:
        result = compare.compare(s, chosen[0], chosen[1:])
    if dropped:
        result["notes"].append(f"only {MAX_OTHERS} runs against one baseline: left out {', '.join(map(str, dropped))}")
    runs = [result["base"]["run"], *(o["run"] for o in result["others"])]
    labels = [result["base"]["label"], *(o["label"] for o in result["others"])]
    names = [f"{'ABCD'[i]}: {label}" for i, label in enumerate(labels)]

    with ui.row().classes("gap-3 mt-4"):
        for i, (run_, label) in enumerate(zip(runs, labels, strict=True)):
            kind = "quality run" if (run_.get("result") or {}).get("tests") else "speed run"
            _run_card("ABCD"[i], i, label, ("baseline, " if i == 0 else "") + kind)
    for note in result["notes"]:
        ui.label(f"Note: {note}").classes("text-warning")
    for apart in result["apart"]:
        ui.label(f"#{apart['run_id']} is left out of the comparison: {apart['reason']}").classes("text-warning")

    _section("The short answer", "Each run against the baseline A. \"A real difference\" means the repeats agree "
             "on it; \"no real difference\" means the gap is smaller than the run-to-run noise, so don't read "
             "anything into it.")
    for i, summary in enumerate(compare.summary(result), start=1):
        with ui.card().classes("w-full p-3 gap-1").props("flat bordered"):
            ui.label(f"{names[i]}   against   A").classes("font-bold")
            if not summary["lines"]:
                ui.label("Nothing to set side by side: these runs share no measurements (a speed run against a "
                         "quality run?).").classes("text-sm text-gray-500")
            with ui.grid(columns="auto auto 1fr").classes("gap-x-4 gap-y-1 items-center"):
                for line in summary["lines"]:
                    colour, word = SUMMARY_BADGES.get(line["verdict"], ("grey-6", line["verdict"]))
                    ui.label(line["topic"]).classes("text-sm font-medium")
                    ui.badge(word, color=colour)
                    ui.label(line["text"]).classes("text-sm")

    rungs = sorted({k for r in runs for k in _rung_values(r, "decode_tps")})
    if rungs:
        _section("Speed", "How fast each run reads a prompt and writes an answer, at each prompt size the suite "
                 "tried (the median of the repeats). Bars start at 0, so bars that look equal are equal.")
        categories = [f"{n:,} token prompt" for n in rungs]
        with ui.grid(columns=2).classes("w-full gap-4"):
            for metric, title, unit, digits in (
                    ("decode_tps", "Writing speed (decode): higher is better", "tok/s", 1),
                    ("prefill_tps", "Reading speed (prefill): higher is better", "tok/s", 0),
                    ("ttft_ms", "Wait for the first token (TTFT): lower is better", "ms", 0),
                    ("e2e_ms", "Whole answer, start to end: lower is better", "ms", 0)):
                values = [[_rung_values(r, metric).get(n) for n in rungs] for r in runs]
                if any(v is not None for vs in values for v in vs):
                    _bars(title, categories, names, values, unit, digits)

    memory_fields = (("gpu_used_mib", "VRAM peak"), ("proc_shared_mib", "spilled to RAM"),
                     ("ram_used_mib_net", "RAM added"), ("commit_mib_net", "commit added"))
    memory = [[(((r.get("result") or {}).get("memory") or {}).get(f) or 0) / 1024 for f, _ in memory_fields]
              for r in runs]
    if any(any(values) for values in memory):
        _section("Memory", "The most memory each run used. VRAM is the graphics card's; a model that needs more than "
                 "the card has spills into normal RAM and slows down a lot (\"spilled to RAM\" should be 0). "
                 "\"Added\" is how much more the PC used than just before the run. Lower is better everywhere.")
        _bars("Memory peaks (GiB): lower is better", [t for _, t in memory_fields], names, memory, "GiB", 1)
        with ui.expansion("Memory over time").classes("w-full"):
            with ui.grid(columns=2).classes("w-full"):
                for field, title in compare.MEMORY_SERIES.items():
                    _overlay(f"{title} (GiB)", "s", "GiB", [
                        _line(n, [[t, round(v / 1024, 2)] for t, v in m[field]], points=False)
                        for n, m in zip(names, result["charts"]["memory"], strict=True)])

    scores = result["charts"]["quality"]
    tests = list(dict.fromkeys(t for q in scores for t in q["tests"]))
    if tests:
        _quality_section(tests, scores, names, result)

    _about_tests(result["base"]["run"])

    ui.label("The full numbers").classes("text-xl font-medium mt-8")
    with ui.row().classes("items-center gap-2"):
        ui.label("Export").classes("text-sm")
        stem = f"modelbench-compare-{'-'.join(map(str, chosen))}"
        ui.button("JSON", on_click=lambda: ui.download.content(compare.to_json(result), stem + ".json")).props(
            "dense")
        ui.button("CSV", on_click=lambda: ui.download.content(compare.to_csv(result), stem + ".csv")).props("dense")
        ui.label("PNG: each chart's save button").classes("text-sm text-gray-500")
    with ui.expansion("Setup of each run (≠ marks a row that differs between the runs)").classes("w-full"):
        with ui.grid(columns=len(names) + 1).classes("gap-x-6 gap-y-0 text-sm"):
            ui.label("")
            for name in names:
                ui.label(name).classes("font-bold")
            for row in result["provenance"]["rows"]:
                differs = row["field"] in result["provenance"]["differs"]
                style = "text-warning font-bold" if differs else ""
                ui.label(("≠ " if differs else "") + row["field"]).classes(style)
                for value in row["values"]:
                    ui.label("-" if value in (None, "") else str(value)).classes(style + " break-all")
    with ui.expansion("Every speed and memory difference, per prompt size").classes("w-full"):
        ui.label("Repeats paired by (prompt size, repetition); the 95 % interval is where the true difference "
                 "likely lies: when it includes 0, the verdict is no difference.").classes("text-sm text-gray-500")
        _delta_table([_delta_row(o["label"], d) for o in result["others"] for d in (*o["deltas"], *o["run_deltas"])])
    if tests:
        with ui.expansion("Every quality difference, per test").classes("w-full"):
            ui.label("Samples paired by (test, sample, epoch).").classes("text-sm text-gray-500")
            _delta_table([_quality_delta_row(o["label"], d) for o in result["others"] for d in o["quality"]],
                         QUALITY_DELTA_COLUMNS)


def _quality_section(tests, scores, names, result):
    _section("Quality", "The share of each test's samples each run passed: green is all, red none. ▲ or ▼ marks a "
             "real difference from the baseline A; no mark means none that the samples can show. Hover a test for "
             "what it checks.")
    counts = sorted({c["n"] for q in scores for c in q["tests"].values() if c.get("n")})
    if counts and counts[0] < 10:
        ui.label(f"Only {counts[0]} sample{'s' if counts[0] != 1 else ''} per test in at least one run: one sample "
                 f"moves a score by {100 / counts[0]:.0f} points, so runs land on the same few values and small "
                 "gaps are luck. For a fair comparison raise \"samples per test\" on the Suites page (25 or more) "
                 "and run again.").classes("text-warning text-sm max-w-[60rem]")
    marks = {}
    for i, other in enumerate(result["others"], start=1):
        for d in other["quality"]:
            if d["metric"] == "score" and d["verdict"] in ("better", "worse"):
                marks[(i, d["test"])] = "▲" if d["verdict"] == "better" else "▼"
    with ui.grid(columns=f"minmax(16rem, 2fr) repeat({len(names)}, minmax(6rem, 1fr))").classes("w-full gap-1"):
        ui.label("test").classes("text-sm font-bold")
        for name in names:
            ui.label(name).classes("text-sm font-bold break-all")
        for test in tests:
            title, about = quality_tests.about(test)
            with ui.column().classes("gap-0 py-1"):
                ui.label(title).classes("text-sm font-medium")
                ui.label(test).classes("text-xs text-gray-500 font-mono")
                ui.tooltip(about).classes("text-sm max-w-[30rem]")
            for i, q in enumerate(scores):
                cell = q["tests"].get(test)
                if not cell or cell.get("score") is None:
                    ui.label("not run").classes("text-sm text-gray-500 self-center text-center")
                    continue
                with ui.column().classes("gap-0 items-center justify-center rounded").style(
                        f"background:{_tint(cell['score'])}"):
                    ui.label(f"{100 * cell['score']:.0f} % {marks.get((i, test), '')}".strip()).classes(
                        "text-base font-medium")
                    if cell.get("n"):
                        ui.label(f"{cell.get('passed') or 0:g} of {cell['n']} passed").classes("text-xs")
    grids = [(name, q["depth_grid"]) for name, q in zip(names, scores, strict=True) if q.get("depth_grid")]
    if grids:
        _section("Recall by depth and length", DEPTH_ABOUT)
        with ui.grid(columns=min(2, len(grids))).classes("w-full gap-4"):
            for name, grid in grids:
                _depth_heatmap(name, grid)


DEPTH_ABOUT = ("The share of recall samples answered right, by prompt size (rows, in the server's tokens) and by where "
               "the fact sat in the prompt (columns: 0 is the start, 1 the end), over every depth-swept recall test. "
               "Green is all right, red none; a red middle column is the classic \"lost in the middle\".")


def _depth_heatmap(title, grid):
    """A run's recall score per (length, depth) as a heatmap, each cell's percent written in it."""
    lengths, depths = sorted({c["length"] for c in grid}), sorted({c["depth"] for c in grid})
    data = [[depths.index(c["depth"]), lengths.index(c["length"]), round(100 * c["score"])]
            for c in grid if c["score"] is not None]
    return _echart({
        "title": {"text": title, "textStyle": {"fontSize": 13}}, "animation": False, "toolbox": SAVE_PNG,
        "tooltip": {"position": "top"}, "grid": {"left": 70, "right": 20, "top": 45, "bottom": 70},
        "xAxis": {"type": "category", "name": "depth", "data": [f"{d:g}" for d in depths]},
        "yAxis": {"type": "category", "name": "tokens", "data": [f"{n:,}" for n in lengths]},
        "visualMap": {"min": 0, "max": 100, "orient": "horizontal", "left": "center", "bottom": 0,
                      "text": ["100 %", "0 %"], "inRange": {"color": [f"rgb{c}" for _, c in SCORE_TINTS]}},
        "series": [{"type": "heatmap", "data": data, "label": {"show": True, "formatter": "{@[2]} %"}}],
    }).classes("w-full h-72")


def _about_tests(run):
    """What the speed and quality suites do, every quality test in a line, and a glossary; open when no runs are
    shown."""
    with ui.expansion("What the benchmarks do, and what the words mean", icon="help_outline",
                      value=run is None).classes("w-full mt-8"):
        ui.label("Speed suite").classes("font-bold")
        ui.label(_speed_about(run or {})).classes("text-sm max-w-[60rem]")
        ui.label("Quality suites").classes("font-bold mt-3")
        ui.label(QUALITY_ABOUT).classes("text-sm max-w-[60rem]")
        _test_list(quality_tests.tests())
        ui.label("Words").classes("font-bold mt-3")
        with ui.grid(columns="minmax(14rem, auto) 1fr").classes("gap-x-4 gap-y-1"):
            for word, meaning in GLOSSARY:
                ui.label(word).classes("text-sm font-medium")
                ui.label(meaning).classes("text-sm")


def _test_list(tests):
    """Each quality test's plain title, name and what it checks."""
    with ui.grid(columns="minmax(14rem, auto) 1fr").classes("gap-x-4 gap-y-1 mt-2"):
        for test in tests:
            title, about = quality_tests.about(test)
            with ui.column().classes("gap-0"):
                ui.label(title).classes("text-sm font-medium")
                ui.label(test).classes("text-xs text-gray-500 font-mono")
            ui.label(about).classes("text-sm")


# the queue

def queue_page():
    ui.label("Queue").classes("text-xl")
    with app.store() as s:
        about = {x["name"]: x["notes"] for x in s.suites()}
        suites = list(about)
        models = [m["name"] for m in s.models()]
        servers = [x["name"] for x in s.servers() if x["kind"] in ADAPTERS]
        saved = [p["name"] for p in s.profiles()]

    with ui.card().classes("w-full"):
        ui.label("Queue from profiles: every profile with every suite, in the order picked")
        with ui.row().classes("items-end gap-4 w-full"):
            chosen = ui.select(saved, label="profiles", multiple=True, value=[]).props("use-chips").classes(
                "min-w-[20rem]").mark("queue-profiles")
            picked = ui.select(suites, label="suites", multiple=True, value=[]).props("use-chips").classes(
                "min-w-[20rem]").mark("queue-suites")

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
            suite = ui.select(suites, label="suite", value=suites[0] if suites else None).classes("w-48").mark(
                "queue-suite")
            model = ui.select(models, label="model", with_input=True).classes("w-64").mark("queue-model")
            server = ui.select(servers, label="server").classes("w-48").mark("queue-server")
            ctx = ui.number("ctx (default: the model's)", format="%d").classes("w-48")
            ladder = ui.input("ladder (default: the suite's)", placeholder="512, 4096, 12288").classes("w-56")
            reps = ui.number("repetitions", format="%d").classes("w-28")
            out = ui.number("output tokens", format="%d").classes("w-32")
            limit = ui.number("samples per test (tool use, instructions)", format="%d").classes("w-64")
            thinking = ui.select({"": "the suite's", **THINKING}, label="thinking", value="").classes("w-56")
        flags = ui.input("extra server flags for this run", placeholder="--n-cpu-moe 30").classes("w-full")
        description = ui.label().classes("text-sm text-gray-600 max-w-[60rem]").mark("queue-suite-about")
        description.bind_text_from(suite, "value", lambda name: about.get(name) or "")

        def add():
            try:
                with app.store() as s:
                    run_id = worker.enqueue(
                        s, suite.value, server.value, model.value, ctx=_int(ctx.value),
                        flags=views.parse_flags(flags.value or ""),
                        ladder=[int(x) for x in ladder.value.replace(",", " ").split()] if ladder.value else None,
                        repetitions=_int(reps.value), output_tokens=_int(out.value), limit=_int(limit.value),
                        thinking=thinking.value or None)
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
                    if r["kind"] == "suite":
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
                what = (f"{len(r['config']['tests'])} tests, {r['config'].get('limit')} samples each"
                        if r["config"].get("tests") else f"ladder {r['config'].get('ladder')}")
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


def _int(value):
    return None if value in (None, "") else int(value)


# the machine, live: the System page

def _machine_probe():
    with app.store() as s:
        pattern = s.setting("hwinfo_pattern", hwinfo.PATTERN)
    return telemetry.Probe(hwinfo_pattern=pattern)


MONITOR = telemetry.Monitor(probe=_machine_probe)

# (group, [(label, field, unit, scale)])
SYSTEM_TILES = [
    ("CPU", [("load", "cpu_pct", "%", 1), ("temperature", "cpu_temp_c", "°C", 1),
             ("package power", "cpu_power_w", "W", 1), ("clock (average)", "cpu_clock_mhz", "MHz", 1)]),
    ("GPU", [("load", "gpu_util_pct", "%", 1), ("temperature", "gpu_temp_c", "°C", 1), ("power", "gpu_power_w", "W", 1),
             ("core clock", "gpu_clock_mhz", "MHz", 1), ("memory clock", "gpu_mem_clock_mhz", "MHz", 1),
             ("VRAM used", "gpu_used_mib", "GiB", 1 / 1024)]),
    ("Memory", [("RAM", "ram_pct", "%", 1), ("RAM used", "ram_used_mib", "GiB", 1 / 1024),
                ("commit", "commit_pct", "%", 1), ("committed", "commit_mib", "GiB", 1 / 1024)]),
]
SYSTEM_CHARTS = {
    "temp": ("Temperatures", "°C", [("GPU", "°C", "gpu_temp_c"), ("CPU", "°C", "cpu_temp_c")]),
    "load": ("Load", "%", [("GPU", "%", "gpu_util_pct"), ("CPU", "%", "cpu_pct")]),
    "power": ("Power", "W", [("GPU", "W", "gpu_power_w"), ("CPU package", "W", "cpu_power_w")]),
    "memory": ("RAM and commit", "%", [("RAM", "%", "ram_pct"), ("commit", "%", "commit_pct")]),
    "clock": ("Clocks", "MHz", [("GPU core", "MHz", "gpu_clock_mhz"), ("CPU avg", "MHz", "cpu_clock_mhz")]),
    "vram": ("VRAM", "MiB", [("card", "MiB", "gpu_used_mib")]),
}


def system_page():
    MONITOR.watch()
    with app.store() as s:
        limits = (s.setting("ram_limit_pct", 85), s.setting("commit_limit_pct", 90))
    ui.label("System").classes("text-xl")
    ui.label("This PC now, read every second; a run stores the same readings in its telemetry.").classes(
        "text-sm text-gray-600")
    tiles = {}
    with ui.row().classes("w-full gap-3 items-stretch"):
        for group, items in SYSTEM_TILES:
            with ui.card().props("flat bordered").classes("p-3 flex-1 min-w-[20rem]"):
                ui.label(group).classes("text-sm font-medium")
                with ui.grid(columns=2).classes("w-full gap-x-6 gap-y-2"):
                    for label, field, unit, scale in items:
                        with ui.column().classes("gap-0"):
                            ui.label(label).classes("text-xs text-gray-500")
                            value = ui.label("-").classes("text-2xl font-mono leading-tight").mark(f"tile-{field}")
                            span = ui.label("").classes("text-xs text-gray-500")
                        tiles[field] = (value, span, unit, scale)
    hint = ui.label(HWINFO_HINT).classes("text-xs text-gray-500")
    with ui.grid(columns=2).classes("w-full gap-3"):
        charts = {name: LiveChart(title, [(n, unit) for n, unit, _ in series], y_name,
                                  (("RAM limit", limits[0]), ("commit limit", limits[1])) if name == "memory" else (),
                                  x="time")
                  for name, (title, y_name, series) in SYSTEM_CHARTS.items()}
    seen = {"t": 0.0}

    def tick():
        MONITOR.watch()
        readings = MONITOR.readings()
        new = [r for r in readings if r["t"] > seen["t"]]
        if not new:
            return
        seen["t"] = new[-1]["t"]
        latest, span_s = readings[-1], readings[-1]["t"] - readings[0]["t"]
        for field, (value, span, unit, scale) in tiles.items():
            now = latest.get(field)
            value.text = _fmt(None if now is None else now * scale, unit)
            window = [r[field] * scale for r in readings if r.get(field) is not None]
            span.text = (f"{_fmt(min(window))} – {_fmt(max(window))} in {views.duration(span_s)}"
                         if window and span_s >= 2 else "")
        for name, (_, _, series) in SYSTEM_CHARTS.items():
            for i, (_, _, field) in enumerate(series):
                charts[name].extend(i, [[round(r["t"] * 1000), round(r[field], 1)] for r in new
                                        if r.get(field) is not None], keep=MONITOR.history.maxlen)
            charts[name].flush()
        hint.visible = latest.get("cpu_temp_c") is None

    ui.timer(1.0, tick, immediate=True)


# models

def pick_file(title, pattern="GGUF models\0*.gguf\0All files\0*.*\0"):
    """Windows' own open-file dialog (this app runs on the PC it serves): the chosen path, or None."""
    import win32con
    import win32gui
    try:
        return win32gui.GetOpenFileNameW(Filter=pattern, Title=title, Flags=win32con.OFN_FILEMUSTEXIST)[0]
    except win32gui.error:
        return None  # cancelled


def models_page():
    ui.label("Models").classes("text-xl")

    with ui.card().classes("w-full"):
        with ui.row().classes("items-end gap-4 w-full"):
            name = ui.input("name").classes("w-48").mark("model-name")
            path = ui.input("GGUF path").classes("flex-grow").mark("model-path")

            async def browse(target=path):
                chosen = await run.io_bound(pick_file, "Choose a GGUF model")
                if chosen:
                    target.value = chosen

            ui.button("Browse…", on_click=browse).props("flat")
            ctx = ui.number("ctx", format="%d").classes("w-28")

        def add():
            if not name.value or not path.value:
                _notify_error("a model needs a name and a path")
                return
            try:
                with app.store() as s:
                    s.add_model(name.value.strip(), path.value.strip().strip('"'), ctx=_int(ctx.value))
            except Exception as exc:  # sqlite3.IntegrityError: the name is taken
                _notify_error(f"not added: {exc}")
                return
            name.value = path.value = ""
            listing.refresh()

        with ui.row():
            ui.button("Add", on_click=add).mark("model-add")

            def import_brain():
                with app.store() as s:
                    source = s.setting("brain_models_json", "D:/brain/scripts/models.json")
                    try:
                        added = s.import_brain_models(source)
                    except (OSError, ValueError, KeyError) as exc:
                        _notify_error(f"{source}: {exc}")
                        return
                ui.notify(f"added {', '.join(added)}" if added else f"nothing new in {source}")
                listing.refresh()

            ui.button("Import the brain's models.json", on_click=import_brain).props("flat")

    @ui.refreshable
    def listing():
        with app.store() as s:
            models = s.models()
        for m in models:
            with ui.card().classes("w-full"):
                with ui.row().classes("items-center gap-4 w-full"):
                    ui.label(m["name"]).classes("font-bold w-56")
                    size = f"{m['size_bytes'] / 2**30:.2f} GiB" if m["size_bytes"] else "file missing"
                    ui.label(f"{m['quant'] or '-'} · ctx {m['ctx'] or '-'} · {size}")
                    ui.label(f"sha256 {m['sha256'][:12]}…" if m["sha256"] else "not hashed").classes("text-sm")
                    ui.space()
                    ui.button("Edit", on_click=lambda m=m: edit(m)).props("flat dense")
                    ui.button("Hash", on_click=lambda m=m: hash_(m)).props("flat dense")
                    ui.button("Remove", on_click=lambda m=m: remove(m)).props("flat dense color=negative")
                ui.label(m["path"]).classes("text-xs text-gray-500")
                if m["notes"]:
                    ui.label(m["notes"]).classes("text-xs")
        if not models:
            ui.label("No models yet.")

    async def hash_(m):
        ui.notify(f"hashing {m['name']} ({(m['size_bytes'] or 0) / 2**30:.1f} GiB: about a minute per 15 GB)")

        def work():
            with app.store() as s:
                return s.hash_model(m["name"])
        try:
            digest = await run.io_bound(work)
        except OSError as exc:
            _notify_error(exc)
            return
        ui.notify(f"{m['name']}: {digest[:16]}…")
        listing.refresh()

    def remove(m):
        try:
            with app.store() as s:
                s.delete_model(m["name"])
        except ValueError as exc:
            _notify_error(exc)
            return
        listing.refresh()

    def edit(m):
        with ui.dialog() as dialog, ui.card().classes("w-[48rem]"):
            new_name = ui.input("name", value=m["name"]).classes("w-full")
            with ui.row().classes("w-full items-end"):
                new_path = ui.input("path", value=m["path"]).classes("flex-grow")

                async def browse():
                    chosen = await run.io_bound(pick_file, "Choose a GGUF model")
                    if chosen:
                        new_path.value = chosen

                ui.button("Browse…", on_click=browse).props("flat")
            new_ctx = ui.number("ctx", value=m["ctx"], format="%d")
            notes = ui.textarea("notes", value=m["notes"]).classes("w-full")

            def save():
                try:
                    with app.store() as s:
                        s.update_model(m["name"], name=new_name.value.strip(), path=new_path.value.strip().strip('"'),
                                       ctx=_int(new_ctx.value), notes=notes.value)
                except Exception as exc:
                    _notify_error(f"not saved: {exc}")
                    return
                dialog.close()
                listing.refresh()

            with ui.row():
                ui.button("Save", on_click=save)
                ui.button("Close", on_click=dialog.close).props("flat")
        dialog.open()

    listing()


# servers

KINDS = ["llamacpp", "bmoe-server", "bmoe-cli", "ollama", "lmstudio", "lemonade", "llama-bench"]


def servers_page():
    ui.label("Servers").classes("text-xl")

    @ui.refreshable
    def others():
        ours = {s.pid for s in SESSIONS.by_server.values() if s.pid}
        running = [(n, pid) for n, pid in running_model_servers() if pid not in ours]
        if running:
            ui.label("Model servers running that this app didn't start (it never touches them; a start is refused "
                     "while they run): " + ", ".join(f"{n} (pid {pid})" for n, pid in running)).classes(
                "text-warning")
    others()
    refusal = ui.label("").classes("text-negative")

    @ui.refreshable
    def listing():
        with app.store() as s:
            servers, models = s.servers(), [m["name"] for m in s.models()]
            saved = s.profiles()
        for srv in servers:
            with ui.card().classes("w-full"):
                with ui.row().classes("items-center gap-4 w-full"):
                    ui.label(srv["name"]).classes("font-bold w-40")
                    ui.label(f"{srv['kind']} · " + (f"{srv['host']}:{srv['port']}" if srv["port"] else "runner"))
                    ui.space()
                    ui.button("Edit", on_click=lambda srv=srv: edit(srv)).props("flat dense")
                    ui.button("Remove", on_click=lambda srv=srv: remove(srv)).props("flat dense color=negative")
                ui.label(srv["exe"]).classes("text-xs text-gray-500")
                ui.label(views.flags_text(srv["flags"]) or "(no flags)").classes("text-xs font-mono")
                if srv["kind"] not in ADAPTERS:
                    continue
                session = SESSIONS.by_server.get(srv["name"])
                with ui.row().classes("items-end gap-4"):
                    if session and not session.running:  # the memory guard stopped it
                        ui.label(f"stopped: {session.tripped[1] if session.tripped else 'the server exited'}"
                                 ).classes("text-negative")
                        ui.link(f"run {session.run_id} (log)", f"/run/{session.run_id}")
                        ui.button("Close", on_click=lambda n=srv["name"]: stop(n)).props("flat")
                    elif session:
                        state = "loading" if session.loading else "running"
                        ui.label(f"{state}: {session.model['name']}, pid {session.pid}, "
                                 f"http://{session.launch.host}:{session.launch.port}")
                        ui.link(f"run {session.run_id} (log, telemetry)", f"/run/{session.run_id}")
                        ui.button("Stop", on_click=lambda n=srv["name"]: stop(n)).props("color=negative")
                    else:
                        own = {p["name"]: p for p in saved if p["server"] == srv["name"]}
                        form = {}  # this server's system prompt box, made below the row
                        profile = ui.select({"": "none", **{n: n for n in own}}, label="profile", value="").classes(
                            "w-48").mark(f"profile-{srv['name']}")
                        model = ui.select(models, label="model", with_input=True).classes("w-64").mark(
                            f"model-{srv['name']}")
                        ctx = ui.number("ctx", format="%d").classes("w-28").mark(f"ctx-{srv['name']}")
                        extra = ui.input("extra flags").classes("w-64").mark(f"extra-{srv['name']}")

                        def fill(e, own=own, model=model, ctx=ctx, extra=extra, form=form):  # the profile's values
                            if e.value in own:
                                p = own[e.value]
                                model.value, ctx.value = p["model"], p["ctx"]
                                extra.value = views.flags_text(profiles.flags(p))
                                if "system" in form:
                                    form["system"].value = p["system_prompt"]
                        profile.on_value_change(fill)
                        ui.button("Start", on_click=lambda n=srv["name"], m=model, c=ctx, e=extra, form=form:
                                  start(n, m.value, c.value, e.value, form["system"].value if form else None)
                                  ).mark(f"start-{srv['name']}")
                if session:
                    continue
                if srv["kind"] == "llamacpp":
                    form["system"] = ui.textarea("system prompt: for every client that sends none (through the "
                                                 "model's chat template)").props("autogrow").classes("w-full").mark(
                        f"system-{srv['name']}")
                else:
                    ui.label("A system prompt reaches only modelbench's own requests here (a profile's, in its runs): "
                             "this server has no chat template to carry it to other clients.").classes(
                        "text-xs text-gray-500").mark(f"system-note-{srv['name']}")

    async def start(server_name, model_name, ctx, extra, system_prompt=None):
        if not model_name:
            _notify_error("choose a model first")
            return
        refusal.text = ""
        ui.notify(f"starting {server_name} with {model_name}…")
        client = ui.context.client  # the refresh below deletes the Start button this handler runs under
        task = asyncio.create_task(run.io_bound(SESSIONS.start, server_name, model_name, _int(ctx),
                                                views.parse_flags(extra or ""), (system_prompt or "").strip()))
        await asyncio.sleep(0.5)  # registered and loading: the page shows it with its Stop button
        listing.refresh()
        with client:
            try:
                await task
            except Busy as exc:
                refusal.text = f"Not started: {exc}"
            except Exception as exc:
                _notify_error(f"{server_name} did not come up: {exc}")
            listing.refresh()
            others.refresh()

    async def stop(server_name):
        await run.io_bound(SESSIONS.stop, server_name)
        listing.refresh()
        others.refresh()

    def remove(srv):
        try:
            with app.store() as s:
                s.delete_server(srv["name"])
        except ValueError as exc:
            _notify_error(exc)
            return
        listing.refresh()

    def edit(srv=None):
        srv = srv or {"name": "", "kind": "llamacpp", "exe": "", "host": "127.0.0.1", "port": None, "flags": [],
                      "notes": ""}
        with ui.dialog() as dialog, ui.card().classes("w-[48rem]"):
            name = ui.input("name", value=srv["name"]).classes("w-full")
            kind = ui.select(KINDS, label="kind", value=srv["kind"])
            with ui.row().classes("w-full items-end"):
                exe = ui.input("executable", value=srv["exe"]).classes("flex-grow")

                async def browse():
                    chosen = await run.io_bound(pick_file, "Choose the server", "Programs\0*.exe\0All files\0*.*\0")
                    if chosen:
                        exe.value = chosen

                ui.button("Browse…", on_click=browse).props("flat")
            with ui.row():
                host = ui.input("host", value=srv["host"])
                port = ui.number("port (none for a runner)", value=srv["port"], format="%d")
            flags = ui.input("flags at every start", value=views.flags_text(srv["flags"])).classes("w-full font-mono")
            notes = ui.textarea("notes", value=srv["notes"]).classes("w-full")

            def save():
                values = {"name": name.value.strip(), "kind": kind.value, "exe": exe.value.strip().strip('"'),
                          "host": host.value.strip(), "port": _int(port.value),
                          "flags": views.parse_flags(flags.value or ""), "notes": notes.value}
                if values["port"] in app.RESERVED_PORTS:
                    _notify_error(f"port {values['port']} is taken by {app.RESERVED_PORTS[values['port']]}")
                    return
                try:
                    with app.store() as s:
                        if srv["name"]:
                            s.update_server(srv["name"], **values)
                        else:
                            s.add_server(values.pop("name"), values.pop("kind"), values.pop("exe"), **values)
                except Exception as exc:
                    _notify_error(f"not saved: {exc}")
                    return
                dialog.close()
                listing.refresh()

            with ui.row():
                ui.button("Save", on_click=save)
                ui.button("Close", on_click=dialog.close).props("flat")
        dialog.open()

    ui.button("Add a server", on_click=lambda: edit()).props("flat")
    listing()
    ui.timer(5.0, others.refresh)
    ui.timer(5.0, lambda: listing.refresh() if SESSIONS.by_server else None)  # loading -> running, or guard-stopped


# suites

SUITE_KINDS = {"speed": "speed", "quality": "quality: scored answers"}


def suites_page():
    ui.label("Suites").classes("text-xl")
    ui.label("A suite is what a run does: its tests and their settings. To make your own, copy a suite, give it a name "
             "and a description, and change what it runs. A suite that has runs can be renamed (its runs follow) but "
             "not deleted.").classes("text-sm text-gray-600 max-w-[60rem]")
    with ui.dialog() as dialog, ui.card().classes("w-96") as box:  # the page's one, outside the cards a change redraws
        pass

    def ask(title, name, on_ok):
        """A suite name to type (or, with `name` None, a yes); `on_ok(name)` says whether it worked."""
        box.clear()
        with box:
            ui.label(title).classes("font-bold")
            field = name is not None and ui.input("name", value=name).classes("w-full").mark("suite-name")

            def ok():
                if on_ok(field.value.strip() if field else None):
                    dialog.close()
            with ui.row():
                ui.button("OK", on_click=ok).mark("suite-ok")
                ui.button("Cancel", on_click=dialog.close).props("flat")
        dialog.open()

    def change(action, done):
        """A store change on the suites: say what happened and redraw the cards; whether it worked."""
        try:
            with app.store() as s:
                action(s)
        except ValueError as exc:
            _notify_error(exc)
            return False
        ui.notify(done)
        cards.refresh()
        return True

    def copy(name):
        ask(f"Copy {name} as", f"{name}-copy",
             lambda new: change(lambda s: s.copy_suite(name, new), f"{new} made from {name}"))

    def rename(name):
        ask(f"Rename {name}", name, lambda new: change(lambda s: s.rename_suite(name, new), f"{name} is now {new}"))

    def delete(name):
        ask(f"Delete the suite {name}?", None, lambda _: change(lambda s: s.delete_suite(name), f"{name} deleted"))

    @ui.refreshable
    def cards():
        with app.store() as s:
            suites = s.suites()
        for suite in suites:
            name = suite["name"]
            with ui.card().classes("w-full"):
                with ui.row().classes("items-center gap-2 w-full"):
                    ui.label(name).classes("font-bold text-lg")
                    ui.badge(SUITE_KINDS.get(suite["kind"], suite["kind"])).props("outline")
                    ui.space()
                    for label, icon, act in (("Copy", "content_copy", copy), ("Rename", "edit", rename),
                                             ("Delete", "delete", delete)):
                        ui.button(label, icon=icon, on_click=lambda n=name, act=act: act(n)).props(
                            "flat dense").mark(f"{name}-{label.lower()}")
                notes = ui.textarea("description: what this suite checks and how long it takes",
                                    value=suite["notes"]).props("autogrow").classes("w-full").mark(f"{name}-notes")
                ui.label(views.ctx_need(suite)).classes("text-sm text-gray-600").mark(f"{name}-ctx")
                (_quality_suite_card if suite["kind"] == "quality" else _speed_suite_card)(suite, notes)

    cards()


def _sampler_inputs(name, sampler, title="sampler, the same on every server"):
    ui.label(title).classes("text-sm mt-2")
    with ui.row().classes("gap-4"):
        return {key: ui.input(key, value=str(sampler.get(key, ""))).classes("w-36").mark(f"{name}-{key}")
                for key in request.SAMPLER}


def _sampler_values(knobs):
    return {k: _number(k, w.value) for k, w in knobs.items() if str(w.value).strip()}


def _save_suite(name, new, check, notes, note=""):
    try:
        new = check(new)
    except ValueError as exc:
        _notify_error(f"not saved: {exc}")
        return
    with app.store() as s:
        s.update_suite(name, new)
        s.set_suite_notes(name, notes.value.strip())
    ui.notify(f"{name} saved" + note)


def _speed_suite_card(suite, notes):
    cfg, name = suite["config"], suite["name"]
    with ui.row().classes("items-end gap-4"):
        ladder = ui.input("ladder: prompt tokens", value=", ".join(str(n) for n in cfg.get("ladder", []))
                          ).classes("w-64").mark(f"{name}-ladder")
        reps = ui.input("repetitions", value=str(cfg.get("repetitions", ""))).classes("w-28").mark(
            f"{name}-repetitions")
        out = ui.input("output tokens (256+)", value=str(cfg.get("output_tokens", ""))).classes(
            "w-40").mark(f"{name}-output")
        warm = ui.checkbox("warmup per prompt size", value=cfg.get("warmup", True))
    knobs = _sampler_inputs(name, cfg.get("sampler") or {})
    with ui.expansion("What this suite does", icon="help_outline").classes("w-full"):
        ui.label(_speed_about({"config": cfg})).classes("text-sm max-w-[60rem]")

    def save():
        try:
            new = {**cfg, "ladder": [int(x) for x in ladder.value.replace(",", " ").split()],
                   "repetitions": int(reps.value), "output_tokens": int(out.value), "warmup": warm.value,
                   "sampler": _sampler_values(knobs)}
        except ValueError as exc:
            _notify_error(f"not saved: {exc}")
            return
        _save_suite(name, new, speed.check_config, notes, "; under 256 output tokens a run is flagged short-decode"
                    if new["output_tokens"] < speed.MIN_DECODE else "")

    ui.button("Save", on_click=save).mark(f"{name}-save")


QUALITY_NUMBERS = {"limit": "samples per test (tool use, instructions)", "max_tokens": "tokens per reply",
                   "max_steps": "agent: model turns",
                   "max_errors": "agent: failed tool calls", "sample_time_limit_s": "agent: seconds per sample",
                   "per_cell": "recall: samples per length and depth", "recall_seed": "recall: seed"}
# recall: lists edited as comma-separated text -> (label, parse one item)
QUALITY_LISTS = {"lengths": ("recall: prompt sizes (tokens)", int),
                 "depths": ("recall: depths (0 start - 1 end)", float)}


THINKING = {"on": "on (the model's default)", "off": "off (answer straight away)"}


def _quality_suite_card(suite, notes):
    cfg, name = suite["config"], suite["name"]
    tests = ui.select(quality_tests.tests(), label="tests (.text: calls as JSON in the answer; .distract: 3 similar "
                      "tools added)", multiple=True, value=cfg.get("tests", [])).props("use-chips").classes(
        "w-full").mark(f"{name}-tests")
    with ui.row().classes("items-end gap-4"):
        numbers = {key: ui.input(label, value=str(cfg.get(key, quality_suite.DEFAULTS[key]))).classes("w-40").mark(
            f"{name}-{key}") for key, label in QUALITY_NUMBERS.items()}
        logprobs = ui.checkbox("logprobs (entropy)", value=cfg.get("logprobs", False))
        thinking = ui.select(THINKING, label="thinking", value=cfg.get("thinking", "on")).classes("w-56").mark(
            f"{name}-thinking")
    with ui.row().classes("items-end gap-4"):
        lists = {key: ui.input(label, value=", ".join(f"{v:g}" for v in cfg.get(key, quality_suite.DEFAULTS[key])))
                 .classes("w-64").mark(f"{name}-{key}") for key, (label, _) in QUALITY_LISTS.items()}
    knobs = _sampler_inputs(name, cfg.get("sampler") or {})
    with ui.expansion("What each test checks", icon="help_outline").classes("w-full"):
        ui.label(QUALITY_ABOUT).classes("text-sm max-w-[60rem]")
        _test_list(quality_tests.tests())

    def save():
        try:
            new = {**cfg, "tests": list(tests.value or []), "logprobs": logprobs.value, "thinking": thinking.value,
                   **{k: int(w.value) for k, w in numbers.items()}, "sampler": _sampler_values(knobs),
                   **{k: [QUALITY_LISTS[k][1](x) for x in w.value.split(",") if x.strip()] for k, w in lists.items()}}
        except ValueError as exc:
            _notify_error(f"not saved: {exc}")
            return
        _save_suite(name, new, quality_suite.check_config, notes)

    ui.button("Save", on_click=save).mark(f"{name}-save")


def _number(key, text):
    text = str(text).strip()
    if key == "seed":
        return int(text)
    value = float(text)
    return int(value) if value.is_integer() and "." not in text else value


# profiles

PROFILES_ABOUT = ("A profile is a server and a model with their start settings, sampler, thinking and system prompt, "
                  "saved to queue again (here, on the Queue page, or `modelbench run SUITE --profile NAME`). A run "
                  "copies the profile's values, so a later edit doesn't change it. Its sampler overrides the suite's "
                  "only where set; the run then says 'sampler: profile X', since suites pin the sampler so that loop "
                  "rates rank models, not samplers. Empty fields keep the server's or the suite's value.")


def _text(value):
    return "" if value is None else str(value)


def _known_values(values, current):
    """A dropdown's options: empty (the default), the known values, and the current one if it isn't among them."""
    options = ["", *(str(v) for v in values)]
    return options + ([str(current)] if current is not None and str(current) not in options else [])


def profiles_page():
    ui.label("Profiles").classes("text-xl")
    ui.label(PROFILES_ABOUT).classes("text-sm text-gray-600 max-w-[60rem]")
    with ui.dialog() as dialog, ui.card().classes("w-[60rem] max-w-full") as box:  # the page's one, outside the cards
        pass

    def change(action, done):
        """A store change: say what happened and redraw the cards; whether it worked."""
        try:
            with app.store() as s:
                action(s)
        except ValueError as exc:
            _notify_error(exc)
            return False
        ui.notify(done)
        cards.refresh()
        return True

    def delete(name):
        box.clear()
        with box:
            ui.label(f"Delete the profile {name}?").classes("font-bold")

            def ok():
                if change(lambda s: s.delete_profile(name), f"{name} deleted"):
                    dialog.close()
            with ui.row():
                ui.button("OK", on_click=ok).mark("profile-ok")
                ui.button("Cancel", on_click=dialog.close).props("flat")
        dialog.open()

    def copy(name):
        with app.store() as s:
            new = next(n for n in (f"{name}-copy", *(f"{name}-copy{i}" for i in range(2, 100))) if not s.profile(n))
        if change(lambda s: s.copy_profile(name, new), f"{new} made from {name}: change what differs"):
            edit(new)

    def import_brain():
        with app.store() as s:
            models_json = s.setting("brain_models_json")
            servers = [x["name"] for x in s.servers() if x["kind"] == "llamacpp"]
        if not servers:
            _notify_error("add a llama.cpp server first")
            return
        try:
            with app.store() as s:
                added = profiles.import_brain(s, models_json, servers[0])
        except (OSError, ValueError, KeyError) as exc:
            _notify_error(f"not imported from {models_json}: {exc}")
            return
        ui.notify(f"added {', '.join(added)} on {servers[0]}: type their sampling values in" if added
                  else "every brain profile is here already")
        cards.refresh()

    def edit(name=None):
        with app.store() as s:
            servers = {x["name"]: x["kind"] for x in s.servers() if x["kind"] in ADAPTERS}
            models = {m["name"]: m["path"] for m in s.models()}
            p = s.profile(name) if name else None
        p = p or {"name": "", "server": next(iter(servers), None), "model": None, "ctx": None, "start": {},
                  "flags": [], "sampler": {}, "thinking": "", "system_prompt": "", "notes": ""}
        box.clear()
        with box:
            ui.label(f"Profile {name}" if name else "New profile").classes("font-bold")
            with ui.row().classes("items-end gap-4 w-full"):
                title = ui.input("name", value=p["name"]).classes("w-56").mark("profile-name")
                server = ui.select(list(servers), label="server", value=p["server"]).classes("w-48").mark(
                    "profile-server")
                model = ui.select(list(models), label="model", value=p["model"], with_input=True).classes(
                    "w-64").mark("profile-model")
                ctx = ui.select(_known_values(profiles.ctx_choices(), p["ctx"]), value=_text(p["ctx"]),
                                label="ctx (empty: the model's)", new_value_mode="add-unique").classes("w-48").mark(
                    "profile-ctx")

            def trained_ctx():  # 4k up to the GGUF's trained length
                trained = gguf.trained_ctx(models[model.value]) if model.value in models else None
                ctx.set_options(_known_values(profiles.ctx_choices(trained), _int(ctx.value)), value=ctx.value)
            model.on_value_change(trained_ctx)
            trained_ctx()

            start = {}

            @ui.refreshable
            def start_settings():
                start.clear()
                known = profiles.START.get(servers.get(server.value), {})
                if not known:
                    ui.label("This server takes ctx and extra flags only.").classes("text-sm text-gray-600")
                    return
                ui.label("server start (empty: the server's default)").classes("text-sm mt-2")
                with ui.row().classes("items-end gap-4"):
                    for key, setting in known.items():
                        value = p["start"].get(key)
                        if setting.kind == "switch":
                            field = ui.checkbox(setting.label, value=bool(value))
                        elif setting.kind == "choice":
                            field = ui.select({"": "default", **{v: v for v in setting.values}}, label=setting.label,
                                              value=value or "")
                        else:
                            field = ui.select(_known_values(setting.values, value), value=_text(value),
                                              label=setting.label, new_value_mode="add-unique")
                        start[key] = field.classes("w-56").mark(f"profile-{key}")
            server.on_value_change(start_settings.refresh)
            start_settings()
            flags = ui.input("extra flags", value=views.flags_text(p["flags"])).classes("w-full font-mono").mark(
                "profile-flags")
            knobs = _sampler_inputs("profile", p["sampler"], "sampler (empty: the suite's)")
            thinking = ui.select({"": "the suite's", **THINKING}, label="thinking", value=p["thinking"]).classes(
                "w-56").mark("profile-thinking")
            system = ui.textarea("system prompt: the first message of every request of a run", value=p["system_prompt"]
                                 ).props("autogrow").classes("w-full").mark("profile-system")
            notes = ui.textarea("notes", value=p["notes"]).props("autogrow").classes("w-full")

            def start_values():
                known = profiles.START.get(servers.get(server.value), {})
                out = {}
                for key, field in start.items():
                    if known[key].kind == "switch":
                        if field.value:
                            out[key] = True
                    elif known[key].kind == "choice":
                        if field.value:
                            out[key] = field.value
                    elif text := str(field.value or "").strip():
                        try:
                            out[key] = int(text)
                        except ValueError:
                            raise ValueError(f"{key}: a whole number, not {text!r}") from None
                return out

            def save():
                new_name = title.value.strip()
                try:
                    values = {"server": server.value, "model": model.value, "ctx": _int(ctx.value),
                              "start": start_values(), "flags": views.parse_flags(flags.value or ""),
                              "sampler": _sampler_values(knobs), "thinking": thinking.value or "",
                              "system_prompt": system.value.strip(), "notes": notes.value}
                    if not values["server"] or not values["model"]:
                        raise ValueError("choose a server and a model")
                    profiles.check({**values, "server_kind": servers[values["server"]]})
                    with app.store() as s:
                        if not name:
                            s.add_profile(new_name, **values)
                        else:
                            if new_name != name:
                                s.rename_profile(name, new_name)
                            s.update_profile(new_name, **values)
                except ValueError as exc:
                    _notify_error(f"not saved: {exc}")
                    return
                ui.notify(f"{new_name} saved")
                dialog.close()
                cards.refresh()

            with ui.row():
                ui.button("Save", on_click=save).mark("profile-save")
                ui.button("Close", on_click=dialog.close).props("flat")
        dialog.open()

    @ui.refreshable
    def cards():
        with app.store() as s:
            rows = s.profiles()
        for p in rows:
            name = p["name"]
            with ui.card().classes("w-full"):
                with ui.row().classes("items-center gap-2 w-full"):
                    ui.label(name).classes("font-bold text-lg")
                    ctx = p["ctx"] or "the model's"
                    ui.label(f"{p['server']} · {p['model']} · ctx {ctx}")
                    ui.space()
                    for label, icon, act in (("Edit", "edit", edit), ("Copy", "content_copy", copy),
                                             ("Delete", "delete", delete)):
                        ui.button(label, icon=icon, on_click=lambda n=name, act=act: act(n)).props(
                            "flat dense").mark(f"{name}-{label.lower()}")
                ui.label(views.flags_text(profiles.flags(p)) or "(no flags)").classes("text-xs font-mono")
                said = [p["sampler"] and "sampler " + ", ".join(f"{k} {v}" for k, v in p["sampler"].items()),
                        p["thinking"] and f"thinking {p['thinking']}",
                        p["system_prompt"] and f"system prompt: {p['system_prompt'][:120]}"]
                if any(said):
                    ui.label(" · ".join(x for x in said if x)).classes("text-sm text-gray-600")
                if p["notes"]:
                    ui.label(p["notes"]).classes("text-sm")
        if not rows:
            ui.label("No profiles yet.")

    with ui.row():
        ui.button("Add a profile", on_click=lambda: edit()).props("flat").mark("profile-add")
        ui.button("Import from brain", on_click=import_brain).props("flat").tooltip(
            "a profile per model of the brain's models.json, with its ctx; type the sampling values in")
    cards()
    _sweep_form()


# sweeps

SWEEP_ABOUT = ("A sweep runs one setting of a profile over several values, each with the chosen suites, to find the "
               "best value. One setting at a time on purpose: two at once multiply the runs and hide which one "
               "helped. Runs queue value by value, in the order typed.")
SWEEP_METRICS = {"decode_tps": ("decode tok/s", 1), "prefill_tps": ("prefill tok/s", 0), "score": ("quality score", 3),
                 "vram_mib": ("VRAM peak GiB", 1), "ram_mib": ("RAM peak GiB", 1), "commit_mib": ("commit peak GiB", 1)}
SWEEP_COLUMNS = ("value", "state", "runs", *(label for label, _ in SWEEP_METRICS.values()), "note")
SWEEP_VERDICTS = {"best": "the best, apart from the rest", "too few repetitions to tell": "too few repetitions to tell",
                  "only one value": "the only value that ran"}


def _sweep_title(sweep):
    values = ", ".join(map(str, sweep["values"]))
    return f"#{sweep['id']} {sweep['profile']}: {sweep['setting']} {values} · {', '.join(sweep['suites'])}"


def _values(text):
    return [v.strip() for v in (text or "").split(",") if v.strip()]


def _sweep_form():
    """The Profiles page's sweep card: a base profile, a setting of its server kind, values (its presets to start
    with), suites; queues the runs and links to the sweep's page. Below it, every sweep so far."""
    with app.store() as s:
        suites = [x["name"] for x in s.suites()]
        bases = {p["name"]: p for p in s.profiles()}
    with ui.card().classes("w-full"):
        ui.label("Sweep: one setting over several values").classes("font-bold")
        ui.label(SWEEP_ABOUT).classes("text-sm text-gray-600 max-w-[60rem]")
        with ui.row().classes("items-end gap-4 w-full"):
            base = ui.select(list(bases), label="base profile", value=next(iter(bases), None)).classes(
                "w-56").mark("sweep-profile")
            setting = ui.select({}, label="setting").classes("w-64").mark("sweep-setting")
            values = ui.input("values, in order (comma-separated)").classes("w-64").mark("sweep-values")
            picked = ui.select(suites, label="suites", multiple=True, value=[]).props("use-chips").classes(
                "min-w-[16rem]").mark("sweep-suites")
        bench = ui.label().classes("text-sm text-gray-600 font-mono")
        done = ui.row()

        def known():
            return sweeps.settings(bases[base.value]["server_kind"]) if base.value in bases else {}

        def show_bench():
            command = setting.value in known() and sweeps.bench_command(
                {"base": bases[base.value], "setting": setting.value, "values": _values(values.value)})
            bench.text = ("Speed only: llama-bench runs every value in one go, much faster (it runs every "
                          f"combination of its lists): {views.flags_text(command)}" if command else "")

        def show_presets():
            s = known().get(setting.value)
            values.value = ", ".join(s.presets) if s else ""
            show_bench()

        def show_settings():
            options = {k: s.label for k, s in known().items()}
            setting.set_options(options, value=setting.value if setting.value in options else next(iter(options), None))

        base.on_value_change(show_settings)
        setting.on_value_change(show_presets)
        values.on_value_change(show_bench)
        show_settings()
        show_presets()

        def add():
            try:
                with app.store() as s:
                    sweep_id = sweeps.queue(s, base.value, setting.value, _values(values.value), picked.value)
                    n = len(s.runs_of_sweep(sweep_id))
            except (RunError, ValueError) as exc:
                _notify_error(f"not queued: {exc}")
                return
            ui.notify(f"sweep #{sweep_id}: queued {n} run{'s' if n > 1 else ''}")
            done.clear()
            with done:
                ui.link(f"sweep #{sweep_id}: its result", f"/sweep/{sweep_id}").mark("sweep-link")
            sweep_list.refresh()

        ui.button("Queue the sweep", on_click=add).mark("sweep-add")

    @ui.refreshable
    def sweep_list():
        with app.store() as s:
            listed = s.sweeps()
        if listed:
            ui.label("Sweeps").classes("text-lg mt-4")
        for sweep in listed:
            ui.link(_sweep_title(sweep), f"/sweep/{sweep['id']}")
    sweep_list()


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
        "color": list(SERIES), "grid": {"left": 60, "right": 20, "top": 45, "bottom": 40},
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


# the overview: every model's configs, the best per suite and test, the most balanced (ticket 17)

MODEL_COLOURS = (*SERIES, "#7b61c4", "#d14d8f", "#0f8b8d", "#8a6d3b", "#5f6368")  # a model keeps its colour per page
OVERVIEW_COLUMNS = [
    ("model", "Model", "left"), ("config", "Config", "left"), ("server", "Server", "left"),
    ("machine", "Machine", "left"), ("balanced", "Balanced", "right"), ("frontier", "Frontier", "left"),
    ("quality", "Quality %", "right"), ("decode", "Decode tok/s @4k", "right"),
    ("prefill", "Prefill tok/s @4k", "right"), ("vram", "VRAM peak GiB", "right"), ("ram", "RAM +GiB", "right"),
    ("commit", "Commit +GiB", "right"), ("needs", "Needs GiB", "right"),
]
WEIGHT_LABELS = {"quality": "quality (mean score)", "speed": "speed (decode and prefill at 4k)",
                 "needs": "needs (less memory is better)"}
BEST_WORDS = {"better": "a real lead", "no difference": "inside the noise: no real lead",
              "too few pairs": "too few repeats to tell", "only one config": "the only config that ran it"}
SUITE_CELL_FORMAT = {"speed": "v => v == null ? '-' : typeof v === 'string' ? v : v.toFixed(1) + ' tok/s'",
                     "quality": "v => v == null ? '-' : typeof v === 'string' ? v : v.toFixed(0) + ' %'"}


def _gib_of(mib):
    return None if mib is None else round(mib / 1024, 1)


def _suite_value(cell, kind):
    """A suite's cell as the table sorts it: decode tok/s or the score in %, or its state in words."""
    if cell is None or cell["state"] != "ok":
        return cell and cell["state"]
    value = overview.suite_value(cell, kind)
    return None if value is None else round(value if kind == "speed" else 100 * value, 1)


def _overview_row(row, suites, here):
    out = {"key": row["key"], "model": row["model"], "config": row["config"], "server": row["server"],
           "machine": row["machine"] + ("" if row["machine"] == here else " (other machine)"),
           "balanced": _num(row["balanced"]), "frontier": "on the frontier" if row["frontier"] else "",
           "quality": None if row["quality"] is None else round(100 * row["quality"], 1),
           "decode": _num(row["decode"]), "prefill": _num(row["prefill"], 0), "vram": _gib_of(row["gpu_used_mib"]),
           "ram": _gib_of(row["ram_used_mib_net"]), "commit": _gib_of(row["commit_mib_net"]),
           "needs": _gib_of(row["needs_mib"]), "runs": row["runs"],
           "compare": [{"suite": suite, "ids": ",".join(map(str, ids))}
                       for suite, ids in row.get("vs_top", {}).items()]}
    for i, suite in enumerate(suites):
        out[f"suite{i}"] = _suite_value(row["cells"].get(suite["name"]), suite["kind"])
    return out


def _best_value(entry, value):
    return f"{value:.1f} tok/s" if entry["kind"] == "speed" else f"{100 * value:.0f} %"


def _best_text(entry):
    """`9b · fast: 50.0 tok/s, +2.0 tok/s (4 %) over 35b · fast: inside the noise`."""
    top, runner = entry["top"], entry["runner_up"]
    text = f"{top['model']} · {top['config']}: {_best_value(entry, top['value'])}"
    if runner:
        margin = (f"+{entry['margin']:.1f} tok/s" + (f" ({entry['pct']:.0f} %)" if entry["pct"] is not None else "")
                  if entry["kind"] == "speed" else f"+{100 * entry['margin']:.0f} points")
        text += f", {margin} over {runner['model']} · {runner['config']}"
    return text


def _scatter_chart(points, frontier, colours):
    series = []
    for model, colour in colours.items():
        mine = [[round(p["decode"], 1), round(p["quality"], 1), p["needs_gib"] and round(p["needs_gib"], 1),
                 p["config"]] for p in points if p["model"] == model]
        if mine:
            series.append({"name": model, "type": "scatter", "data": mine, "color": colour,
                           ":symbolSize": "v => v[2] == null ? 10 : 6 + 5 * Math.sqrt(v[2])"})
    if len(frontier) > 1:
        series.append({"name": "frontier", "type": "line", "data": [[p["decode"], p["quality"]] for p in frontier],
                       "color": "#5f6368", "lineStyle": {"type": "dashed"}, "showSymbol": False, "z": 1})
    return _echart({
        "title": {"text": "Quality against writing speed (bubble: memory needed; line: the frontier of these two)",
                  "textStyle": {"fontSize": 13}},
        "animation": False, "legend": {"type": "scroll", "bottom": 0}, "toolbox": SAVE_PNG,
        "tooltip": {":formatter": "p => p.seriesName + (p.value[3] ? ' · ' + p.value[3] : '') + '<br>' + "
                                  "p.value[0] + ' tok/s, ' + p.value[1] + ' %' + "
                                  "(p.value[2] != null ? ', needs ' + p.value[2] + ' GiB' : '')"},
        "grid": {"left": 60, "right": 30, "top": 45, "bottom": 60},
        "xAxis": {"type": "value", "name": "decode tok/s @4k", "scale": True},
        "yAxis": {"type": "value", "name": "quality %", "min": 0, "max": 100}, "series": series,
    }).classes("w-full h-96").mark("overview-scatter")


def _best_bars(bar, colours):
    speed = bar["kind"] == "speed"
    return _echart({
        "title": {"text": f"{bar['suite']}: each model's best config ({'decode tok/s @4k' if speed else 'score %'})",
                  "textStyle": {"fontSize": 13}}, "animation": False, "toolbox": SAVE_PNG,
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"left": 60, "right": 20, "top": 45, "bottom": 50},
        "xAxis": {"type": "category", "data": [f"{m}\n{c}" for m, c in zip(bar["models"], bar["configs"],
                                                                             strict=True)]},
        "yAxis": {"type": "value", "min": 0, **({} if speed else {"max": 100})},
        "series": [{"type": "bar", "name": bar["suite"], "label": {"show": True, "position": "top", "fontSize": 11},
                    "data": [{"value": round(v, 1), "itemStyle": {"color": colours.get(m)}}
                             for m, v in zip(bar["models"], bar["values"], strict=True)]}],
    }).classes("w-full h-64")


async def overview_page():
    """Every model x config x machine with its suite results, speed, memory and balanced score; the best config per
    suite and test and whether its lead is real; charts. The weights stay as the owner leaves them."""
    here = await run.io_bound(overview.this_machine)
    with app.store() as s:
        data = overview.build(s)
        weights = {**overview.DEFAULT_WEIGHTS, **(s.setting("overview_weights") or {})}
    units = data["units"]
    colours = {m: MODEL_COLOURS[i % len(MODEL_COLOURS)] for i, m in enumerate(sorted({u["model"] for u in units}))}

    ui.label("Overview").classes("text-2xl")
    ui.label("Every model with each config (a profile, or the server, ctx and flags a run was queued with) on each "
             "machine: its latest runs per suite, side by side only when they ran the same suite version (tests, "
             "limits, lengths); a config that ran a suite only with other settings says so.").classes(
        "text-sm text-gray-500 max-w-[60rem]")
    if not units:
        ui.label("No finished suite runs yet: queue some on the Queue or Profiles page.").classes("mt-4")
        return
    machines = sorted({u["machine"] for u in units})
    with ui.row().classes("w-full items-end gap-4"):
        models = ui.select(sorted(colours), label="model", multiple=True).props(
            "dense outlined use-chips clearable").classes("w-56")
        servers = ui.select(sorted({u["server"] for u in units}), label="server", multiple=True).props(
            "dense outlined use-chips clearable").classes("w-48")
        machine_filter = ui.select(machines, label="machine", multiple=True,
                                   value=[here] if here in machines else []).props(
            "dense outlined use-chips clearable").classes("w-56").mark("overview-machine")
        suite_filter = ui.select([s["name"] for s in data["suites"]], label="suite", multiple=True).props(
            "dense outlined use-chips clearable").classes("w-56")
    with ui.row().classes("w-full items-center gap-6"):
        ui.label("Balanced score weights").classes("text-sm font-medium")
        sliders = {}
        for name, label in WEIGHT_LABELS.items():
            with ui.column().classes("gap-0 w-56"):
                ui.label(label).classes("text-xs text-gray-500")
                sliders[name] = ui.slider(min=0, max=5, step=0.5, value=weights[name]).props(
                    "label").mark(f"overview-weight-{name}")

    def page():
        return overview.view(data, {k: sl.value for k, sl in sliders.items()}, models=models.value or (),
                             servers=servers.value or (), machines=machine_filter.value or (),
                             suites=suite_filter.value or ())

    @ui.refreshable
    def ranked():
        view = page()
        suites = view["suites"]
        columns = [{"name": f, "label": h, "field": f, "align": a, "sortable": True}
                   for f, h, a in OVERVIEW_COLUMNS[:4]]
        columns += [{"name": f"suite{i}", "label": s["name"], "field": f"suite{i}", "align": "right",
                     "sortable": True, ":format": SUITE_CELL_FORMAT[s["kind"]]} for i, s in enumerate(suites)]
        columns += [{"name": f, "label": h, "field": f, "align": a, "sortable": True}
                    for f, h, a in OVERVIEW_COLUMNS[4:]]
        columns.append({"name": "runs", "label": "Runs", "field": "runs", "align": "left"})
        columns.append({"name": "compare", "label": "Compare with the top", "field": "compare", "align": "left"})
        table = ui.table(columns=columns, rows=[_overview_row(r, suites, here) for r in view["rows"]], row_key="key",
                         selection="multiple", pagination={"rowsPerPage": 50}).props(
            "dense flat bordered wrap-cells").classes("w-full").mark("overview-table")
        table.add_slot("body-cell-runs", """<q-td :props="props">
            <a v-for="r in props.value" :key="r.id" :href="'/run/' + r.id" class="text-primary q-mr-xs"
               :title="r.suite">#{{ r.id }}</a></q-td>""")
        table.add_slot("body-cell-compare", """<q-td :props="props">
            <a v-for="c in props.value" :key="c.suite" :href="'/compare/' + c.ids" class="text-primary q-mr-sm"
               :title="'this config against the top one in ' + c.suite">{{ c.suite }}</a></q-td>""")
        ranked_on = ", ".join(WEIGHT_LABELS[c].split(" (")[0] for c in view["components"]) or "nothing yet"
        ui.label(f"Balanced (0-100) weighs {ranked_on}; speed and needs are scaled to the best on this page. A config "
                 "missing a suite in view has no balanced score: it is ranked per suite only (below). On the "
                 "frontier: no other config is at least as good on all of them and better on one.").classes(
            "text-sm text-gray-500 max-w-[60rem]")
        with ui.row().classes("items-end gap-4"):
            compare_in = ui.select([s["name"] for s in suites], label="compare in suite",
                                   value=suites[0]["name"] if suites else None).classes("w-56")

            def compare_ticked():
                rows = {r["key"]: r for r in view["rows"]}
                cells = [rows[t["key"]]["cells"].get(compare_in.value) for t in table.selected]
                ids = sorted({c["run"] for c in cells if c})
                if not 2 <= len(ids) <= MAX_OTHERS + 1:
                    ui.notify(f"tick 2 to {MAX_OTHERS + 1} configs that ran {compare_in.value}")
                    return
                ui.navigate.to(f"/compare/{','.join(map(str, ids))}")

            ui.button("Compare ticked configs", on_click=compare_ticked).props("unelevated").mark("overview-compare")
        charts = overview.charts(view)
        if charts["scatter"]:
            _scatter_chart(charts["scatter"], charts["frontier"], colours)

    @ui.refreshable
    def per_suite():
        view = page()
        with app.store() as s:
            best = overview.best_for(s, view)
        charts = overview.charts(view)
        _section("Best for", "Per suite and per test, the top config and its lead over the next one. \"A real lead\" "
                 "means the repeats or the paired samples agree on it (Compare's 95 % interval); \"inside the "
                 "noise\" means the next config may be as good. Compare opens the two with the runner-up as the "
                 "baseline.")
        for suite in view["suites"]:
            entries = [b for b in best if b["suite"] == suite["name"]]
            if not entries:
                continue
            with ui.card().classes("w-full p-3 gap-1").props("flat bordered").mark(f"best-{suite['name']}"):
                with ui.grid(columns="auto auto 1fr auto").classes("gap-x-4 gap-y-1 items-center"):
                    for entry in entries:
                        colour, word = SUMMARY_BADGES.get(entry["verdict"], ("grey-6", entry["verdict"]))
                        ui.label(entry["test"] or suite["name"]).classes(
                            "text-sm " + ("font-bold" if entry["test"] is None else "pl-4"))
                        ui.badge(BEST_WORDS.get(entry["verdict"], word), color=colour)
                        ui.label(_best_text(entry)).classes("text-sm")
                        if entry["compare"]:
                            ui.link("compare", f"/compare/{','.join(map(str, entry['compare']))}").classes(
                                "text-sm")
                        else:
                            ui.label("")
        if charts["bars"]:
            _section("Each model's best config per suite", "Per suite, the best config of each model.")
            with ui.grid(columns=2).classes("w-full gap-4"):
                for bar in charts["bars"]:
                    if bar["models"]:
                        _best_bars(bar, colours)
        if charts["by_ctx"]:
            _section("Writing speed by prompt size", "Per model, its fastest config at the 4k prompt: how its "
                     "writing speed holds up as the prompt grows (the speed suite's median per prompt size).")
            _overlay("Decode tok/s by prompt tokens", "prompt tokens", "tok/s", [
                {**_line(f"{line['model']} · {line['config']}", line["points"]), "color": colours[line["model"]]}
                for line in charts["by_ctx"]])

    def refilter():
        ranked.refresh()
        per_suite.refresh()

    def reweigh():
        with app.store() as s:
            s.set_setting("overview_weights", {k: sl.value for k, sl in sliders.items()})
        ranked.refresh()

    for control in (models, servers, machine_filter, suite_filter):
        control.on_value_change(refilter)
    for sl in sliders.values():
        sl.on("change", reweigh)  # on release, not while dragging
    ranked()
    per_suite()


# settings

def settings_page():
    ui.label("Settings").classes("text-xl")
    ui.label(f"Database: {config.db_path()} (MODELBENCH_HOME sets where it lives)").classes("text-sm")
    with app.store() as s:
        values = {key: s.setting(key) for key in SETTINGS}
    inputs = {}
    for key, help_text in SETTINGS.items():
        with ui.row().classes("items-end gap-4"):
            inputs[key] = ui.input(key, value="" if values[key] is None else str(values[key])).classes(
                "w-96").mark(f"setting-{key}")
            ui.label(help_text).classes("text-sm text-gray-500")

    def save():
        changed = {}
        try:
            for key, field in inputs.items():
                text = field.value.strip()
                if key.endswith(("_pct", "_s", "_port")):
                    value = float(text)
                    value = int(value) if value.is_integer() else value
                    if key.endswith("_pct") and not 0 < value <= 100:
                        raise ValueError(f"{key}: a percentage between 0 and 100")
                    if key == "ui_port" and value in app.RESERVED_PORTS:
                        raise ValueError(f"ui_port: {value} is taken by {app.RESERVED_PORTS[value]}")
                else:
                    value = text
                changed[key] = value
        except ValueError as exc:
            _notify_error(f"not saved: {exc}")
            return
        with app.store() as s:
            for key, value in changed.items():
                s.set_setting(key, value)
        ui.notify("saved; the limits apply from the next run")

    ui.button("Save", on_click=save).mark("settings-save")
