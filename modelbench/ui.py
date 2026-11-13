"""The app's pages (NiceGUI): results, a run's live and stored detail, the queue, models, servers, suites, settings.

Pages read and write through the same Store, worker and runs calls the CLI uses; anything slow (a server's start, a
model's hash, the file picker) runs on a thread so the page stays live. A running run's page polls the database every
second for new telemetry ticks, samples and log lines (the sampler and the log capture write them as they come).
"""

import asyncio
import threading

from nicegui import run, ui

from . import app, compare, config, speed, views, worker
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

    def start(self, server_name, model_name, ctx=None, flags=()):
        """Start and wait until ready (on a thread: it may take minutes); Busy or the start's error otherwise."""
        session = Session(config.db_path(), server_name, model_name, ctx=ctx, flags=flags)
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


def _nav():
    with ui.header().classes("items-center gap-4 py-2"):
        ui.label("modelbench").classes("text-lg font-bold")
        for label, path in (("Results", "/"), ("Compare", "/compare"), ("Queue", "/queue"), ("Models", "/models"),
                            ("Servers", "/servers"), ("Suites", "/suites"), ("Settings", "/settings")):
            ui.link(label, path).classes("text-white no-underline")


def root():
    _nav()
    ui.sub_pages({"/": results_page, "/run/{run_id}": run_page, "/compare": compare_page,
                  "/compare/{ids}": compare_page, "/queue": queue_page, "/models": models_page,
                  "/servers": servers_page, "/suites": suites_page, "/settings": settings_page})


# results

RESULT_COLUMNS = [
    ("id", "Run", 70), ("started", "Started", 130), ("status", "Status", 110), ("suite", "Suite", 80),
    ("model", "Model", 170), ("quant", "Quant", 80), ("server", "Server", 120), ("backend", "Backend", 85),
    ("ctx", "Ctx", 75), ("prompts", "Prompt tokens", 140), ("decode_tps", "Decode tok/s p50", 150),
    ("decode_first", "Decode (1st)", 105), ("prefill_tps", "Prefill tok/s p50", 150), ("ttft_ms", "TTFT ms p50", 140),
    ("quality", "Quality score", 115), ("load_s", "Load s", 75), ("ram_pct", "RAM peak %", 100),
    ("ram_net_gib", "RAM +GiB", 90),
    ("commit_pct", "Commit peak %", 115), ("commit_net_gib", "Commit +GiB", 105), ("vram_gib", "VRAM peak GiB", 115),
    ("spill", "Spill", 65), ("flags", "Run flags", 160), ("launch", "Launch flags", 260), ("build", "Build", 200),
    ("driver", "Driver", 80), ("sha256", "SHA-256", 90), ("error", "Error", 260),
]


QUALITY_COLUMNS = [
    ("id", "Run", 70), ("started", "Started", 130), ("test", "Test", 190), ("model", "Model", 170),
    ("quant", "Quant", 80), ("server", "Server", 120), ("backend", "Backend", 85), ("ctx", "Ctx", 75),
    ("n", "Samples", 85), ("score", "Score", 80), ("passed", "Passed", 80), ("errors", "Errors", 75),
    ("loop_rate", "Loop rate", 90), ("text_loop_rate", "Text loop rate", 120), ("turns", "Turns", 75),
    ("ends", "Ended by", 170), ("output_tokens", "Output tokens", 115), ("time_s", "s per sample", 105),
    ("status", "Status", 90), ("flags", "Run flags", 160), ("launch", "Launch flags", 260), ("build", "Build", 200),
    ("sha256", "SHA-256", 90),
]


def _grid_columns(columns):
    return [{"field": f, "headerName": h, "width": w, "sortable": True, "filter": True, "resizable": True}
            for f, h, w in columns]


def _rows(runs):
    """(a row per run, a row per quality test of each run)."""
    return [views.result_row(r) for r in runs], [row for r in runs for row in views.quality_rows(r)]


def results_page():
    ui.label("Results").classes("text-xl")
    with app.store() as s:
        rows, test_rows = _rows(s.runs(limit=1000))
    search = ui.input("search").props("clearable dense").classes("w-80")
    with ui.tabs() as tabs:
        runs_tab, tests_tab = ui.tab("Runs"), ui.tab("Quality per test")
    with ui.tab_panels(tabs, value=runs_tab).classes("w-full"):
        with ui.tab_panel(runs_tab):
            grid = ui.aggrid({
                "columnDefs": _grid_columns(RESULT_COLUMNS),
                "rowData": rows, "rowSelection": {"mode": "multiRow", "enableClickSelection": False},
            }).classes("w-full").style("height: 70vh")
        with ui.tab_panel(tests_tab):
            tests_grid = ui.aggrid({"columnDefs": _grid_columns(QUALITY_COLUMNS), "rowData": test_rows}).classes(
                "w-full").style("height: 70vh")
            tests_grid.on("cellClicked", lambda e: ui.navigate.to(f"/run/{e.args['data']['id']}"))
    search.on_value_change(lambda e: [g.run_grid_method("setGridOption", "quickFilterText", e.value or "")
                                      for g in (grid, tests_grid)])
    grid.on("cellClicked", lambda e: e.args.get("colId") == SELECTION_COLUMN
            or ui.navigate.to(f"/run/{e.args['data']['id']}"))

    async def compare_selected():
        ids = sorted(row["id"] for row in await grid.get_selected_rows())
        if not 2 <= len(ids) <= 4:
            ui.notify("tick 2 to 4 runs: the oldest is the baseline (the Compare page can change it)")
            return
        ui.navigate.to(f"/compare/{','.join(map(str, ids))}")

    ui.button("Compare ticked runs", on_click=compare_selected).props("dense")

    def refresh():  # runs finish and new ones start while the page is open
        with app.store() as s:
            grid.options["rowData"], tests_grid.options["rowData"] = _rows(s.runs(limit=1000))
        grid.update()
        tests_grid.update()

    ui.timer(5.0, refresh)
    ui.label("Click a run for its detail and full log.").classes("text-sm text-gray-500")


# one run: live while it runs, stored afterwards

def _chart(title, series, y_name, limits=()):
    """An ECharts line chart over seconds since the run started; `limits` are (label, value) dashed lines."""
    options = {
        "title": {"text": title, "textStyle": {"fontSize": 13}}, "animation": False,
        "tooltip": {"trigger": "axis"}, "legend": {"top": 0, "right": 0},
        "grid": {"left": 55, "right": 20, "top": 40, "bottom": 30}, "toolbox": SAVE_PNG,
        "xAxis": {"type": "value", "name": "s"}, "yAxis": {"type": "value", "name": y_name, "scale": True},
        "series": [{"name": name, "type": "line", "showSymbol": False, "data": []} for name in series],
    }
    if limits:
        options["series"][0]["markLine"] = {"symbol": "none", "lineStyle": {"type": "dashed", "color": "#c62828"},
                                            "data": [{"yAxis": v, "name": label} for label, v in limits]}
    return ui.echart(options).classes("w-full h-64")


TICK_SERIES = {  # chart -> [(series, telemetry field, scale)]
    "memory": [("RAM %", "ram_pct", 1), ("commit %", "commit_pct", 1)],
    "vram": [("card", "gpu_used_mib", 1), ("server dedicated", "proc_dedicated_mib", 1),
             ("server shared", "proc_shared_mib", 1)],
    "gpu": [("GPU util %", "gpu_util_pct", 1), ("server GPU %", "proc_gpu_util_pct", 1)],
}


def run_page(run_id: str):
    run_id = int(run_id)
    with app.store() as s:
        run = s.run(run_id)
        if run is None:
            ui.label(f"No run {run_id}.")
            return
        limits = (s.setting("ram_limit_pct", 85), s.setting("commit_limit_pct", 90))
    state = {"tick": -1, "line": -1, "sample": 0, "status": run["status"]}

    @ui.refreshable
    def header():
        with app.store() as s:
            r = s.runs(ids=[run_id])[0]
        row = views.result_row(r)
        ui.label(f"Run {run_id}: {r['kind']}{' ' + r['suite'] if r['suite'] else ''}, {r['status']}").classes("text-xl")
        if r["error"]:
            ui.label(r["error"]).classes("text-negative")
        with ui.grid(columns=4).classes("gap-x-6 gap-y-0 text-sm"):
            for label, key in (("model", "model"), ("quant", "quant"), ("server", "server"), ("build", "build"),
                               ("backend", "backend"), ("ctx", "ctx"), ("load s", "load_s"), ("driver", "driver"),
                               ("run flags", "flags"), ("launch flags", "launch"), ("spill", "spill"),
                               ("sha256", "sha256")):
                ui.label(f"{label}: {row[key] if row[key] not in (None, '') else '-'}")
        rungs = (r["result"] or {}).get("rungs") or []
        if rungs:
            ui.table(columns=[{"name": c, "label": c, "field": c} for c in
                              ("prompt", "n", "TTFT p50", "TTFT p90", "TTST p50", "prefill t/s", "decode t/s",
                               "ITL p50", "ITL p99", "E2E p50")],
                     rows=[{"prompt": rr.get("prompt_tokens"), "n": rr["n"],
                            "TTFT p50": _p(rr, "ttft_ms"), "TTFT p90": _p(rr, "ttft_ms", "p90"),
                            "TTST p50": _p(rr, "ttst_ms"), "prefill t/s": _p(rr, "prefill_tps"),
                            "decode t/s": _p(rr, "decode_tps"), "ITL p50": _p(rr, "itl_ms", digits=2),
                            "ITL p99": _p(rr, "itl_ms", "p99", 2), "E2E p50": _p(rr, "e2e_ms", digits=0)}
                           for rr in rungs]).props("dense flat")
        for metric, c in ((r["result"] or {}).get("timing_check") or {}).items():
            ui.label(f"check {metric}: client {c['client']}, server {c['server']} ({c['diff_pct']:+} %)").classes(
                "text-sm")
        _quality_detail(r)

    header()
    with ui.row().classes("items-center gap-2"):
        ui.label("Export").classes("text-sm")
        ui.button("JSON", on_click=lambda: _export_run(compare.run_json, run_id, f"modelbench-run-{run_id}.json"))
        ui.button("CSV", on_click=lambda: _export_run(compare.run_csv, run_id, f"modelbench-run-{run_id}.csv"))
        ui.label("PNG: each chart's save button").classes("text-sm text-gray-500")

    ui.label("Memory against the abort limits").classes("text-lg mt-2")
    with ui.row().classes("w-full gap-8"):
        ram_label, commit_label = ui.label("RAM -"), ui.label("commit -")
    with ui.row().classes("w-full gap-8 no-wrap"):
        ram_bar = ui.linear_progress(0, show_value=False).classes("w-1/2")
        commit_bar = ui.linear_progress(0, show_value=False).classes("w-1/2")

    with ui.grid(columns=2).classes("w-full"):
        charts = {"memory": _chart("RAM and commit", [n for n, *_ in TICK_SERIES["memory"]], "%",
                                   (("RAM limit", limits[0]), ("commit limit", limits[1]))),
                  "vram": _chart("VRAM", [n for n, *_ in TICK_SERIES["vram"]], "MiB"),
                  "gpu": _chart("GPU", [n for n, *_ in TICK_SERIES["gpu"]], "%"),
                  "tps": _chart("tok/s per request", ["decode", "prefill"], "tok/s")}
    charts["tps"].options["yAxis"] = [{"type": "value", "name": "decode", "scale": True},
                                      {"type": "value", "name": "prefill", "scale": True}]
    charts["tps"].options["series"][1]["yAxisIndex"] = 1

    ui.label("Log").classes("text-lg mt-2")
    with ui.row().classes("items-center gap-4"):
        log_filter = ui.input("filter: raw lines and parsed fields").props("clearable dense").classes("w-96")
        follow = ui.checkbox("follow", value=run["status"] in LIVE)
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
            samples = s.samples(run_id)[state["sample"]:]
        started = r["started_at"]
        if ticks:
            state["tick"] = ticks[-1]["seq"]
            for name, chart in charts.items():
                if name == "tps":
                    continue
                for i, (_, field, scale) in enumerate(TICK_SERIES[name]):
                    chart.options["series"][i]["data"].extend(
                        [round(t["t"] - started, 2), round(t[field] * scale, 1)] for t in ticks
                        if t.get(field) is not None and t["phase"] != "baseline")
                chart.update()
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
            measured = [x for x in samples if not x["warmup"] and not x["error"]]
            for i, field in enumerate(("decode_tps", "prefill_tps")):
                charts["tps"].options["series"][i]["data"].extend(
                    [round(x["t"] - started, 2), round(x[field], 1)] for x in measured if x[field])
            charts["tps"].update()
        if lines:
            state["line"] = lines[-1]["seq"]
            rows = [_log_row(line) for line in lines]
            log_grid.options["rowData"].extend(rows)  # what a reconnecting page renders
            log_grid.run_grid_method("applyTransaction", {"add": rows})
            if follow.value:
                log_grid.run_grid_method("ensureIndexVisible", len(log_grid.options["rowData"]) - 1)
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


def _overlay(title, x_name, y_name, series, x_type="value", categories=None):
    """An ECharts chart of several runs' series on one set of axes, with its own PNG save."""
    return ui.echart({
        "title": {"text": title, "textStyle": {"fontSize": 13}}, "animation": False, "tooltip": {"trigger": "axis"},
        "legend": {"type": "scroll", "bottom": 0}, "toolbox": SAVE_PNG,
        "grid": {"left": 60, "right": 60, "top": 45, "bottom": 60},
        "xAxis": {"type": x_type, "name": x_name, **({"data": categories} if categories else {})},
        "yAxis": y_name if isinstance(y_name, list) else {"type": "value", "name": y_name, "scale": True},
        "series": series,
    }).classes("w-full h-80")


def _line(name, data, axis=0, dashed=False, points=True):
    return {"name": name, "type": "line", "showSymbol": points, "data": data, "yAxisIndex": axis,
            **({"lineStyle": {"type": "dashed"}} if dashed else {})}


def compare_page(ids: str = ""):
    """A baseline and 1-3 runs: Overview (provenance and deltas), Speed, Memory and Quality."""
    chosen = list(dict.fromkeys(int(i) for i in ids.split(",") if i.strip().isdigit()))  # the baseline once
    dropped = chosen[MAX_OTHERS + 1:]
    chosen = chosen[:MAX_OTHERS + 1]
    with app.store() as s:
        candidates = {r["id"]: compare.label(r) for r in s.runs(limit=1000)
                      if (r["result"] or {}).get("rungs") or (r["result"] or {}).get("tests")}
        known = {r["id"] for r in s.runs(ids=chosen)} if chosen else set()
    ui.label("Compare").classes("text-xl")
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
        return
    if missing := [i for i in chosen if i not in known]:
        ui.label(f"No run {', '.join(map(str, missing))}.")
        return
    with app.store() as s:
        result = compare.compare(s, chosen[0], chosen[1:])
    if dropped:
        result["notes"].append(f"only {MAX_OTHERS} runs against one baseline: left out {', '.join(map(str, dropped))}")
    names = [result["base"]["label"], *(o["label"] for o in result["others"])]

    with ui.row().classes("items-center gap-2"):
        ui.label("Export").classes("text-sm")
        stem = f"modelbench-compare-{'-'.join(map(str, chosen))}"
        ui.button("JSON", on_click=lambda: ui.download.content(compare.to_json(result), stem + ".json")).props(
            "dense")
        ui.button("CSV", on_click=lambda: ui.download.content(compare.to_csv(result), stem + ".csv")).props("dense")
        ui.label("PNG: each chart's save button").classes("text-sm text-gray-500")
    for note in result["notes"]:
        ui.label(note).classes("text-warning")
    for apart in result["apart"]:
        ui.label(f"#{apart['run_id']} shown apart, not compared: {apart['reason']}").classes("text-warning")

    with ui.tabs() as tabs:
        overview, speed_tab, memory_tab, quality = (ui.tab(n) for n in ("Overview", "Speed", "Memory", "Quality"))
    with ui.tab_panels(tabs, value=overview).classes("w-full"):
        with ui.tab_panel(overview):
            ui.label("Provenance (a highlighted row differs between the runs)").classes("text-lg")
            with ui.grid(columns=len(names) + 1).classes("gap-x-6 gap-y-0 text-sm"):
                ui.label("")
                for name in names:
                    ui.label(name).classes("font-bold")
                for row in result["provenance"]["rows"]:
                    style = "bg-amber-2 font-bold" if row["field"] in result["provenance"]["differs"] else ""
                    ui.label(row["field"]).classes(style)
                    for value in row["values"]:
                        ui.label("-" if value in (None, "") else str(value)).classes(style + " break-all")
            ui.label("Deltas against the baseline: aligned by (prompt size, repetition); a delta whose interval "
                     "holds 0 is no difference").classes("text-lg mt-4")
            _delta_table([_delta_row(o["label"], d) for o in result["others"] for d in o["deltas"]])
        with ui.tab_panel(speed_tab):
            by_context = result["charts"]["by_context"]
            _overlay("tok/s by prompt size (p50): decode solid, prefill dashed", "prompt tokens",
                     [{"type": "value", "name": "decode", "scale": True},
                      {"type": "value", "name": "prefill", "scale": True}],
                     [*(_line(f"{c['label']} decode", c["decode"]) for c in by_context),
                      *(_line(f"{c['label']} prefill", c["prefill"], 1, True) for c in by_context)])
            ttft = result["charts"]["ttft"]
            _overlay("TTFT percentiles (ms)", "", "ms",
                     [{"name": f"{t['label']} · {r['prompt']:.0f} tok", "type": "bar",
                       "data": [r[k] for k in compare.PERCENTILE_KEYS]} for t in ttft for r in t["rungs"]],
                     x_type="category", categories=list(compare.PERCENTILE_KEYS))
        with ui.tab_panel(memory_tab):
            with ui.grid(columns=2).classes("w-full"):
                for field, title in compare.MEMORY_SERIES.items():
                    _overlay(f"{title} (GiB) over time", "s", "GiB", [
                        _line(m["label"], [[t, round(v / 1024, 2)] for t, v in m[field]], points=False)
                        for m in result["charts"]["memory"]])
            ui.label("Peaks and load time (one value per run: no interval)").classes("text-lg mt-4")
            _delta_table([_delta_row(o["label"], d) for o in result["others"] for d in o["run_deltas"]])
        with ui.tab_panel(quality):
            scores = result["charts"]["quality"]
            tests = list(dict.fromkeys(t for q in scores for t in q["tests"]))
            if not tests:
                ui.label("None of these runs has quality scores: queue a quality suite run.").classes("text-gray-500")
            else:
                _overlay("Score per test", "", "score", [
                    {"name": q["label"], "type": "bar", "data": [q["tests"].get(t) for t in tests]} for q in scores],
                    x_type="category", categories=tests)
                ui.label("Deltas against the baseline: samples paired by (test, sample, epoch); a delta whose "
                         "interval holds 0 is no difference").classes("text-lg mt-4")
                _delta_table([_quality_delta_row(o["label"], d) for o in result["others"] for d in o["quality"]],
                             QUALITY_DELTA_COLUMNS)


# the queue

def queue_page():
    ui.label("Queue").classes("text-xl")
    with app.store() as s:
        suites = [x["name"] for x in s.suites()]
        models = [m["name"] for m in s.models()]
        servers = [x["name"] for x in s.servers() if x["kind"] in ADAPTERS]

    with ui.card().classes("w-full"):
        ui.label("Queue a run")
        with ui.row().classes("items-end gap-4"):
            suite = ui.select(suites, label="suite", value=suites[0] if suites else None).classes("w-32")
            model = ui.select(models, label="model", with_input=True).classes("w-64").mark("queue-model")
            server = ui.select(servers, label="server").classes("w-48").mark("queue-server")
            ctx = ui.number("ctx (default: the model's)", format="%d").classes("w-48")
            ladder = ui.input("ladder (default: the suite's)", placeholder="512, 4096, 12288").classes("w-56")
            reps = ui.number("repetitions", format="%d").classes("w-28")
            out = ui.number("output tokens", format="%d").classes("w-32")
            limit = ui.number("quality: samples per test", format="%d").classes("w-44")
        flags = ui.input("extra server flags for this run", placeholder="--n-cpu-moe 30").classes("w-full")

        def add():
            try:
                with app.store() as s:
                    run_id = worker.enqueue(
                        s, suite.value, server.value, model.value, ctx=_int(ctx.value),
                        flags=views.parse_flags(flags.value or ""),
                        ladder=[int(x) for x in ladder.value.replace(",", " ").split()] if ladder.value else None,
                        repetitions=_int(reps.value), output_tokens=_int(out.value), limit=_int(limit.value))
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
            with ui.row().classes("items-center gap-4"):
                ui.link(f"run {r['id']}", f"/run/{r['id']}")
                ui.label(f"running: {r['kind']} {r['suite'] or ''} {r['model'] or ''} on {r['server'] or ''}")
                if r["kind"] == "suite":
                    ui.button("Cancel", on_click=lambda r=r: _cancel(r["id"])).props("flat dense color=negative")
        for place, run_id in enumerate(order):
            r = queued[run_id]
            with ui.row().classes("items-center gap-2"):
                ui.label(f"{place + 1}.")
                ui.link(f"run {run_id}", f"/run/{run_id}")
                what = (f"{len(r['config']['tests'])} tests, {r['config'].get('limit')} samples each"
                        if r["config"].get("tests") else f"ladder {r['config'].get('ladder')}")
                ui.label(f"queued: {r['suite']} {r['model']} on {r['server']}, {what}"
                         + (f", flags {views.flags_text(r['config']['flags'])}" if r["config"].get("flags") else ""))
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

KINDS = ["llamacpp", "bmoe-server", "bmoe-cli"]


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
                        model = ui.select(models, label="model", with_input=True).classes("w-64").mark(
                            f"model-{srv['name']}")
                        ctx = ui.number("ctx", format="%d").classes("w-28")
                        extra = ui.input("extra flags").classes("w-64").mark(f"extra-{srv['name']}")
                        ui.button("Start", on_click=lambda n=srv["name"], m=model, c=ctx, e=extra:
                                  start(n, m.value, c.value, e.value)).mark(f"start-{srv['name']}")

    async def start(server_name, model_name, ctx, extra):
        if not model_name:
            _notify_error("choose a model first")
            return
        refusal.text = ""
        ui.notify(f"starting {server_name} with {model_name}…")
        client = ui.context.client  # the refresh below deletes the Start button this handler runs under
        task = asyncio.create_task(run.io_bound(SESSIONS.start, server_name, model_name, _int(ctx),
                                                views.parse_flags(extra or "")))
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

def suites_page():
    ui.label("Suites").classes("text-xl")
    with app.store() as s:
        suites = s.suites()
    for suite in suites:
        with ui.card().classes("w-full"):
            ui.label(f"{suite['name']} ({suite['kind']})").classes("font-bold")
            (_quality_suite_card if suite["kind"] == "quality" else _speed_suite_card)(suite)


def _sampler_inputs(name, sampler):
    ui.label("sampler, the same on every server").classes("text-sm mt-2")
    with ui.row().classes("gap-4"):
        return {key: ui.input(key, value=str(sampler.get(key, ""))).classes("w-36").mark(f"{name}-{key}")
                for key in sorted(speed.SAMPLER_KEYS)}


def _sampler_values(knobs):
    return {k: _number(k, w.value) for k, w in knobs.items() if str(w.value).strip()}


def _save_suite(name, new, check, note=""):
    try:
        new = check(new)
    except ValueError as exc:
        _notify_error(f"not saved: {exc}")
        return
    with app.store() as s:
        s.update_suite(name, new)
    ui.notify(f"{name} saved" + note)


def _speed_suite_card(suite):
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

    def save():
        try:
            new = {**cfg, "ladder": [int(x) for x in ladder.value.replace(",", " ").split()],
                   "repetitions": int(reps.value), "output_tokens": int(out.value), "warmup": warm.value,
                   "sampler": _sampler_values(knobs)}
        except ValueError as exc:
            _notify_error(f"not saved: {exc}")
            return
        _save_suite(name, new, speed.check_config, "; under 256 output tokens a run is flagged short-decode"
                    if new["output_tokens"] < speed.MIN_DECODE else "")

    ui.button("Save", on_click=save).mark(f"{name}-save")


QUALITY_NUMBERS = {"limit": "samples per test", "max_tokens": "tokens per reply", "max_steps": "agent: model turns",
                   "max_errors": "agent: failed tool calls", "sample_time_limit_s": "agent: seconds per sample"}


def _quality_suite_card(suite):
    cfg, name = suite["config"], suite["name"]
    tests = ui.select(quality_tests.tests(), label="tests (.text: calls as JSON in the answer; .distract: 3 similar "
                      "tools added)", multiple=True, value=cfg.get("tests", [])).props("use-chips").classes(
        "w-full").mark(f"{name}-tests")
    with ui.row().classes("items-end gap-4"):
        numbers = {key: ui.input(label, value=str(cfg.get(key, quality_suite.DEFAULTS[key]))).classes("w-40").mark(
            f"{name}-{key}") for key, label in QUALITY_NUMBERS.items()}
        logprobs = ui.checkbox("logprobs (entropy)", value=cfg.get("logprobs", False))
    knobs = _sampler_inputs(name, cfg.get("sampler") or {})

    def save():
        try:
            new = {**cfg, "tests": list(tests.value or []), "logprobs": logprobs.value,
                   **{k: int(w.value) for k, w in numbers.items()}, "sampler": _sampler_values(knobs)}
        except ValueError as exc:
            _notify_error(f"not saved: {exc}")
            return
        _save_suite(name, new, quality_suite.check_config)

    ui.button("Save", on_click=save).mark(f"{name}-save")


def _number(key, text):
    text = str(text).strip()
    if key == "seed":
        return int(text)
    value = float(text)
    return int(value) if value.is_integer() and "." not in text else value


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
