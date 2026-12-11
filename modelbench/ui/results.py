"""The results table and one run's page: live while it runs, stored afterwards.

The run page reads as a report: a header with the run's status and what ran where, stat tiles with the headline
numbers, cards for the timing and the setup, the suite's own results (speed per prompt size, quality per test, the
sessions), then the memory against the abort limits, the telemetry charts and the server's log."""

import statistics
from urllib.parse import quote

from nicegui import run, ui

from .. import app, bundle, compare, views, worker
from ..quality import viewer
from ..runs import RunError
from . import style
from .shared import (
    DEPTH_ABOUT,
    HWINFO_HINT,
    LIVE,
    REFRESH,
    SAVE_PNG,
    SESSIONS,
    STATUS_COLOURS,
    LiveChart,
    _depth_heatmap,
    _echart,
    _notify_error,
    _progress_text,
    _table_columns,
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
    ("sampler", "Sampler", "left"),
    ("sha256", "SHA-256", "left"),
    ("error", "Error", "left"),
]
DEFAULT_COLUMNS = ["id", "started", "status", "what", "model", "quant", "server", "sampler", "took_s", "decode_tps",
                   "prefill_tps", "quality", "ram_pct", "vram_gib", "gpu_temp", "machine", "flags"]
# the widest a results cell grows (px) before its text ends in an ellipsis; the whole text is its tooltip
RESULT_WIDTHS = {"started": 130, "what": 130, "model": 240, "quant": 90, "server": 150, "backend": 90,
                 "decode_tps": 150, "prefill_tps": 150, "ttft_ms": 150, "prompts": 150, "spill": 60, "flags": 200,
                 "launch": 280, "build": 200, "driver": 90, "machine": 130, "profile": 200, "sampler": 220,
                 "sha256": 90, "error": 280}

QUALITY_COLUMNS = [
    ("id", "Run", 70), ("started", "Started", 130), ("test", "Test", 190), ("model", "Model", 170),
    ("quant", "Quant", 80), ("server", "Server", 120), ("backend", "Backend", 85), ("ctx", "Ctx", 75),
    ("n", "Samples", 85), ("score", "Score", 80), ("passed", "Passed", 80), ("interval", "Pass rate 95 %", 120),
    ("base", "Base score", 95), ("pass_1", "pass@1", 80), ("pass_2", "pass@2", 80),
    ("tool_errors", "Tool errors", 95), ("errors", "Errors", 75),
    ("loop_rate", "Loop rate", 90), ("text_loop_rate", "Text loop rate", 120), ("turns", "Turns", 75),
    ("ends", "Ended by", 170), ("output_tokens", "Output tokens", 115), ("time_s", "s per sample", 105),
    ("status", "Status", 90), ("flags", "Run flags", 160), ("launch", "Launch flags", 260), ("build", "Build", 200),
    ("machine", "Machine", 150), ("sha256", "SHA-256", 90),
]

# what a terse column name means, as its header's tooltip
TIPS = {
    "id": "The run's number: click a row to open its report.",
    "started": "When the run started, local time.",
    "what": "The suite the run measured (speed, tool-use, code, …), or serve: a server started by hand.",
    "quant": "The model file's quantization: how many bits its weights keep.",
    "server": "The inference server that ran the model.",
    "backend": "The compute backend the server's log names (CUDA, Vulkan, CPU).",
    "ctx": "Context length: the most tokens (prompt and answer) the server was started for.",
    "took_s": "How long the whole run took, the model's load included.",
    "decode_tps": "Writing speed: tokens the model generates per second, the median (p50) of the requests, one value "
                  "per prompt size.",
    "prefill_tps": "Reading speed: prompt tokens processed per second, the median per prompt size.",
    "ttft_ms": "Time to first token, in ms: the wait before the answer starts, the median per prompt size.",
    "prompts": "The prompt sizes the speed suite sent, in the server's own tokens.",
    "decode_first": "Decode tok/s at the smallest prompt size.",
    "quality": "The share of the quality samples passed, 0 to 1.",
    "load_s": "Seconds until the server answered: the model's load.",
    "ram_pct": "The highest system RAM use during the run, % of the physical RAM.",
    "ram_net_gib": "The RAM the run added over the idle machine, in GiB.",
    "commit_pct": "The highest commit charge (memory promised to programs: RAM and page file), % of the commit limit. "
                  "At the limit Windows refuses memory and programs crash.",
    "commit_net_gib": "The commit charge the run added over the idle machine, in GiB.",
    "vram_gib": "The highest GPU memory use, in GiB.",
    "gpu_temp": "The GPU's highest temperature.",
    "cpu_temp": "The CPU's highest temperature (from HWiNFO's log).",
    "spill": "yes when the model didn't fit the GPU's memory and spilled into shared system memory: much slower.",
    "flags": "Notes the run raised about itself (spill, short-decode, …): the run's page explains each.",
    "launch": "The server's command-line flags.",
    "build": "The server's version.",
    "driver": "The GPU driver's version.",
    "machine": "The PC's RAM: size, layout and speed.",
    "profile": "The saved launch profile the run used.",
    "sampler": "The sampling settings sent with every request, and where they came from.",
    "sha256": "The start of the model file's SHA-256: tells two files of the same name apart.",
    "error": "Why the run failed.",
    "test": "The quality test: a set of samples from a public benchmark.",
    "n": "Samples: the problems the test asked.",
    "score": "The share of the samples passed, 0 to 1.",
    "passed": "Samples passed.",
    "interval": "The pass rate's 95 % confidence interval: with this few samples, the true rate likely lies in it.",
    "base": "A code test's score on its base tests alone, without the extra (plus) tests.",
    "pass_1": "An edit test: the share solved on the first try.",
    "pass_2": "An edit test: the share solved within two tries (the second sees the failing tests).",
    "tool_errors": "Tool calls that failed, per sample.",
    "errors": "Samples that ended in an error.",
    "loop_rate": "The share of samples where the model repeated the same tool call over and over.",
    "text_loop_rate": "The share of samples where the model repeated the same text over and over.",
    "turns": "Conversation turns per sample (agentic tests).",
    "ends": "How the samples ended: passed, failed, looping, cut-reply, …",
    "output_tokens": "Tokens the model wrote per sample.",
    "time_s": "Seconds per sample.",
}

# what each run flag means (speed.py, quality/suite.py, runs.py, quality/sessions.py)
FLAG_ABOUT = {
    "spill": "The model didn't fit the GPU's memory: part spilled into shared system memory, which is much slower.",
    "short-decode": "Some answers ended before the asked number of tokens: their writing speed is less certain.",
    "tokens-calibrated": "Prompt sizes were counted with two calibration requests, not the server's own tokenizer.",
    "nonconforming": "A warm prompt cache served part of a prefill: those requests are never averaged in.",
    "backend-unknown": "The server's log didn't say which backend (CUDA, Vulkan, CPU) ran the model.",
    "log-errors": "The server's log has error lines.",
    "template-no-tools": "The model's chat template can't take tools: llama.cpp drops them silently.",
    "sample-errors": "Some samples ended in an error.",
    "thinking-not-off": "Thinking was set off, but the model still reasoned in some answers.",
    "lengths-skipped": "Recall prompt sizes that didn't fit the context were skipped.",
    "false-claims": "The model claimed tickets done that their hidden tests don't pass.",
}

_PILL_JS = ", ".join(f"'{k}': '{v}'" for k, v in STATUS_COLOURS.items())
STATUS_PILL = ("""<q-td :props="props"><span class="mb-pill" :class="({""" + _PILL_JS
               + """})[props.value] || 'grey'">{{ props.value }}</span><q-tooltip v-if="props.row.error"
    max-width="40rem">{{ props.row.error }}</q-tooltip></q-td>""")
CELL = """<q-td :props="props"><div class="rb-cell" :style="props.col.max ? {maxWidth: props.col.max + 'px'} : {}"
    :title="props.value == null ? '' : String(props.value)">{{ props.value }}</div></q-td>"""
HEAD = """<q-th :props="props">{{ props.col.label }}<q-tooltip v-if="props.col.tip" max-width="20rem">
    {{ props.col.tip }}</q-tooltip></q-th>"""
RUN_LINK = """<q-td :props="props"><a :href="'/run/' + props.value" class="rb-id">#{{ props.value }}</a></q-td>"""

CSS = """
.rb .q-table th{white-space:nowrap}
.rb .q-table td{white-space:nowrap}
.rb-cell{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.rb-id{color:var(--accent);text-decoration:none;font-variant-numeric:tabular-nums}
.rb-table tbody tr{cursor:pointer}
.rb-table .q-table__middle{max-height:calc(100vh - 300px)}
.rb-table thead th{position:sticky;top:0;z-index:2;background:var(--surface)}
.rb-table tbody tr:hover>td{background:color-mix(in srgb,var(--text) 4%,var(--surface))}
.rb-pin2 tr>:first-child,.rb-pin2 tr>:nth-child(2),.rb-pin1 tr>:first-child{position:sticky;z-index:1;
  background:var(--surface)}
.rb-pin2 thead tr>:nth-child(-n+2),.rb-pin1 thead tr>:first-child{z-index:3}
.rb-pin2 tr>:first-child{left:0;width:44px;min-width:44px;max-width:44px}
.rb-pin2 tr>:nth-child(2),.rb-pin1 tr>:first-child{left:0;box-shadow:inset -1px 0 var(--border)}
.rb-pin2 tr>:nth-child(2){left:44px}
.rb-bar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;width:100%}
.rb-bar>*{min-width:0}
.rb-count{font-size:12.5px;color:var(--text-2);margin:8px 2px 2px}
.rb-tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(128px,1fr));padding:0;overflow:hidden}
.rb-tile{padding:12px 16px;min-width:0;border-left:1px solid var(--border);margin-left:-1px;
  border-top:1px solid var(--border);margin-top:-1px}
.rb-tile .v{font-size:21px;font-weight:650;letter-spacing:-.02em;font-variant-numeric:tabular-nums;line-height:1.3;
  white-space:nowrap}
.rb-tile .u{font-size:13px;font-weight:500;color:var(--text-2);margin-left:4px;letter-spacing:0}
.rb-tile .s{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:100%}
.rb-grid2{display:grid;grid-template-columns:minmax(260px,1fr) minmax(0,2.6fr);gap:16px;width:100%}
.rb-halves{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;width:100%}
@media (max-width:1100px){.rb-grid2,.rb-halves{grid-template-columns:minmax(0,1fr)}}
.rb-ctitle{font-weight:600;font-size:13.5px}
.rb-kv{row-gap:7px}
.rb-kv>.v{font-variant-numeric:tabular-nums}
.rb-chips{display:flex;flex-wrap:wrap;gap:4px;min-width:0}
.rb-chip{font-family:"Cascadia Mono",Consolas,monospace;font-size:11.5px;background:var(--sunken);
  border:1px solid var(--border);border-radius:5px;padding:1px 6px;max-width:100%;overflow-wrap:anywhere}
.rb-error{display:flex;gap:10px;align-items:flex-start;width:100%;border:1px solid
  color-mix(in srgb,var(--bad) 45%,var(--border));background:color-mix(in srgb,var(--bad) 8%,var(--surface));
  border-radius:8px;padding:10px 14px;color:var(--text);margin-bottom:12px}
.rb-error .q-icon{color:var(--bad)}
.rb-meter{width:100%}
.rb-meter .top{display:flex;justify-content:space-between;align-items:baseline;width:100%;gap:8px}
.rb-meter .val{font-weight:650;font-variant-numeric:tabular-nums}
.rb-track{position:relative;height:8px;border-radius:9px;background:var(--sunken);margin:8px 0 6px;
  box-shadow:inset 0 0 0 1px var(--border);width:100%}
.rb-track i{position:absolute;inset:0 auto 0 0;border-radius:9px;background:var(--good);transition:width .6s}
.rb-track i.near{background:var(--warn)}.rb-track i.over{background:var(--bad)}
.rb-track em{position:absolute;top:-4px;bottom:-4px;width:2px;background:var(--bad);opacity:.8;border-radius:1px}
.rb-meter .foot{display:flex;justify-content:space-between;font-size:11.5px;color:var(--text-3);width:100%}
.rb-log .ag-root-wrapper{border-radius:8px}
"""

# the speed table: (field, header, tooltip)
SPEED_COLUMNS = (
    ("prompt", "Prompt tokens", "The prompt's size, in the server's tokens."),
    ("n", "Requests", "Requests at this size that count (the warm-up doesn't)."),
    ("ttft", "First token p50", "Time to first token: the wait before the answer starts (median)."),
    ("ttft90", "First token p90", "Time to first token, the slowest tenth of the requests."),
    ("ttst", "Second token p50", "Time to the second token (median): the first one may come before decoding settles."),
    ("prefill", "Prefill tok/s", "Reading speed: prompt tokens per second (median)."),
    ("decode", "Decode tok/s", "Writing speed: generated tokens per second (median)."),
    ("itl", "Token gap p50", "Inter-token latency: the gap between two generated tokens (median)."),
    ("itl99", "Token gap p99", "The gap between two tokens, the slowest 1 %: stutters show here."),
    ("e2e", "Whole request p50", "From sending the request to its last token (median)."),
)


def _rows(runs):
    """(a row per run, a row per quality test of each run)."""
    return ([{**views.result_row(r), "what": r["suite"] or r["kind"]} for r in runs],
            [row for r in runs for row in views.quality_rows(r)])


def _matches(row, text):
    return not text or text.lower() in " ".join(str(v) for v in row.values() if v is not None).lower()


def _columns(columns, widths):
    """Quasar columns with each one's widest cell (`max`) and its header's tooltip (`tip`)."""
    out = []
    for column in columns:
        name = column["name"]
        thousands = {":format": "v => v == null ? '' : Number(v).toLocaleString('en-US')"} if name == "ctx" else {}
        out.append({**column, "max": widths.get(name), "tip": TIPS.get(name), **thousands})
    return out


def _dress(table):
    """The results look: one line per cell (an ellipsis, the whole text as its tooltip), headers with tooltips, the
    status as a pill and the run's number as its link."""
    table.add_slot("body-cell", CELL)
    table.add_slot("header-cell", HEAD)
    table.add_slot("body-cell-status", STATUS_PILL)
    table.add_slot("body-cell-id", RUN_LINK)


def results_page():
    ui.add_css(CSS)
    with app.store() as s:
        rows, test_rows = _rows(s.runs(limit=1000))
        labels = views.suite_labels(s)
        shown = s.setting("results_columns") or DEFAULT_COLUMNS
    data = {"rows": rows, "tests": test_rows}

    page = ui.column().classes("mb-page rb")
    with page:
        with style.header("Results", "Every run on this PC, newest first. Open one for its report, or tick 2 to 4 "
                          "runs to compare them."):
            compare_button = ui.button("Compare ticked runs", icon="compare_arrows")
        with ui.element("div").classes("mb-card rb-bar"):
            search = ui.input("search model, server, flags, error…").props("clearable").classes(
                "flex-1").style("min-width:15rem")
            with search.add_slot("prepend"):
                ui.icon("search", size="18px")
            statuses = ui.select(list(STATUS_COLOURS), label="status", multiple=True).props(
                "use-chips clearable options-dense").classes("w-48")
            suites = ui.select({w: labels.get(w, w) for w in sorted({r["what"] for r in rows})}, label="suite",
                               multiple=True).props("use-chips clearable options-dense").classes("w-48")
            machines = ui.select(sorted({r["machine"] for r in rows if r["machine"]}), label="machine", multiple=True
                                 ).props("use-chips clearable options-dense").classes("w-44")
            with_results = ui.switch("only runs with results", value=True).tooltip(
                "Hide runs that measured nothing: failed starts, cancelled and aborted runs. Running and queued runs "
                "always show.")
            columns = ui.select({f: h for f, h, _ in RESULT_COLUMNS}, label="columns", multiple=True, value=shown
                                ).props("options-dense max-values=40").classes("w-44")
            with columns.add_slot("prepend"):
                ui.icon("view_column", size="18px")
        empty = ui.label("").classes("rb-count")

        with ui.tabs().classes("w-full") as tabs:
            runs_tab, tests_tab = ui.tab("Runs"), ui.tab("Quality per test")
        with ui.tab_panels(tabs, value=runs_tab).classes("w-full bg-transparent"):
            with ui.tab_panel(runs_tab).classes("p-0 pt-2"):
                table = ui.table(columns=_columns(_table_columns(RESULT_COLUMNS), RESULT_WIDTHS), rows=[],
                                 row_key="id", selection="multiple",
                                 pagination={"rowsPerPage": 50, "sortBy": "id", "descending": True}).props(
                    "dense flat bordered").classes("w-full rb-table rb-pin2").mark("results-table")
                _dress(table)
                table.on("rowClick", lambda e: ui.navigate.to(f"/run/{e.args[1]['id']}"))
            with ui.tab_panel(tests_tab).classes("p-0 pt-2"):
                style.hint("One row per quality test of each run: the same test across models and servers, side by "
                           "side. Hover a column's name for what it counts.").classes("mb-2")
                tests_table = ui.table(columns=_columns(
                    [{"name": f, "label": h, "field": f, "align": "left", "sortable": True}
                     for f, h, _ in QUALITY_COLUMNS], {f: w + 60 for f, _, w in QUALITY_COLUMNS}),
                    rows=[], row_key="key", pagination={"rowsPerPage": 50, "sortBy": "id", "descending": True}).props(
                    "dense flat bordered").classes("w-full rb-table rb-pin1")
                _dress(tests_table)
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
        empty.text = (f"{len(keep)} of {len(data['rows'])} runs" + (f" · {hidden} runs hidden by the filters above"
                                                                    if hidden else ""))
        tests_table.rows = [{**r, "key": f"{r['id']}-{r['test']}"} for r in data["tests"] if _matches(r, text)]

    def show_count():
        columns.props(f'display-value="{len(columns.value or DEFAULT_COLUMNS)} of {len(RESULT_COLUMNS)}"')

    def set_columns():
        table.props["visible-columns"] = list(columns.value or DEFAULT_COLUMNS)
        table.update()
        show_count()
        with app.store() as s:
            s.set_setting("results_columns", list(columns.value or DEFAULT_COLUMNS))

    for control in (search, statuses, suites, machines, with_results):
        control.on_value_change(apply)
    columns.on_value_change(set_columns)
    table.props["visible-columns"] = list(shown)
    show_count()
    apply()

    async def compare_selected():
        ids = sorted(row["id"] for row in table.selected)
        if not 2 <= len(ids) <= 4:
            ui.notify("tick 2 to 4 runs: the oldest is the reference run (the Compare page can change it)")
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

ENDINGS = {"failed": "The run failed", "aborted-memory": "The memory guard stopped the run",
           "cancelled": "The run was cancelled", "interrupted": "The run was interrupted"}
TIME_ROWS = (("took", "Took", "From the start to the end, the model's load included."),
             ("load", "Model load", "Until the server answered."),
             ("measuring", "Measuring", "The part that measured, after the load and the idle reading."),
             ("started", "Started", None), ("ended", "Ended", None), ("queued", "Queued", None),
             ("waited", "Waited", "Time in the queue before it started."))


def _stop_target(r):
    """How the run page stops this run: ('suite', run id), ('serve', server name) or None."""
    if r["kind"] == "suite" and r["status"] in worker.CANCELLABLE:
        return "suite", r["id"]
    for name, session in SESSIONS.by_server.items():
        if session.run_id == r["id"] and session.running:
            return "serve", name
    return None


def _num(value, digits=1, unit=""):
    if value is None:
        return None
    return f"{value:,.{digits}f}" + (f" {unit}" if unit else "")


def _tile(title, value, unit="", sub=None, tip=None):
    with ui.column().classes("rb-tile gap-0"):
        label = ui.label(title).classes("mb-small")
        if tip:
            label.tooltip(tip)
        with ui.row().classes("items-baseline gap-0 no-wrap"):
            ui.label(value).classes("v")
            if unit:
                ui.label(unit).classes("u")
        if sub:
            ui.label(sub).classes("mb-small s").tooltip(sub)


def _served(store, r):
    """A serve run (a server started by hand) stores no result: its requests' speeds from the server's log and its
    peaks from its telemetry, for the tiles."""
    if r["kind"] != "serve" or r["result"]:
        return {}
    speeds = [sp for kind in ("eval_timing", "answer") for line in store.lines(r["id"], kind=kind)
              if (sp := views.request_speed(line)) and sp[0]]
    ticks = [t for t in store.telemetry(r["id"]) if t["phase"] != "idle"]

    def peak(field):
        values = [t[field] for t in ticks if t.get(field) is not None]
        return max(values) if values else None
    vram = peak("gpu_used_mib")
    return {"requests": len(speeds), "decode": statistics.median(d for d, _ in speeds) if speeds else None,
            "ram_pct": peak("ram_pct"), "vram_gib": vram and vram / 1024, "gpu_temp": peak("gpu_temp_c")}


def _tiles(r, row, limits, served):
    """The headline numbers of a run, as stat tiles: what its suite measured first, then time and memory."""
    row = {**row, **{k: v for k, v in served.items() if k in ("ram_pct", "vram_gib", "gpu_temp")
                     and row.get(k) is None}}
    result = r["result"] or {}
    rungs = result.get("rungs") or []
    tiles = []
    if rungs:
        first = rungs[0]
        size = f"at a {first['prompt_tokens']:,.0f}-token prompt" if first.get("prompt_tokens") else "smallest prompt"
        if (v := _p(first, "decode_tps")) is not None:
            tiles.append(("Decode", _num(v), "tok/s", size, TIPS["decode_tps"]))
        if (v := _p(first, "prefill_tps", digits=0)) is not None:
            tiles.append(("Prefill", _num(v, 0), "tok/s", size, TIPS["prefill_tps"]))
        if (v := _p(first, "ttft_ms", digits=0)) is not None:
            tiles.append(("First token", _num(v / 1000, 2), "s", size, "Time to first token (median)."))
    if row["quality"] is not None and result.get("n"):
        passed = sum(t.get("passed") or 0 for t in result.get("tests") or [])
        tiles.append(("Quality score", f"{100 * row['quality']:.1f}", "%",
                      f"{passed:,} of {result['n']:,} samples passed" if passed else f"over {result['n']:,} samples",
                      TIPS["quality"]))
    if served.get("requests"):
        tiles.append(("Decode median", _num(served["decode"]), "tok/s", f"of {served['requests']:,} logged requests",
                      TIPS["decode_tps"]))
    if r["status"] not in LIVE and row["took_s"] is not None:
        tiles.append(("Took", views.duration(row["took_s"]), "",
                      row["load_s"] is not None and f"model load {views.duration(row['load_s'])}", TIPS["took_s"]))
    if row["ram_pct"] is not None:
        tiles.append(("RAM peak", _num(row["ram_pct"]), "%", f"abort limit {limits[0]} %", TIPS["ram_pct"]))
    if row["vram_gib"] is not None:
        tiles.append(("VRAM peak", _num(row["vram_gib"]), "GiB",
                      "spilled into system memory" if row["spill"] == "yes" else None, TIPS["vram_gib"]))
    if row["gpu_temp"] is not None:
        tiles.append(("GPU peak", _num(row["gpu_temp"], 0), "°C", None, TIPS["gpu_temp"]))
    if not tiles:
        return
    with ui.element("div").classes("mb-card rb-tiles mb-3"):
        for title, value, unit, sub, tip in tiles:
            _tile(title, value, unit, sub or None, tip)


def _facts(rows):
    """A label / value grid; a value is text or a function that builds it; empty values are left out."""
    with ui.element("div").classes("mb-kv rb-kv"):
        for key, value, tip in rows:
            if value in (None, "", "-", []):
                continue
            label = ui.label(key).classes("k")
            if tip:
                label.tooltip(tip)
            with ui.element("div").classes("v"):
                if callable(value):
                    value()
                else:
                    ui.label(str(value))


def _chips(items, tips=None):
    with ui.element("div").classes("rb-chips"):
        for item in items:
            chip = ui.label(item).classes("rb-chip")
            if tips and tips.get(item):
                chip.tooltip(tips[item])


WARN_FLAGS = {f: "warning" for f in ("spill", "log-errors", "sample-errors", "false-claims")}


def _flag_pills(flags, colours=WARN_FLAGS):
    with ui.row().classes("gap-1 items-center"):
        for flag in flags:
            pill = ui.label(flag).classes("mb-pill " + colours.get(flag, "grey"))
            if flag in FLAG_ABOUT:
                pill.tooltip(FLAG_ABOUT[flag])


def _sampler(text):
    """'temperature 0.6, top_k 20 (profile X)' as chips and where it came from."""
    values, _, where = text.rpartition(" (") if text.endswith(")") else (text, "", "")
    with ui.column().classes("gap-1 min-w-0"):
        _chips(values.split(", ") if values not in ("greedy", "none sent") else [values])
        if where:
            ui.label(f"from {where[:-1]}").classes("mb-small")


def _setup(r, row):
    prov = r.get("provenance") or {}
    launch = (prov.get("launch") or {}).get("flags") or []
    with style.card():
        ui.label("Setup").classes("rb-ctitle")
        with ui.element("div").classes("rb-halves"):
            _facts((("Server", row["server"], None), ("Build", row["build"], TIPS["build"]),
                    ("GPU driver", row["driver"], None), ("Machine", row["machine"], TIPS["machine"])))
            _facts((("Profile", row["profile"] and (lambda: ui.link(row["profile"],
                                                                    f"/profiles/{quote(row['profile'])}")), None),
                    ("Model file", row["sha256"] and f"{row['quant'] or ''} · sha256 {row['sha256']}…".lstrip(" ·"),
                     TIPS["sha256"]),
                    ("Spill", row["spill"] and (lambda: _flag_pills([row["spill"]], {"yes": "warning"})),
                     TIPS["spill"]),
                    ("Run flags", r.get("flags") and (lambda: _flag_pills(r["flags"])),
                     "Notes the run raised about itself: hover one for what it means.")))
        _facts((("Sampler", row["sampler"] and (lambda: _sampler(row["sampler"])), TIPS["sampler"]),
                ("Launch flags", launch and (lambda: launch_flags(launch, row["launch"])), TIPS["launch"])))


def launch_flags(flags, text):
    with ui.row().classes("gap-1 items-start no-wrap w-full"):
        with ui.element("div").classes("flex-1 min-w-0"):
            _chips(views.flag_groups(flags))
        ui.button(icon="content_copy", on_click=lambda: (ui.clipboard.write(text), ui.notify("copied"))).props(
            "flat dense round size=sm").tooltip("Copy the flags as one line")


def _speed_detail(r):
    """A speed run: its numbers per prompt size as two charts and a table, and the client-against-server check."""
    result = r["result"] or {}
    rungs = result.get("rungs") or []
    if not rungs:
        return
    style.section("Speed per prompt size")
    style.hint("Each prompt size was sent a few times; the numbers are the median (p50) of those requests unless "
               "the column says otherwise. Bigger prompts show how the model slows down as the context fills.")
    sizes = [f"{rr['prompt_tokens']:,.0f}" if rr.get("prompt_tokens") else "?" for rr in rungs]
    with ui.element("div").classes("rb-halves mt-2"):
        for title, axis, values in (
                ("Writing speed by prompt size", "tok/s", [_p(rr, "decode_tps") for rr in rungs]),
                ("Wait for the first token by prompt size", "s",
                 [None if (v := _p(rr, "ttft_ms", digits=0)) is None else round(v / 1000, 2) for rr in rungs])):
            with ui.card().classes("w-full p-3 gap-0"):
                _echart({
                    "title": {"text": title, "textStyle": {"fontSize": 13, "fontWeight": 600}},
                    "animation": False, "toolbox": SAVE_PNG, "tooltip": {"trigger": "axis"},
                    "grid": {"left": 50, "right": 16, "top": 44, "bottom": 36},
                    "xAxis": {"type": "category", "name": "prompt tokens", "nameLocation": "middle", "nameGap": 24,
                              "data": sizes},
                    "yAxis": {"type": "value", "name": axis},
                    "series": [{"name": axis, "type": "bar", "barMaxWidth": 48, "data": values,
                                "itemStyle": {"borderRadius": [4, 4, 0, 0]}}],
                }).classes("w-full h-52")
    table = ui.table(columns=[{"name": f, "label": h, "field": f, "align": "right", "tip": tip}
                              for f, h, tip in SPEED_COLUMNS],
                     rows=[{"prompt": _num(rr.get("prompt_tokens"), 0), "n": rr["n"],
                            "ttft": _ms(_p(rr, "ttft_ms")), "ttft90": _ms(_p(rr, "ttft_ms", "p90")),
                            "ttst": _ms(_p(rr, "ttst_ms")), "prefill": _num(_p(rr, "prefill_tps")),
                            "decode": _num(_p(rr, "decode_tps")), "itl": _num(_p(rr, "itl_ms", digits=2), 2, "ms"),
                            "itl99": _num(_p(rr, "itl_ms", "p99", 2), 2, "ms"), "e2e": _ms(_p(rr, "e2e_ms", digits=0))}
                           for rr in rungs], row_key="prompt").props("dense flat bordered").classes("w-full mt-3")
    table.add_slot("header-cell", HEAD)
    if check := result.get("timing_check"):
        with style.card().classes("mt-3"):
            ui.label("Timing check: the app's own clock against the server's").classes("rb-ctitle")
            style.hint("The app times every request itself and also reads the server's own timing from its log. "
                       "Close numbers (a few %) mean both can be trusted.")
            with ui.element("div").classes("mb-kv rb-kv"):
                for metric, c in check.items():
                    ui.label({"prefill_tps": "Prefill tok/s", "decode_tps": "Decode tok/s"}.get(metric, metric)
                             ).classes("k")
                    with ui.row().classes("v items-center gap-3"):
                        ui.label(f"client {c['client']} · server {c['server']}")
                        ui.label(f"{c['diff_pct']:+} %").classes(
                            "mb-pill " + ("positive" if abs(c["diff_pct"]) <= 5 else "warning"))


def _ms(value):
    """Milliseconds as ms below a second, else seconds."""
    if value is None:
        return None
    return f"{value:,.0f} ms" if value < 1000 else f"{value / 1000:,.2f} s"


def run_page(run_id: str):
    ui.add_css(CSS)
    run_id = int(run_id)
    with app.store() as s:
        first = s.run(run_id)
        if first is None:
            with ui.column().classes("mb-page"):
                style.header("Run not found")
                style.empty("search_off", f"No run {run_id}.")
            return
        limits = (s.setting("ram_limit_pct", 85), s.setting("commit_limit_pct", 90))
        kind = (s.suite(first["suite"]) or {}).get("kind") if first["suite"] else None
    speed_suite = kind == "speed"
    state = {"tick": -1, "line": -1, "sample": 0, "status": first["status"],
             "sessions": (first["progress"] or {}).get("done")}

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

    page = ui.column().classes("mb-page rb")

    @ui.refreshable
    def header():
        with app.store() as s:
            r = s.runs(ids=[run_id])[0]
            served = _served(s, r)
        row = views.result_row(r)
        what = r["suite"] and f"{r['suite']} suite" or r["kind"]
        ctx = f"ctx {row['ctx']:,}" if row["ctx"] else None
        where = (f"{row['model'] or '-'}{' ' + row['quant'] if row['quant'] else ''} on {row['server'] or '-'}"
                 f"{' (' + row['backend'] + ')' if row['backend'] else ''}")
        with ui.element("div").classes("mb-ph"):
            with ui.column().classes("gap-0 min-w-0"):
                with ui.row().classes("items-center gap-3 no-wrap"):
                    ui.label(f"Run {run_id}").classes("mb-h1")
                    ui.label(r["status"]).classes("mb-pill " + STATUS_COLOURS.get(r["status"], "grey"))
                ui.label(" · ".join(x for x in (what, where, ctx) if x)).classes("sub")
            with ui.element("div").classes("mb-actions"):
                if _stop_target(r):
                    ui.button("Cancel run" if r["status"] == "queued" else "Stop run", icon="stop",
                              on_click=stop_run).props("color=negative unelevated").mark("stop-run")
                ui.button("JSON", icon="download", on_click=lambda: _export_run(
                    compare.run_json, run_id, f"modelbench-run-{run_id}.json"), color=None).props(
                    "outline dense").classes("px-2").tooltip("Download the run: its settings, results and samples")
                ui.button("CSV", icon="download", on_click=lambda: _export_run(
                    compare.run_csv, run_id, f"modelbench-run-{run_id}.csv"), color=None).props(
                    "outline dense").classes("px-2").tooltip("Download the run's numbers as a spreadsheet")
                ui.button("Bundle", icon="folder_zip", on_click=lambda: _write_bundle(bundle.bundle_run, run_id),
                          color=None).props("outline dense").classes("px-2").tooltip(
                    "Write an analysis folder (the run, its log and telemetry) to disk").mark("bundle-run")
                if r["experiment_id"]:
                    ui.button("Bundle experiment", icon="folder_zip", on_click=lambda: _write_bundle(
                        bundle.bundle_experiment, r["experiment_id"]), color=None).props("outline dense").classes(
                        "px-2").mark("bundle-experiment")
        if note := views.ctx_note(r):
            style.hint(note).classes("mb-2")
        if r["error"]:
            with ui.element("div").classes("rb-error"):
                ui.icon("error_outline", size="20px")
                with ui.column().classes("gap-0 min-w-0"):
                    ui.label(ENDINGS.get(r["status"], f"The run ended {r['status']}")).classes(
                        "font-semibold")
                    ui.label(r["error"]).classes("text-[13px] break-words")
        _tiles(r, row, limits, served)

    @ui.refreshable
    def body():
        with app.store() as s:
            r = s.runs(ids=[run_id])[0]
        row = views.result_row(r)
        with ui.element("div").classes("rb-grid2"):
            with style.card():
                ui.label("Time").classes("rb-ctitle")
                timing_grid()
            _setup(r, row)
        _speed_detail(r)
        _quality_detail(r)

    @ui.refreshable
    def timing_grid():
        with app.store() as s:
            r = s.run(run_id)
        times = views.run_times(r)
        with ui.element("div").classes("mb-kv rb-kv"):
            for key, label, tip in TIME_ROWS:
                if times[key] not in ("-", ""):
                    k = ui.label(label).classes("k")
                    if tip:
                        k.tooltip(tip)
                    ui.label(times[key]).classes("v" + (" font-semibold" if key == "took" else "")).mark(
                        f"time-{key}")

    with page:
        header()
        progress_card = ui.card().classes("w-full p-3 gap-2 mb-3")
        with progress_card:
            progress_label = ui.label("").classes("text-[13px]").mark("progress-text")
            progress_bar = ui.linear_progress(0, show_value=False, size="8px").props("rounded")
        body()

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

    @ui.refreshable
    def sessions_part():
        with app.store() as s:
            r, rows = s.run(run_id), s.sessions(run_id)
        _sessions_detail(r, rows)

    with page:
        if kind == "sessions":
            sessions_part()

        style.section("Memory against the abort limits")
        style.hint("The app stops a run whose RAM or commit charge (RAM and page file) reaches its limit, before "
                   "the PC runs out of memory. The red mark is the limit; the bar is the latest reading.")
        meters = {}
        with ui.element("div").classes("rb-halves mt-2"):
            for key, title, limit in (("ram", "RAM", limits[0]), ("commit", "Commit charge", limits[1])):
                with ui.card().classes("w-full p-3 gap-0"), ui.column().classes("rb-meter gap-0"):
                    with ui.element("div").classes("top"):
                        ui.label(title).classes("font-medium")
                        value = ui.label("-").classes("val")
                    with ui.element("div").classes("rb-track"):
                        fill = ui.element("i").style("width:0%")
                        ui.element("em").style(f"left:{min(limit, 100)}%")
                    with ui.element("div").classes("foot"):
                        note = ui.label("no reading")
                        ui.label(f"limit {limit} %")
                meters[key] = (value, fill, note)

        style.section("Telemetry")
        style.hint("The machine while the run lasted, about one reading a second (x: seconds since the start). Beside "
                   "each title: the latest value while it runs, then the peak (the median for the speeds).")
        no_telemetry = ui.element("div").classes("mb-card")
        with no_telemetry:
            style.empty("sensors_off", "No telemetry stored for this run.")
        no_telemetry.visible = False
        chart_grid = ui.element("div").classes("rb-halves mt-2")
        with chart_grid:
            marks = ((("RAM and commit limit", limits[0]),) if limits[0] == limits[1] else
                     (("RAM limit", limits[0]), ("commit limit", limits[1])))  # one label where the lines coincide
            charts = {name: LiveChart(title, [(n, unit) for n, unit, _ in series], y_name,
                                      marks if name == "memory" else ())
                      for name, (title, y_name, series) in RUN_CHARTS.items()}
            source = "each request, as the client timed it" if speed_suite else "each request, as the server logged it"
            with ui.column().classes("w-full gap-0") as decode_box:
                decode = LiveChart(f"Decode tok/s: {source}", [("decode", "tok/s")], "tok/s", points=True,
                                   summary="median")
            with ui.column().classes("w-full gap-0") as prefill_box:
                prefill = LiveChart(f"Prefill tok/s: {source}", [("prefill", "tok/s")], "tok/s", points=True,
                                    summary="median")
        hint = style.hint(HWINFO_HINT).classes("mt-2")

        with style.section("Server log"):
            follow = ui.checkbox("follow", value=first["status"] in LIVE).props("dense").classes(
                "text-[13px] normal-case").tooltip("Keep the newest line in view")
        style.hint("Every line the server printed, with the kind and fields the app parsed from it.")
        log_filter = ui.input("filter: raw lines and parsed fields").props("clearable").classes(
            "w-96 max-w-full mt-2 mb-2")
        with log_filter.add_slot("prepend"):
            ui.icon("filter_list", size="18px")
        no_log = ui.element("div").classes("mb-card")
        with no_log:
            style.empty("notes", "No log lines stored for this run.")
        no_log.visible = False
        log_grid = ui.aggrid({
            "columnDefs": [{"field": "t_rel", "headerName": "s", "width": 90,
                            "headerTooltip": "seconds since the server started"},
                           {"field": "stream", "headerName": "stream", "width": 80},
                           {"field": "kind", "headerName": "kind", "width": 120,
                            "headerTooltip": "what the app recognised the line as"},
                           {"field": "text", "headerName": "line", "flex": 3, "tooltipField": "text",
                            "cellStyle": {"fontFamily": "monospace"}},
                           {"field": "fields", "headerName": "parsed", "flex": 1, "tooltipField": "fields"}],
            "rowData": [], "tooltipShowDelay": 400,
        }).classes("w-full rb-log").style("height: 50vh")
    log_filter.on_value_change(lambda e: log_grid.run_grid_method("setGridOption", "quickFilterText", e.value or ""))

    def show_memory(ticks):
        status = views.memory_status(ticks[-1], *limits)
        for key, m in status.items():
            value, fill, note = meters[key]
            value.text = "-" if m["pct"] is None else f"{m['pct']} %"
            fill.style(f"width:{min(m['pct'] or 0, 100):.1f}%")
            fill.classes(replace={"ok": "", "near": "near", "over": "over"}[m["level"]])
            words = {"ok": "under the limit", "near": "near the limit", "over": "over the limit"}[m["level"]]
            note.text = (f"{m['gib']} of {m['limit_gib']} GiB · {words}" if key == "commit" and m.get("gib") is not None
                         else words)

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
            measured = [t for t in ticks if t["phase"] != "idle"]
            for name, (_, _, series) in RUN_CHARTS.items():
                for i, (_, _, field) in enumerate(series):
                    charts[name].extend(i, [[round(t["t"] - started, 2), round(t[field], 1)] for t in measured
                                            if t.get(field) is not None])
            hint.visible = not charts["temp"].chart.options["series"][1]["data"]  # no CPU temperature yet
            show_memory(ticks)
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
        ended = r["status"] not in LIVE
        no_telemetry.visible = chart_grid_empty = ended and state["tick"] == -1
        chart_grid.visible = not chart_grid_empty
        if chart_grid_empty:
            hint.visible = False
        for box, chart in ((decode_box, decode), (prefill_box, prefill)):  # a log the app can't read: no speeds
            box.visible = not (ended and not chart.chart.options["series"][0]["data"])
        no_log.visible = ended and state["line"] == -1
        log_grid.visible = not no_log.visible
        done = (r["progress"] or {}).get("done")  # a sessions run counts a session once it is stored
        if kind == "sessions" and (done != state["sessions"] or r["status"] != state["status"]):
            state["sessions"] = done
            sessions_part.refresh()
        if r["status"] != state["status"]:
            state["status"] = r["status"]
            header.refresh()
            body.refresh()
        if ended:
            timer.active = False

    timer = ui.timer(REFRESH, poll, immediate=True)


def _quality_detail(r):
    """A quality run's tests, and a button per .eval log that opens it in inspect view."""
    result = r["result"] or {}
    tests = views.quality_rows(r)
    if tests:
        style.section("Quality per test")
        style.hint(f"Quality: score {result.get('score')} over {result.get('n')} samples. Each test is a set of "
                   "samples from a public benchmark, each passed or failed by a strict checker; the score is the "
                   "share passed. Hover a column's name for what it counts.")
        shown = ("test", "n", "score", "passed", "interval", "base", "pass_1", "pass_2", "tool_errors", "errors",
                 "loop_rate", "text_loop_rate", "turns", "ends", "output_tokens", "time_s")
        table = ui.table(columns=[{"name": f, "label": h, "field": f, "align": "left", "tip": TIPS.get(f),
                                   "max": 260 if f == "ends" else None}
                                  for f, h, _ in QUALITY_COLUMNS if f in shown], rows=tests).props(
            "dense flat bordered").classes("w-full mt-2")
        table.add_slot("header-cell", HEAD)
        table.add_slot("body-cell", CELL)
    if result.get("depth_grid"):
        style.section("Recall by depth and length")
        style.hint(DEPTH_ABOUT)
        with ui.card().classes("w-full max-w-[44rem] p-3 mt-2"):
            _depth_heatmap("", result["depth_grid"]).classes("w-full")
    logs = result.get("logs") or []
    if logs:
        with style.card().classes("mt-3 gap-2"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("travel_explore", size="18px").classes("text-[var(--text-3)]")
                ui.label("Inspect every sample").classes("rb-ctitle")
            style.hint("inspect view (conversation, tool calls and score per sample) opens in a new tab, one log per "
                       "test.")
            names = (r["config"] or {}).get("tests") or []
            with ui.row().classes("gap-2"):
                for i, log in enumerate(logs):
                    ui.button(names[i] if i < len(names) else log, icon="open_in_new",
                              on_click=lambda log=log: _open_inspect(log), color=None).props(
                        "outline dense").classes("px-2 text-[12.5px]").mark(f"inspect-{i}")


CALL_COLUMNS = ("turn", "name", "arguments", "result", "error")


def _sessions_detail(r, rows):
    """A sessions run: its summary, the progress curve, a timeline row per session, each session opened up (its diff,
    tool calls and failing hidden tests) and the workspace's folder."""
    summary = views.session_summary(r, rows)
    style.section("Sessions")
    style.hint("The model works on a project over several sessions, each starting fresh from the handoff the one "
               "before left; hidden tests check which tickets really work after each.")
    with style.card().classes("mt-2 gap-2"):
        ui.label(summary["text"]).classes("font-medium").mark("sessions-summary")
        ui.label(f"workflow: {summary['workflow_text']}").classes("mb-small").mark("sessions-workflow")
        for leak in summary["leaks"]:
            with ui.row().classes("items-center gap-2 no-wrap"):
                ui.icon("warning", size="16px").classes("text-warning")
                ui.label(f"Oracle feedback: {leak}").classes("text-[13px] text-warning").mark("sessions-leak")
        if old := (r.get("config") or {}).get("continue_from"):  # queued, it has no result yet
            ui.link(f"continues run {old} after its last stored session", f"/run/{old}").classes(
                "text-[13px]").mark("sessions-continues")
        if summary["workspace"]:
            with ui.row().classes("items-center gap-2 no-wrap w-full"):
                ui.label("workspace" + (" (as the last session left it)" if r["status"] not in LIVE else "") + ":"
                         ).classes("mb-small whitespace-nowrap")
                ui.label(summary["workspace"]).classes("mb-mono select-all break-all min-w-0").mark(
                    "sessions-workspace")
                ui.button(icon="content_copy", on_click=lambda: (ui.clipboard.write(summary["workspace"]),
                                                                ui.notify("copied"))).props("flat dense round size=sm")
        if r["status"] in worker.CONTINUABLE and rows:
            def carry_on():
                try:
                    with app.store() as s:
                        new = worker.continue_run(s, r["id"])
                except RunError as exc:
                    _notify_error(exc)
                    return
                ui.notify(f"queued run {new}: this run from after its session {rows[-1]['seq']}")
                ui.navigate.to(f"/run/{new}")
            ui.button(f"Continue from session {rows[-1]['seq']}", icon="play_arrow", on_click=carry_on,
                      color=None).props("outline dense").classes("px-2 self-start").mark("sessions-continue")
    if curve := summary["chart"]:
        with ui.card().classes("w-full p-3 mt-3"):
            _echart({
                "title": {"text": "Hidden tests passing after each session",
                          "textStyle": {"fontSize": 13, "fontWeight": 600}},
                "animation": False, "tooltip": {"trigger": "axis"}, "toolbox": SAVE_PNG,
                "grid": {"left": 55, "right": 20, "top": 45, "bottom": 40},
                "xAxis": {"type": "category", "name": "session", "data": [str(i + 1) for i in range(len(curve))]},
                "yAxis": {"type": "value", "name": "%", "min": 0, "max": 100},
                "series": [{"name": "tests passing", "type": "line", "data": [round(100 * v, 1) for v in curve]}],
            }).classes("w-full h-64").mark("sessions-curve")
    if not rows:
        style.empty("hourglass_empty", "No session stored yet.")
        return
    table = ui.table(columns=[{"name": f, "label": h, "field": f, "align": "left",
                               "max": 220 if f in ("flags", "harness", "claimed", "new", "regressed") else None}
                              for f, h in views.SESSION_COLUMNS],
                     rows=views.session_rows(r, rows), row_key="seq").props("dense flat bordered").classes(
        "w-full mt-3").mark("sessions-table")
    table.add_slot("body-cell", CELL)
    for s in rows:
        detail = views.session_detail(s)
        with ui.expansion(f"Session {s['seq']}: its diff, tool calls and failing tests").classes("w-full mt-2").mark(
                f"session-{s['seq']}"):
            if detail["error"]:
                ui.label(detail["error"]).classes("text-sm text-negative")
            ui.label(f"diff against the session before (git bundle {detail['bundle']} in the run's folder)").classes(
                "mb-small")
            ui.label(detail["diff"] or "(no change)").classes(
                "mb-cmd whitespace-pre overflow-auto max-h-96 w-full").style("word-break:normal").mark(
                f"session-{s['seq']}-diff")
            if detail["calls"]:
                ui.table(columns=[{"name": c, "label": c, "field": c, "align": "left"} for c in CALL_COLUMNS],
                         rows=[{**c, "key": i} for i, c in enumerate(detail["calls"])], row_key="key").props(
                    "dense flat bordered wrap-cells").classes("w-full")
            if detail["reach"]:
                ui.label("Lines it added that may reach outside the project (the hidden tests or the reference): "
                         "read them before trusting this run's score").classes("text-sm text-negative")
                ui.label("\n".join(detail["reach"])).classes(
                    "mb-cmd whitespace-pre overflow-auto max-h-48 w-full").mark(f"session-{s['seq']}-reach")
            for ticket, output in detail["failing"]:
                ui.label(f"{ticket} fails:").classes("text-sm font-medium")
                ui.label(output or "(no output)").classes("mb-cmd whitespace-pre overflow-auto max-h-48 w-full")
            if detail["answer"]:
                ui.label(f"last answer: {detail['answer']}").classes("text-sm")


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


async def _write_bundle(make, ident):
    """Write an analysis bundle (bundle.bundle_run or bundle_experiment) off the UI thread, and say where it is."""
    def write():
        with app.store() as s:  # a connection belongs to its thread: open it where it is used
            return make(s, ident)

    try:
        folder = await run.io_bound(write)
    except OSError as exc:
        ui.notify(f"no bundle written: {exc}", type="negative")
        return
    ui.notify(f"bundle written to {folder}")


def _export_run(export, run_id, filename):
    """Hand the viewer a run's export (compare.run_json or run_csv) as a file to save."""
    with app.store() as s:
        ui.download.content(export(s, run_id), filename)
