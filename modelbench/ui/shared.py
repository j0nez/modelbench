"""What every page uses: the server sessions, the charts in the theme's colours, the status badge, table columns,
number formatting, chart helpers, and the pieces two page groups share."""

import statistics
import threading

from nicegui import run, ui

from .. import app, config, procs, profiles, request, sweeps, views
from ..procs import Busy
from ..quality import datasets as quality_tests
from ..runs import ADAPTERS, RunError, Session
from . import theme

REFRESH = 1.0  # seconds between two looks at a running run
LIVE = ("queued", "running")
LEVEL_COLOURS = {"ok": "positive", "near": "warning", "over": "negative"}
VERDICT_COLOURS = {"better": "positive", "worse": "negative"}
SELECTION_COLUMN = "ag-Grid-SelectionColumn"  # AG Grid's own tick-box column
SAVE_PNG = {"top": 18, "right": 0, "feature": {"saveAsImage": {"title": "PNG", "pixelRatio": 2}}}  # ECharts' own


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



class Sessions:
    """The servers the owner started from the Servers page, by server name; the queue waits while one is up."""

    def __init__(self):
        self._lock = threading.Lock()
        self.by_server = {}

    def any_running(self):
        with self._lock:
            return any(s.running for s in self.by_server.values())

    def start(self, server_name, model_name, ctx=None, flags=(), system_prompt=None, profile=None):
        """Start and wait until ready (on a thread: it may take minutes); Busy or the start's error otherwise."""
        session = Session(config.db_path(), server_name, model_name, ctx=ctx, flags=flags, system_prompt=system_prompt,
                          profile=profile)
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

    def of_profile(self, name):
        """The session started from the profile `name`, or None."""
        return next((s for s in list(self.by_server.values()) if s.profile == name), None)


SESSIONS = Sessions()


def _notify_error(exc):
    ui.notify(str(exc), type="negative", multi_line=True, close_button=True, timeout=0)


def launch_args(store, server_name, model_name, profile_name=None):
    """(server, model, ctx, flags, system prompt) a start uses: a named profile's own values, else the server's
    own flags and no ctx (the start takes the model's). ValueError when the profile is gone or the choice is
    incomplete."""
    if profile_name:
        p = store.profile(profile_name)
        if p is None:
            raise ValueError(f"no profile named {profile_name}")
        return p["server"], p["model"], p["ctx"], profiles.flags(p), (p["system_prompt"] or "").strip()
    if not server_name or not model_name:
        raise ValueError("choose a model and a server first")
    return server_name, model_name, None, [], ""


async def start_server(server_name, model_name, profile_name=None):
    """Start a server from a page (Home's quick start, the sidebar, Ctrl K), with or without a profile: notices of how
    it went; refused (Busy) as every start is while another model server runs or the port is taken."""
    client = ui.context.client
    try:
        with app.store() as s:
            server_name, model_name, ctx, flags, system_prompt = launch_args(s, server_name, model_name, profile_name)
    except ValueError as exc:
        _notify_error(exc)
        return
    ui.notify(f"starting {model_name} on {server_name}…")
    try:
        await run.io_bound(SESSIONS.start, server_name, model_name, ctx, flags, system_prompt, profile_name)
    except Busy as exc:
        with client:
            _notify_error(f"Not started: {exc}")
    except Exception as exc:
        with client:
            _notify_error(f"{server_name} did not come up: {exc}")
    else:
        with client:
            ui.notify(f"{model_name} is ready on {server_name}", type="positive")


async def stop_server(server_name):
    await run.io_bound(SESSIONS.stop, server_name)


def command_line(server_name, model_name, profile_name=None):
    """The command a start runs, as one line (nothing started), or why it can't start; a profile's system prompt
    adds its chat-template flags at the start."""
    try:
        with app.store() as s:
            server_name, model_name, ctx, flags, prompt = launch_args(s, server_name, model_name, profile_name)
        argv = Session(config.db_path(), server_name, model_name, ctx=ctx, flags=flags, watch=False).command()
    except (ValueError, RunError) as exc:
        return str(exc)
    return views.flags_text(argv) + ("  + --jinja --chat-template-file (the profile's system prompt)" if prompt else "")


def start_dialog(after=None):
    """The page's "Start a server" dialog (model, its profiles, server), built once; returns `open(model_name)`,
    which opens it with that model chosen. `after` runs once a start ended, however it went."""
    with ui.dialog() as dialog, ui.card().classes("w-[30rem] max-w-full"):
        @ui.refreshable
        def form(model_name=None):
            with app.store() as s:
                models = [m["name"] for m in s.models()]
                servers = [srv["name"] for srv in s.servers() if srv["kind"] in ADAPTERS and srv["port"]]
                saved = {p["name"]: p for p in s.profiles()}
            ui.label("Start a server").classes("text-lg")
            model = ui.select(models, label="model", value=model_name if model_name in models else None,
                              with_input=True).classes("w-full").mark("start-model")
            mine = {"": "none: the server's own flags", **{n: f"{n} · {p['model']}" for n, p in saved.items()
                                                           if model_name in (None, p["model"])}}
            profile = ui.select(mine, label="profile", value="").classes("w-full").mark("start-profile")
            server = ui.select(servers, label="server", value=servers[0] if servers else None).classes("w-full").mark(
                "start-server")

            def fill(e):
                if e.value in saved:
                    model.value, server.value = saved[e.value]["model"], saved[e.value]["server"]
            profile.on_value_change(fill)

            async def go():
                dialog.close()
                await start_server(server.value, model.value, profile.value or None)
                if after:
                    after()

            with ui.row().classes("w-full justify-end"):
                ui.button("Cancel", on_click=dialog.close).props("flat")
                ui.button("Start", icon="play_arrow", on_click=go).mark("start-go")
        form()

    async def open_(model_name=None):
        await form.refresh(model_name)
        dialog.open()
    return open_


def models_layout(store=None):
    """'one' (Models & servers, one page with two tabs) or 'two' (a Models page and a Servers page)."""
    if store is None:
        with app.store() as s:
            return models_layout(s)
    return "two" if store.setting("models_layout", "one") == "two" else "one"


def _server_state(session):
    """A started server's state: loading, ready, or stopped (the memory guard stopped it, or it exited)."""
    return "loading" if session.loading else "ready" if session.running else "stopped"


def _other_servers():
    """(name, pid) of the model servers running that this app didn't start (the brain's, an owner's): hands off."""
    ours = {s.pid for s in SESSIONS.by_server.values() if s.pid}
    return [(n, pid) for n, pid in procs.running_model_servers() if pid not in ours]


def _echart(options):
    """An ECharts chart in the page's colours (its series colours come from the theme, in order)."""
    return ui.echart(options, theme=theme.chart_theme(theme.current()))


def _series():
    """The chart series colours of this page's scheme, slot 1 first (the dataviz reference palette)."""
    return theme.series(theme.current())


# one run: live while it runs, stored afterwards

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
        colours = _series()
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
                                                     f"background:{colours[i]}")
                            ui.label(name).classes("text-xs text-gray-600")
                        self.values.append(ui.label("-").classes("text-lg font-mono leading-tight").mark(
                            f"live-{title}-{name}"))
            options = {
                "animation": False, "toolbox": {**SAVE_PNG, "top": 0},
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

    def replace(self, i, points):
        """Series `i` becomes `points`, its readout their last value."""
        self.chart.options["series"][i]["data"] = points
        self.values[i].text = _fmt(points[-1][1], self.series[i][1]) if points else "-"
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


HWINFO_HINT = ("CPU temperature, power and clock come from HWiNFO's CSV log (HWiNFO → Sensors → Logging start, to "
               "a file the hwinfo_pattern setting matches): none while it doesn't log.")


def _progress_text(p):
    count = f"{p['done']} of {p['total']} {p['unit']}" if p["total"] else ""
    eta = f"about {views.duration(p['eta_s'])} left" if p["eta_s"] is not None else ""
    return " · ".join(x for x in (p["phase"], count, p["current"] and f"on {p['current']}", eta) if x)


# comparing runs

MAX_OTHERS = 3


def _num(value, digits=1):
    return None if value is None else round(value, digits)


def _overlay(title, x_name, y_name, series):
    """Several runs' lines over time on one set of axes, with its own PNG save."""
    return _echart({
        "title": {"text": title, "textStyle": {"fontSize": 13}}, "animation": False, "tooltip": {"trigger": "axis"},
        "legend": {"type": "scroll", "bottom": 0}, "toolbox": SAVE_PNG,
        "grid": {"left": 60, "right": 30, "top": 45, "bottom": 60},
        "xAxis": {"type": "value", "name": x_name}, "yAxis": {"type": "value", "name": y_name, "scale": True},
        "series": series,
    }).classes("w-full h-72")


def _line(name, data, axis=0, dashed=False, points=True):
    return {"name": name, "type": "line", "showSymbol": points, "data": data, "yAxisIndex": axis,
            **({"lineStyle": {"type": "dashed"}} if dashed else {})}


def _section(title, explanation):
    """A section heading with what it measures in plain words."""
    ui.label(title).classes("text-xl font-medium mt-8")
    ui.label(explanation).classes("text-sm text-gray-500 max-w-[60rem]")


# a summary verdict -> (Quasar colour, what the badge says)
SUMMARY_BADGES = {"better": ("positive", "better"), "worse": ("negative", "worse"),
                  "no difference": ("grey-6", "no difference"), "same": ("grey-6", "about the same"),
                  "too few pairs": ("grey-6", "can't tell"), "mixed": ("warning", "mixed"),
                  "partly better": ("positive", "partly better"), "partly worse": ("negative", "partly worse")}
# score -> a cell's tint: red at 0, amber at 0.5, green at 1, translucent so it reads in light and dark mode
SCORE_TINTS = ((0.0, (214, 64, 69)), (0.5, (237, 161, 0)), (1.0, (27, 175, 122)))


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


def _test_list(tests):
    """Each quality test's plain title, name and what it checks."""
    with ui.grid(columns="minmax(14rem, auto) 1fr").classes("gap-x-4 gap-y-1 mt-2"):
        for test in tests:
            title, about = quality_tests.about(test)
            with ui.column().classes("gap-0"):
                ui.label(title).classes("text-sm font-medium")
                ui.label(test).classes("text-xs text-gray-500 font-mono")
            ui.label(about).classes("text-sm")


def _int(value):
    return None if value in (None, "") else int(value)


def _sampler_inputs(name, sampler, title="sampler, the same on every server"):
    if title:
        ui.label(title).classes("text-sm mt-2")
    with ui.row().classes("gap-4"):
        return {key: ui.input(key, value=str(sampler.get(key, ""))).classes("w-36").mark(f"{name}-{key}")
                for key in request.SAMPLER}


def _sampler_values(knobs):
    return {k: _number(k, w.value) for k, w in knobs.items() if str(w.value).strip()}


THINKING = {"on": "on (the model's default)", "off": "off (answer straight away)"}


def _number(key, text):
    text = str(text).strip()
    if key == "seed":
        return int(text)
    value = float(text)
    return int(value) if value.is_integer() and "." not in text else value


# sweeps

SWEEP_ABOUT = ("A sweep runs one setting of a profile over several values, each with the chosen suites, to find the "
               "best value. One setting at a time on purpose: two at once multiply the runs and hide which one "
               "helped. Runs queue value by value, in the order typed.")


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
    with ui.element("div").classes("mb-sec"):
        ui.label("Sweep: one setting over several values")
    with ui.column().classes("mb-card gap-3"):
        ui.label(SWEEP_ABOUT).classes("mb-hint")
        with ui.row().classes("items-start gap-3 w-full"):
            base = ui.select(list(bases), label="base profile", value=next(iter(bases), None)).classes(
                "w-56").mark("sweep-profile")
            setting = ui.select({}, label="setting").classes("w-56").mark("sweep-setting")
            values = ui.input("values, in order (comma-separated)").classes("w-64").mark("sweep-values")
            picked = ui.select(suites, label="suites", multiple=True, value=[]).props("use-chips").classes(
                "min-w-[16rem] flex-grow").mark("sweep-suites")
        bench = ui.label().classes("mb-small mb-mono")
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

        with ui.row().classes("w-full justify-end"):
            ui.button("Queue the sweep", icon="playlist_add", on_click=add).props("unelevated no-caps").mark(
                "sweep-add")

    @ui.refreshable
    def sweep_list():
        with app.store() as s:
            listed = s.sweeps()
        with ui.element("div").classes("mb-sec"):
            ui.label("Sweeps so far")
        with ui.column().classes("mb-card gap-2"):
            if not listed:
                with ui.element("div").classes("mb-empty"):
                    ui.icon("linear_scale", size="18px")
                    ui.label("No sweep yet: queue one above.")
            for sweep in listed:
                with ui.row().classes("items-center gap-2 no-wrap w-full"):
                    ui.icon("linear_scale", size="16px").classes("text-[var(--text-3)]")
                    ui.link(_sweep_title(sweep), f"/sweep/{sweep['id']}")
    sweep_list()
