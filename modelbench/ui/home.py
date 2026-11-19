"""Home: what the PC is doing. Widgets, each from the store or live telemetry: key numbers, quick start, the servers
the app started (and those it didn't, hands off), the machine, the queue, best decode per model, recent runs and a
Brain slot. "Customize" shows, hides and reorders them; the order and the machine card's view live in the settings
table. A timer updates the live values in place; a widget rebuilds only when what it lists changes."""

import time

from nicegui import ui

from .. import app, overview, views
from ..runs import ADAPTERS
from . import system
from .shared import (
    SESSIONS,
    STATUS_COLOURS,
    _echart,
    _other_servers,
    _progress_text,
    _server_state,
    command_line,
    start_server,
    stop_server,
)

# id -> (title, columns of 12)
WIDGETS = {"kpis": ("Key numbers", 12), "quickstart": ("Quick start", 12), "running": ("Running", 7),
           "machine": ("Machine", 5), "queue": ("Queue", 5), "speed": ("Speed by model", 7),
           "recent": ("Recent runs", 7), "brain": ("Brain", 5)}
MACHINE_VIEWS = {"bars": "Bars", "rings": "Rings", "graph": "Graph"}
GRAPH = (("RAM", "ram"), ("VRAM", "vram"), ("Commit", "commit"), ("GPU load", "gpu"))
LIVE_EVERY = 2.0  # seconds between two updates of the live values
WEEK_S = 7 * 24 * 3600
RESERVE_MIB = 1024  # the card's room a model needs beyond its file: KV cache, compute buffers
RECENT = 6
SPARK = 30  # requests the speed sparkline shows

CSS = """
.mb-home{width:100%;padding:12px 16px 48px}
.mb-ph{display:flex;align-items:flex-end;gap:10px;margin-bottom:6px;flex-wrap:wrap}
.mb-ph .mb-h1{font-size:22px;font-weight:650;letter-spacing:-.01em;line-height:1.25}
.mb-ph .sub{color:var(--text-2);margin-top:3px}
.mb-homegrid{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));column-gap:16px;width:100%}
.mb-homegrid>*{min-width:0;flex-wrap:nowrap}
.mb-homegrid>*>.mb-card:last-child{flex:1 1 auto}
.mb-w12{grid-column:span 12}.mb-w7{grid-column:span 7}.mb-w5{grid-column:span 5}
@media (max-width:1180px){.mb-w7,.mb-w5{grid-column:span 12}}
.mb-card{border:1px solid var(--border);background:var(--surface);border-radius:8px;padding:16px;width:100%;
  min-width:0}
.mb-sec{font-size:11.5px;font-weight:650;color:var(--text-3);text-transform:uppercase;letter-spacing:.04em;
  margin:22px 0 2px;min-height:30px;display:flex;align-items:center;gap:8px;width:100%;flex-wrap:nowrap}
.mb-sec .mb-sp{flex:1}
.mb-more{font-size:12px;color:var(--text-3);text-decoration:none;text-transform:none;letter-spacing:0;font-weight:500}
.mb-more:hover{color:var(--accent)}
.mb-kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));padding:0;margin-top:18px}
.mb-kpi{padding:14px 16px;min-width:0;border-left:1px solid var(--border);margin-left:-1px}
.mb-kpi .v{font-size:22px;font-weight:650;letter-spacing:-.02em;font-variant-numeric:tabular-nums;line-height:1.25}
.mb-kpi a{color:var(--text-3);text-decoration:none}.mb-kpi a:hover{color:var(--accent)}
.mb-kpi .sub{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.mb-small{font-size:12px;color:var(--text-3)}
.mb-lab{font-size:11px;font-weight:600;color:var(--text-3);text-transform:uppercase;letter-spacing:.04em}
.mb-qs{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(0,1fr) minmax(0,1fr) auto;gap:10px;align-items:end;
  width:100%}
@media (max-width:760px){.mb-qs{grid-template-columns:minmax(0,1fr)}}
.mb-qs>*{min-width:0}
.mb-home .q-field--outlined .q-field__control{border-radius:6px;background:var(--field)}
.mb-home .q-field--outlined .q-field__control:before{border-color:var(--border-strong)}
.mb-home .q-btn{font-weight:550;letter-spacing:0;border-radius:6px}
.mb-home .q-btn .q-icon{font-size:1.2em}
.mb-home .q-btn--outline:before{border-color:var(--border-strong)}
.mb-pill{font-size:11.5px;padding:1px 8px;border-radius:99px;font-weight:550;white-space:nowrap}
.mb-pill.positive{background:color-mix(in srgb,var(--good) 15%,transparent);color:var(--good)}
.mb-pill.warning{background:color-mix(in srgb,var(--warn) 15%,transparent);color:var(--warn)}
.mb-pill.negative{background:color-mix(in srgb,var(--bad) 15%,transparent);color:var(--bad)}
.mb-pill.grey,.mb-pill.grey-6{background:var(--sunken);color:var(--text-2)}
.mb-pill.primary{background:color-mix(in srgb,var(--accent) 15%,transparent);color:var(--accent)}
.mb-url{font-family:"Cascadia Mono",Consolas,monospace;font-size:12px;background:var(--sunken);
  border:1px solid var(--border);border-radius:6px;padding:2px 2px 2px 9px}
.mb-stats{display:grid;grid-template-columns:repeat(2,minmax(96px,auto));gap:1px;background:var(--border);
  border:1px solid var(--border);border-radius:8px;overflow:hidden;align-self:flex-start}
.mb-stats>div{background:var(--surface);padding:9px 14px}
.mb-stats .v{font-size:17px;font-weight:620;font-variant-numeric:tabular-nums}
.mb-foreign{border-top:1px solid var(--border);padding-top:10px;color:var(--text-2);font-size:12.5px}
.mb-cmd{font-family:"Cascadia Mono",Consolas,monospace;font-size:12px;background:var(--sunken);
  border:1px solid var(--border);border-radius:6px;padding:8px;white-space:pre-wrap;word-break:break-all}
.mb-empty{display:flex;align-items:center;gap:10px;color:var(--text-2);padding:6px 0}
.mb-empty .q-icon{color:var(--text-3)}
.mb-card:has(>.mb-empty:only-child){justify-content:center;align-items:center}
.mb-meter{width:100%}
.mb-meter .top{width:100%;display:flex;justify-content:space-between;align-items:baseline}
.mb-meter .val{font-weight:650;font-variant-numeric:tabular-nums}
.mb-bar{position:relative;height:6px;border-radius:9px;background:var(--sunken);margin:7px 0 5px;
  box-shadow:inset 0 0 0 1px var(--border);width:100%}
.mb-bar i{position:absolute;inset:0 auto 0 0;border-radius:9px;background:var(--accent);transition:width .6s}
.mb-bar i.over{background:var(--warn)}
.mb-bar em{position:absolute;top:-3px;bottom:-3px;width:2px;background:var(--bad);opacity:.7;border-radius:1px}
.mb-meter .foot{width:100%;display:flex;justify-content:space-between;font-size:11px;color:var(--text-3)}
.mb-hw{border-top:1px solid var(--border);padding-top:12px;color:var(--text-2);font-size:12.5px;
  font-variant-numeric:tabular-nums}
.mb-seg{padding:2px;border-radius:8px;background:var(--sunken);border:1px solid var(--border)}
.mb-seg .q-btn{min-height:24px;padding:0 10px;border-radius:6px!important;color:var(--text-2);font-size:12px}
.mb-seg .q-btn.bg-primary{background:var(--surface)!important;color:var(--text)!important;
  box-shadow:0 1px 2px #0000002a}
.mb-hbars{display:flex;flex-direction:column;gap:10px;width:100%}
.mb-hrow>*{min-width:0}.mb-hrow .nicegui-column{align-items:stretch}
.mb-hrow{display:grid;grid-template-columns:minmax(110px,190px) minmax(0,1fr);gap:12px;align-items:center}
.mb-hrow .name{font-size:12.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.mb-hrow .track{display:flex;align-items:center;gap:8px;min-width:0}
.mb-hrow .fill{height:12px;min-width:3px;background:var(--accent);border-radius:0 4px 4px 0}
.mb-hrow .n{font-size:11.5px;color:var(--text-2);font-variant-numeric:tabular-nums;white-space:nowrap}
.mb-recent{cursor:pointer;border-radius:6px;padding:5px 8px;font-size:13px}
.mb-recent+.mb-recent{border-top:1px solid var(--border)}
.mb-recent:hover{background:color-mix(in srgb,var(--text) 5%,transparent)}
.mb-recent .id{font-family:"Cascadia Mono",Consolas,monospace;font-size:12px;color:var(--text-3);width:2.8rem}
"""


# what the widgets show, from the store

def widget_order(stored):
    """[(id, shown)] in the owner's order: the stored list without ids that no longer exist, new ones appended."""
    out = [(w["id"], bool(w.get("on", True))) for w in stored or [] if isinstance(w, dict) and w.get("id") in WIDGETS]
    seen = {i for i, _ in out}
    return out + [(i, True) for i in WIDGETS if i not in seen]


def key_numbers(store, data, now=None):
    """The key numbers: runs this week (and the week before), models tested, fastest decode, best quality."""
    now = time.time() if now is None else now
    started = [r["started_at"] or 0 for r in store.runs(limit=1_000_000) if r["kind"] != "serve"]
    week = sum(t >= now - WEEK_S for t in started)
    before = sum(now - 2 * WEEK_S <= t < now - WEEK_S for t in started)
    kinds = {s["name"]: s["kind"] for s in data["suites"]}
    decode = quality = None
    for unit in data["units"]:
        for suite, cell in unit["cells"].items():
            value = overview.suite_value(cell, kinds[suite])
            if value is None:
                continue
            if kinds[suite] == "speed" and (decode is None or value > decode[0]):
                decode = (value, f"{unit['model']} · {unit['server']}", cell["run"])
            elif kinds[suite] != "speed" and (quality is None or value > quality[0]):
                quality = (value, f"{unit['model']} · {suite}", cell["run"])
    return {"week": week, "before": before, "tested": len({u["model"] for u in data["units"]}),
            "models": len(store.models()), "decode": decode, "quality": quality}


def best_decode(data):
    """[(model, decode tok/s at 4k, server)]: each model's best speed-suite decode, fastest first."""
    kinds = {s["name"]: s["kind"] for s in data["suites"]}
    best = {}
    for unit in data["units"]:
        for suite, cell in unit["cells"].items():
            value = overview.suite_value(cell, kinds[suite]) if kinds[suite] == "speed" else None
            if value is not None and value > best.get(unit["model"], (0,))[0]:
                best[unit["model"]] = (value, unit["server"])
    return sorted(((m, v, s) for m, (v, s) in best.items()), key=lambda x: -x[1])


def request_speeds(store, run_id):
    """[(decode tok/s, first-token s)] per request a started server answered, oldest first: llama-server's prompt
    and eval timing lines (the prompt's time is the wait for the first token), bmoe-server's answer line."""
    lines = sorted((line for kind in ("prompt_timing", "eval_timing", "answer")
                    for line in store.lines(run_id, kind=kind)), key=lambda line: line["seq"])
    out, ttft = [], None
    for line in lines:
        f = line["fields"] or {}
        if line["kind"] == "prompt_timing":
            ttft = f.get("ms") and f["ms"] / 1000
        elif line["kind"] == "eval_timing":
            out.append((f.get("tps"), ttft))
            ttft = None
        else:
            out.append((f.get("tps"), f.get("prefill_s")))
    return out


def fit(model, vram_total_mib):
    """(Quasar colour, words) whether the model's file fits the card with room for its cache, or None unknown."""
    if not model or not model.get("size_bytes") or not vram_total_mib:
        return None
    card = f"{vram_total_mib / 1024:.0f} GB"
    if model["size_bytes"] / 2**20 + RESERVE_MIB <= vram_total_mib:
        return "positive", f"fits {card}"
    return "warning", f"over {card}: part runs on the CPU"


def _pct(value):
    return "-" if value is None else f"{value:.0f} %"


def _amount(key, reading):
    """'10.4 of 31.9 GiB' for a memory meter from one telemetry reading, '' when it lacks the numbers."""
    pct = reading.get("ram_pct")
    used, total = {"ram": (reading.get("ram_used_mib"),
                           reading.get("ram_used_mib") and pct and reading["ram_used_mib"] * 100 / pct),
                   "vram": (reading.get("gpu_used_mib"), reading.get("gpu_total_mib")),
                   "commit": (reading.get("commit_mib"), reading.get("commit_limit_mib"))}[key]
    return f"{used / 1024:.1f} of {total / 1024:.1f} GiB" if used is not None and total else ""


def _when(t, now=None):
    seconds = (time.time() if now is None else now) - (t or 0)
    return "just now" if seconds < 60 else f"{views.duration(seconds)} ago"


def _greeting():
    hour = time.localtime().tm_hour
    return "Good morning" if hour < 12 else "Good afternoon" if hour < 18 else "Good evening"


def _sec(title, more=None, href=None):
    """A widget's heading: small capitals, optionally a quiet link on the right; returns the row for extras."""
    row = ui.element("div").classes("mb-sec")
    with row:
        ui.label(title)
        ui.element("div").classes("mb-sp")
        if more:
            ui.link(f"{more} →", href).classes("mb-more")
    return row


def _empty(icon, text):
    with ui.element("div").classes("mb-empty"):
        ui.icon(icon, size="18px")
        ui.label(text)


def home_page():
    ui.add_css(CSS)
    with app.store() as s:
        order = widget_order(s.setting("home_widgets"))
        greeting = s.setting("greeting", False)
        limits = system.meter_limits(s)
    state = {"order": order, "runs": None, "servers": None, "queue": None}
    live = {}  # the elements the timer updates, by name; each widget fills its own on build

    def save_order():
        with app.store() as s:
            s.set_setting("home_widgets", [{"id": i, "on": on} for i, on in state["order"]])

    page = ui.column().classes("mb-home gap-0")
    with page, ui.element("div").classes("mb-ph w-full"):
        with ui.column().classes("gap-0"):
            ui.label(_greeting() if greeting else "Home").classes("mb-h1")
            live["headline"] = ui.label("").classes("sub").mark("home-headline")
        ui.space()
        ui.button("Customize", icon="dashboard_customize", on_click=lambda: customize(), color=None).props(
            "flat no-caps").mark("home-customize")
        ui.button("Run a test", icon="science", on_click=lambda: ui.navigate.to("/queue"), color=None).props(
            "outline no-caps")

    # the widgets

    def kpis():
        with app.store() as s:
            k = key_numbers(s, overview.build(s))
        with ui.element("div").classes("mb-card mb-kpis"):
            for title, value, sub, run in (
                    ("Runs this week", str(k["week"]), f"{k['before']} the week before", None),
                    ("Models tested", str(k["tested"]), f"of {k['models']} models", None),
                    ("Fastest decode", f"{k['decode'][0]:.1f} tok/s" if k["decode"] else "-",
                     k["decode"][1] if k["decode"] else "no speed run yet", k["decode"] and k["decode"][2]),
                    ("Best quality", f"{100 * k['quality'][0]:.0f} %" if k["quality"] else "-",
                     k["quality"][1] if k["quality"] else "no quality run yet", k["quality"] and k["quality"][2])):
                with ui.column().classes("mb-kpi gap-0"):
                    ui.label(title).classes("mb-small")
                    ui.label(value).classes("v")
                    if run:
                        ui.link(sub, f"/run/{run}").classes("mb-small sub")
                    else:
                        ui.label(sub).classes("mb-small sub")

    def quickstart():
        with app.store() as s:
            models = {m["name"]: m for m in s.models()}
            servers = [x["name"] for x in s.servers() if x["kind"] in ADAPTERS and x["port"]]
            saved = {p["name"]: p for p in s.profiles()}
            best = {m: v for m, v, _ in best_decode(overview.build(s))}
        _sec("Quick start", "Models", "/models")
        with ui.column().classes("mb-card gap-3"):
            if not models or not servers:
                _empty("info", "Add a model and a server first.")
                ui.link("Models", "/models")
                return
            first = next(iter(models))
            field = "outlined dense options-dense"
            with ui.element("div").classes("mb-qs"):
                with ui.column().classes("gap-1"):
                    ui.label("Model").classes("mb-lab")
                    model = ui.select({n: f"{n} · {m['size_bytes'] / 2**30:.1f} GiB" if m["size_bytes"] else n
                                       for n, m in models.items()}, value=first,
                                      with_input=True).props(field).classes("w-full").mark("qs-model")
                with ui.column().classes("gap-1"):
                    ui.label("Profile").classes("mb-lab")
                    profile = ui.select({}).props(field).classes("w-full").mark("qs-profile")
                with ui.column().classes("gap-1"):
                    ui.label("Server").classes("mb-lab")
                    server = ui.select(servers, value=servers[0]).props(field).classes("w-full").mark("qs-server")
                ui.button("Start", icon="play_arrow", on_click=lambda: go()).props(
                    "unelevated no-caps").classes("h-10 px-4").mark("qs-start")
            with ui.row().classes("w-full items-center gap-3"):
                live["fit"] = ui.label("").classes("mb-pill").mark("qs-fit")
                facts = ui.label("").classes("mb-small")
                ui.space()
                ui.button("Benchmark instead", icon="science", on_click=lambda: ui.navigate.to(
                    f"/queue?profile={profile.value}" if profile.value else
                    f"/queue?model={model.value}&server={server.value}"), color=None).props(
                    "flat dense no-caps size=sm").mark("qs-bench")
                shown = ui.button("Command", icon="terminal", color=None).props(
                    "flat dense no-caps size=sm").mark("qs-command")
            command = ui.label("").classes("mb-cmd w-full").mark("qs-command-text")
            command.visible = False
            shown.on_click(lambda: command.set_visibility(not command.visible))

            def show():
                m = models.get(model.value) or {}
                p = saved.get(profile.value)
                ctx = (p and p["ctx"]) or m.get("ctx")
                speed = best.get(model.value)
                facts.text = " · ".join(filter(None, (m.get("quant"), ctx and f"{ctx:,} context",
                                                      speed and f"best {speed:.1f} tok/s")))
                show_fit()
                command.text = command_line(server.value, model.value, profile.value)

            def show_fit():
                readings = system.MONITOR.readings()
                verdict = fit(models.get(model.value), readings[-1].get("gpu_total_mib") if readings else None)
                live["fit"].visible = verdict is not None
                if verdict:
                    live["fit"].classes(replace=f"mb-pill {verdict[0]}")
                    live["fit"].text = verdict[1]
            live["show_fit"] = show_fit

            def pick_model():
                own = {n: n for n, p in saved.items() if p["model"] == model.value}
                profile.set_options({"": "none: the server's own flags", **own}, value=next(iter(own), ""))
                show()

            def pick_profile():
                p = saved.get(profile.value)
                if p:
                    server.value = p["server"]
                server.enabled = p is None  # the profile names its server
                show()

            async def go():
                await start_server(server.value, model.value, profile.value or None)
                tick()

            model.on_value_change(pick_model)
            profile.on_value_change(pick_profile)
            server.on_value_change(show)
            pick_model()

    def running():
        sessions = dict(SESSIONS.by_server)
        others = _other_servers()
        _sec("Running", "Servers", "/servers")
        with ui.column().classes("mb-card gap-3"):
            if not sessions:
                _empty("power_settings_new", "No server of modelbench's runs. Quick start starts one.")
            for name, session in sessions.items():
                state_now = _server_state(session)
                url = f"http://{session.launch.host}:{session.launch.port}/v1"
                with ui.row().classes("w-full gap-4 no-wrap items-start").mark(f"home-running-{name}"):
                    with ui.column().classes("gap-1 flex-1 min-w-0"):
                        with ui.row().classes("items-center gap-2"):
                            ui.label(session.model["name"]).classes("text-base font-semibold")
                            ui.label(state_now).classes("mb-pill " + {"ready": "positive", "loading": "warning"}.get(
                                state_now, "negative"))
                        with ui.row().classes("gap-4 text-[13px] text-[var(--text-2)]"):
                            ui.label(name)
                            if session.profile:
                                ui.link(session.profile, f"/profiles/{session.profile}")
                            ui.label(f"{session.launch.ctx:,} ctx")
                            if session.run_id:
                                ui.link("log", f"/run/{session.run_id}")
                        with ui.row().classes("mb-url items-center gap-1 no-wrap"):
                            ui.label(url)
                            ui.button(icon="content_copy", on_click=lambda url=url: (
                                ui.clipboard.write(url), ui.notify("copied"))).props("flat dense round size=sm")
                        with ui.row().classes("gap-2 mt-1"):
                            ui.button("Chat", icon="chat", on_click=lambda: ui.navigate.to("/chat")).props(
                                "unelevated dense no-caps").classes("px-2").mark(f"home-chat-{name}").enabled = (
                                state_now == "ready")
                            ui.button("Benchmark", icon="science", on_click=lambda s=session, n=name: ui.navigate.to(
                                f"/queue?profile={s.profile}" if s.profile else
                                f"/queue?model={s.model['name']}&server={n}"), color=None).props(
                                "outline dense no-caps").classes("px-2")
                            ui.button("Stop" if state_now != "stopped" else "Close", icon="stop",
                                      on_click=lambda n=name: stop(n)).props(
                                "outline dense no-caps color=negative").mark(f"home-stop-{name}")
                    with ui.column().classes("gap-2 items-end"):
                        with ui.element("div").classes("mb-stats"):
                            with ui.column().classes("gap-0"):
                                tps = ui.label("-").classes("v")
                                ui.label("last answer").classes("mb-small")
                            with ui.column().classes("gap-0"):
                                ttft = ui.label("-").classes("v")
                                ui.label("first token").classes("mb-small")
                        spark = _echart({
                            "animation": False, "grid": {"left": 2, "right": 2, "top": 4, "bottom": 2},
                            "xAxis": {"type": "category", "show": False}, "yAxis": {"type": "value", "show": False},
                            "tooltip": {"trigger": "axis"},
                            "series": [{"name": "tok/s", "type": "line", "showSymbol": False, "areaStyle": {
                                "opacity": 0.15}, "data": []}]}).classes("w-48 h-12")
                live.setdefault("speeds", {})[name] = (session.run_id, tps, ttft, spark)
            for what, pid in others:
                with ui.row().classes("mb-foreign w-full items-center gap-2"):
                    ui.icon("lock", size="14px")
                    ui.label(f"{what} · pid {pid}")
                    ui.space()
                    ui.label("not started by modelbench · hands off").classes("mb-small")

    async def stop(name):
        await stop_server(name)
        tick()

    def machine():
        with app.store() as s:
            view = s.setting("machine_view", "bars")
        view = view if view in MACHINE_VIEWS else "bars"
        with _sec("Machine"):
            ui.toggle(MACHINE_VIEWS, value=view, on_change=lambda e: pick_view(e.value)).props(
                "dense no-caps flat unelevated toggle-color=primary").classes("mb-seg").mark("machine-view")
            ui.link("System →", "/system").classes("mb-more")
        with ui.column().classes("mb-card gap-3"):
            machine_body(view)
            with ui.row().classes("mb-hw w-full gap-4 items-center"):
                ui.icon("developer_board", size="16px").classes("text-[var(--text-3)]")
                live["gpu_line"] = ui.label("GPU -").mark("machine-gpu")
                ui.space()
                live["cpu_line"] = ui.label("CPU -")

    @ui.refreshable
    def machine_body(view):
        meters = live["meters"] = {}
        if view == "bars":
            for key, label, _, _ in system.METERS:
                with ui.column().classes("mb-meter gap-0"):
                    with ui.element("div").classes("top"):
                        ui.label(label)
                        value = ui.label("-").classes("val").mark(f"machine-{key}")
                    with ui.element("div").classes("mb-bar"):
                        fill = ui.element("i").style("width:0%")
                        ui.element("em").style(f"left:{min(limits[key], 100)}%")
                    with ui.element("div").classes("foot"):
                        amount = ui.label("")
                        ui.label(f"limit {limits[key]:.0f} %")
                meters[key] = (value, (fill, amount))
        elif view == "rings":
            with ui.row().classes("w-full justify-around"):
                for key, label, _, _ in system.METERS:
                    with ui.column().classes("items-center gap-1"):
                        ring = ui.circular_progress(0, min=0, max=100, show_value=False, size="72px").props(
                            "thickness=0.18 track-color=grey-8")
                        value = ui.label("-").classes("text-sm font-mono").mark(f"machine-{key}")
                        ui.label(label).classes("mb-small")
                    meters[key] = (value, ring)
        else:
            meters["chart"] = _echart({
                "animation": False, "legend": {"top": 0}, "tooltip": {"trigger": "axis"},
                "grid": {"left": 36, "right": 8, "top": 28, "bottom": 20},
                "xAxis": {"type": "time"}, "yAxis": {"type": "value", "min": 0, "max": 100, "name": "%"},
                "series": [{"name": name, "type": "line", "showSymbol": False, "data": []} for name, _ in GRAPH],
            }).classes("w-full h-40").mark("machine-graph")

    def pick_view(view):
        with app.store() as s:
            s.set_setting("machine_view", view)
        machine_body.refresh(view)
        tick()

    def queue():
        with app.store() as s:
            running_runs = s.runs(limit=5, status=("running",))
            order = s.queued()
            queued = {r["id"]: r for r in s.runs(limit=500, status=("queued",))}
        _sec("Queue", "Open", "/queue")
        bars = live["queue_bars"] = {}
        with ui.column().classes("mb-card gap-2"):
            for r in running_runs:
                with ui.row().classes("w-full items-center"):
                    ui.link(f"#{r['id']} {r['suite'] or r['kind']} · {r['model'] or '-'}", f"/run/{r['id']}")
                    ui.space()
                    ui.label("running").classes("mb-pill " + STATUS_COLOURS["running"])
                bar = ui.linear_progress(0, show_value=False, size="5px").props("rounded")
                text = ui.label("").classes("mb-small")
                bars[r["id"]] = (bar, text)
            if order and SESSIONS.any_running():
                ui.label("Waits until your server stops.").classes("text-sm mb-small")
            for run_id in order[:5]:
                r = queued.get(run_id)
                if r:
                    ui.label(f"#{r['id']} {r['suite'] or r['kind']} · {r['model'] or '-'} on {r['server'] or '-'}"
                             ).classes("text-sm")
            if len(order) > 5:
                ui.label(f"and {len(order) - 5} more").classes("mb-small")
            if not order and not running_runs:
                _empty("inbox", "Nothing queued.")

    def speed():
        with app.store() as s:
            best = best_decode(overview.build(s))
        _sec("Speed by model · best decode", "Overview", "/overview")
        with ui.column().classes("mb-card"):
            if not best:
                _empty("speed", "No speed run yet.")
                return
            top = best[0][1] * 1.08
            with ui.element("div").classes("mb-hbars").mark("speed-chart"):
                for name, value, server_name in best:
                    with ui.element("div").classes("mb-hrow"):
                        with ui.column().classes("gap-0 min-w-0"):
                            ui.label(name).classes("name").tooltip(name)
                            ui.label(server_name).classes("mb-small text-[11px]")
                        with ui.element("div").classes("track"):
                            ui.element("div").classes("fill").style(f"width:{100 * value / top:.1f}%")
                            ui.label(f"{value:.1f} tok/s").classes("n")

    def recent():
        with app.store() as s:
            runs = s.runs(limit=RECENT)
        _sec("Recent runs", "Results", "/results")
        with ui.column().classes("mb-card gap-0 p-2"):
            if not runs:
                _empty("history", "No runs yet.")
            for r in runs:
                row = views.result_row(r)
                numbers = " · ".join(filter(None, (row["decode_first"] and f"{row['decode_first']:.1f} tok/s",
                                                   row["quality"] is not None and f"{100 * row['quality']:.0f} %")))
                with ui.row().classes("mb-recent w-full items-center gap-3 no-wrap").on(
                        "click", lambda r=r: ui.navigate.to(f"/run/{r['id']}")):
                    ui.label(f"#{r['id']}").classes("id")
                    ui.label(r["status"]).classes("mb-pill " + STATUS_COLOURS.get(r["status"], "grey"))
                    ui.label(f"{r['suite'] or r['kind']} · {r['model'] or '-'}").classes("flex-1 truncate")
                    ui.label(numbers).classes("tabular-nums text-[var(--text-2)]")
                    ui.label(_when(r["started_at"])).classes("mb-small w-24 text-right")

    def brain():
        others = _other_servers()
        _sec("Brain")
        with ui.row().classes("mb-card items-start gap-4 no-wrap"):
            with ui.element("div").classes("mb-logo brain"):
                ui.icon("psychology", size="16px")
            with ui.column().classes("gap-0 flex-1"):
                with ui.row().classes("items-center gap-2"):
                    ui.label("Brain").classes("font-semibold")
                    ui.label("planned").classes("mb-pill grey")
                ui.label(f"{len(others)} model server{'s' if len(others) != 1 else ''} not modelbench's running; "
                         "its panels can sit here later.").classes("text-sm mb-small")
            ui.button("Open Brain", on_click=lambda: ui.navigate.to("/brain")).props("outline no-caps")

    BUILD = {"kpis": kpis, "quickstart": quickstart, "running": running, "machine": machine, "queue": queue,
             "speed": speed, "recent": recent, "brain": brain}

    # each widget its own refreshable, so a change rebuilds only that one
    slots = {}

    @ui.refreshable
    def grid():
        slots.clear()
        for key in [k for k in live if k != "headline"]:  # the widgets fill theirs again as they build
            del live[key]
        with ui.element("div").classes("mb-homegrid"):
            for wid, shown in state["order"]:
                if not shown:
                    continue
                with ui.column().classes(f"mb-w{WIDGETS[wid][1]} gap-0").mark(f"widget-{wid}"):
                    slots[wid] = ui.refreshable(BUILD[wid])
                    slots[wid]()

    def rebuild(wid):
        if wid in slots:
            if wid == "running":
                live.pop("speeds", None)
            slots[wid].refresh()

    # Customize: show, hide, reorder

    with ui.dialog() as dialog, ui.card().classes("w-[26rem] max-w-full"):
        ui.label("Home widgets").classes("text-lg")
        ui.label("Show, hide and reorder; remembered.").classes("text-sm mb-small")

        @ui.refreshable
        def widget_list():
            for i, (wid, shown) in enumerate(state["order"]):
                with ui.row().classes("w-full items-center gap-1 no-wrap"):
                    ui.label(WIDGETS[wid][0]).classes("flex-1")
                    ui.button(icon="arrow_upward", on_click=lambda i=i: move(i, -1)).props(
                        "flat dense round size=sm" + (" disable" if i == 0 else "")).mark(f"widget-up-{wid}")
                    ui.button(icon="arrow_downward", on_click=lambda i=i: move(i, 1)).props(
                        "flat dense round size=sm" + (" disable" if i == len(state["order"]) - 1 else "")).mark(
                        f"widget-down-{wid}")
                    ui.switch(value=shown, on_change=lambda e, i=i: show_widget(i, e.value)).mark(
                        f"widget-show-{wid}")
        widget_list()
        with ui.row().classes("w-full justify-end"):
            ui.button("Done", on_click=dialog.close).mark("widgets-done")

    def move(i, step):
        j = i + step
        if 0 <= j < len(state["order"]):
            order = state["order"]
            order[i], order[j] = order[j], order[i]
            save_order()
            widget_list.refresh()
            grid.refresh()
            tick()

    def show_widget(i, shown):
        if state["order"][i][1] == shown:
            return
        state["order"][i] = (state["order"][i][0], shown)
        save_order()
        widget_list.refresh()
        grid.refresh()
        tick()

    def customize():
        widget_list.refresh()
        dialog.open()

    with page:
        grid()

    # live values, in place

    def tick():
        if live["headline"].is_deleted:  # the owner moved to another page while a start or stop was awaited
            return
        sessions = dict(SESSIONS.by_server)
        with app.store() as s:
            runs, queued = s.run_count(), s.queued()
            running_runs = s.runs(limit=5, status=("running",))
            changed = (runs, tuple((r["id"], r["status"]) for r in s.runs(limit=RECENT)))
            speeds = {name: request_speeds(s, run_id) if run_id else []
                      for name, (run_id, *_) in (live.get("speeds") or {}).items()}
        n = len(sessions)
        live["headline"].text = " · ".join((time.strftime("%A, %d %B"),
                                            f"{n} server{'s' if n != 1 else ''} running" if n else "nothing running",
                                            f"{len(queued)} queued", f"{runs} runs"))
        servers = tuple((name, _server_state(session)) for name, session in sessions.items())
        if state["servers"] is not None and servers != state["servers"]:
            rebuild("running")
        if state["runs"] is not None and changed != state["runs"]:  # a new run, or one that finished
            for wid in ("kpis", "speed", "recent"):  # not Quick start: it holds the owner's choices
                rebuild(wid)
        signature = (tuple(queued), tuple(r["id"] for r in running_runs), bool(sessions))
        if state["queue"] is not None and signature != state["queue"]:
            rebuild("queue")
        state["servers"], state["runs"], state["queue"] = servers, changed, signature

        for name, (_, tps, ttft, spark) in (live.get("speeds") or {}).items():
            done = speeds.get(name) or []
            if done:
                last_tps, last_ttft = done[-1]
                tps.text = "-" if last_tps is None else f"{last_tps:.1f} tok/s"
                ttft.text = "-" if last_ttft is None else f"{last_ttft:.2f} s"
                data = [round(t, 1) for t, _ in done[-SPARK:] if t is not None]
                if spark.options["series"][0]["data"] != data:
                    spark.options["series"][0]["data"] = data
                    spark.options["xAxis"]["data"] = list(range(len(data)))
                    spark.update()
        for r in running_runs:
            if r["id"] in (live.get("queue_bars") or {}):
                bar, text = live["queue_bars"][r["id"]]
                p = views.progress(r)
                bar.value = p["fraction"] or 0
                text.text = _progress_text(p)

        system.MONITOR.watch()
        readings = system.MONITOR.readings()
        latest = readings[-1] if readings else {}
        values = system.memory_pct(latest)
        meters = live.get("meters") or {}
        for key, _, _, _ in system.METERS:
            if key not in meters:
                continue
            value, gauge = meters[key]
            v = values.get(key)
            value.text = _pct(v)
            over = v is not None and v >= limits[key]
            if isinstance(gauge, ui.circular_progress):
                gauge.value = 0 if v is None else min(v, 100)
                gauge.props(f"color={'warning' if over else 'primary'}")
            else:
                fill, amount = gauge
                fill.style(f"width:{0 if v is None else min(v, 100):.1f}%")
                fill.classes(replace="over" if over else "")
                amount.text = _amount(key, latest)
        if "chart" in meters:
            chart = meters["chart"]
            for i, (_, key) in enumerate(GRAPH):
                chart.options["series"][i]["data"] = [
                    [round(r["t"] * 1000), round(v, 1)] for r in readings[-120:]
                    if (v := system.memory_pct(r).get(key)) is not None]
            chart.update()
        if "gpu_line" in live:
            gpu = [_pct(latest.get("gpu_util_pct")),
                   latest.get("gpu_temp_c") is not None and f"{latest['gpu_temp_c']:.0f} °C",
                   latest.get("gpu_power_w") is not None and f"{latest['gpu_power_w']:.0f} W"]
            live["gpu_line"].text = "GPU " + " · ".join(x for x in gpu if x)
            cpu = [_pct(latest.get("cpu_pct")),
                   latest.get("cpu_temp_c") is not None and f"{latest['cpu_temp_c']:.0f} °C",
                   latest.get("cpu_power_w") is not None and f"{latest['cpu_power_w']:.0f} W"]
            live["cpu_line"].text = "CPU " + " · ".join(x for x in cpu if x)
        if live.get("show_fit"):
            live["show_fit"]()

    tick()
    ui.timer(LIVE_EVERY, tick)
