"""The app's frame and the sub-page routes.

The sidebar holds the app menu (modelbench, the Brain placeholder), the search button, the pages in groups, a card
per server the app started and the RAM / VRAM / commit bars; it collapses to an icon rail (Quasar's mini drawer)
from its edge button, the top bar's button or Ctrl B, and the settings table remembers which. The top bar has the
breadcrumb, the server and queue pills, the theme toggle and Settings. Ctrl K searches pages, actions, models,
profiles and runs. Live values update the elements in place every two seconds; nothing rebuilds the page."""

from typing import NamedTuple

from nicegui import run, ui

from .. import app, profiles
from ..procs import Busy
from ..runs import ADAPTERS
from . import system, theme
from .brain import brain_page
from .compare import compare_page
from .home import home_page
from .models import models_page, servers_page
from .overview import overview_page
from .profiles import profiles_page
from .queue import queue_page, sweep_page
from .results import results_page, run_page
from .settings import settings_page
from .shared import SESSIONS, _notify_error, _server_state
from .suites import suites_page
from .system import system_page

ROUTES = {"/": home_page, "/results": results_page, "/overview": overview_page, "/run/{run_id}": run_page,
          "/compare": compare_page, "/compare/{ids}": compare_page, "/queue": queue_page, "/system": system_page,
          "/models": models_page, "/servers": servers_page, "/profiles": profiles_page,
          "/profiles/{name}": profiles_page, "/sweep/{sweep_id}": sweep_page, "/suites": suites_page,
          "/settings": settings_page, "/brain": brain_page}

# (group, label, path, icon). Chat (ticket 09) and the Agents group (agent runs, tuning: the agentic tickets) join
# once their pages exist; until then no agent suite can exist, so the group stays out.
NAV = [("", "Home", "/", "home"),
       ("Run", "Models", "/models", "view_in_ar"), ("Run", "Servers", "/servers", "dns"),
       ("Run", "Profiles", "/profiles", "tune"), ("Run", "Queue", "/queue", "playlist_play"),
       ("Analyze", "Results", "/results", "table_rows"), ("Analyze", "Overview", "/overview", "insights"),
       ("Analyze", "Compare", "/compare", "compare_arrows"),
       ("Setup", "Suites", "/suites", "science"), ("Setup", "System", "/system", "monitor_heart"),
       ("Setup", "Settings", "/settings", "settings")]
BRAIN_NAV = [("", "Dashboard", "/brain", "space_dashboard"),
             ("Later", "Memory", None, "psychology"), ("Later", "Notes", None, "sticky_note_2")]
UNDER = {"/run": "/results", "/sweep": "/queue"}  # a page that belongs to another page's place in the sidebar
APPS = {"bench": ("modelbench", "benchmarks, servers, profiles"), "brain": ("Brain", "its dashboard · planned")}
METERS = (("ram", "RAM", "ram_limit_pct", 85), ("vram", "VRAM", None, 95), ("commit", "Commit", "commit_limit_pct", 90))
LIVE_EVERY = 2.0  # seconds between two updates of the sidebar's live values
SHOWN = 30  # search results listed at most


class Hit(NamedTuple):
    """One search result: what it says, under which heading, and what choosing it does (`do`, `arg`)."""
    group: str
    label: str
    icon: str
    do: str  # go (to the page `arg`), start (a model: the start dialog), start-profile, stop (a server), rail, theme
    arg: object = None


def search_items(store, dark=True):
    """Everything Ctrl K finds, in the order it lists them: pages, actions, models, profiles, runs (newest first)."""
    hits = [Hit("Pages", label, icon, "go", path) for _, label, path, icon in NAV]
    hits.append(Hit("Pages", "Brain", "psychology", "go", "/brain"))
    hits += [Hit("Actions", "Start a model…", "play_arrow", "start"),
             Hit("Actions", "Queue a benchmark", "playlist_add", "go", "/queue"),
             Hit("Actions", "New profile", "add", "go", "/profiles"),
             *(Hit("Actions", f"Stop {name}", "stop", "stop", name) for name in SESSIONS.by_server),
             Hit("Actions", "Toggle the sidebar", "view_sidebar", "rail"),
             Hit("Actions", f"Switch to {'light' if dark else 'dark'} mode", "contrast", "theme")]
    hits += [Hit("Models", f"Start {m['name']}", "view_in_ar", "start", m["name"]) for m in store.models()]
    for p in store.profiles():
        hits += [Hit("Profiles", f"Start profile {p['name']}", "play_arrow", "start-profile", p["name"]),
                 Hit("Profiles", f"Open profile {p['name']}", "tune", "go", f"/profiles/{p['name']}")]
    hits += [Hit("Runs", f"#{r['id']} {r['suite'] or r['kind']} · {r['model'] or '-'} · {r['status']}", "table_rows",
                 "go", f"/run/{r['id']}") for r in store.runs(limit=1000)]
    return hits


def find(hits, query):
    """The hits whose words hold every word of `query`; a run number ("12", "#12") puts that run first."""
    words = query.lower().split()
    found = [h for h in hits if all(w in f"{h.label} {h.group}".lower() for w in words)]
    number = query.strip().lstrip("#")
    if number.isdigit():
        exact = [h for h in found if h.group == "Runs" and h.label.startswith(f"#{number} ")]
        found = exact + [h for h in found if h not in exact]
    return found


def _section(path):
    """The sidebar entry a path belongs to: '/run/5' is under Results, '/profiles/x' under Profiles."""
    path = path.split("?")[0].rstrip("/") or "/"
    if path == "/":
        return "/"
    head = "/" + path.split("/")[1]
    return UNDER.get(head, head)


def _memory(reading):
    """RAM, VRAM and commit in % from one telemetry reading (None where it has none)."""
    used, total = reading.get("gpu_used_mib"), reading.get("gpu_total_mib")
    return {"ram": reading.get("ram_pct"), "commit": reading.get("commit_pct"),
            "vram": 100 * used / total if used is not None and total else None}


STATE_COLOURS = {"ready": "positive", "loading": "warning", "stopped": "negative"}

CSS = """
body{background:var(--bg);color:var(--text)}
.q-btn.bg-primary,.q-badge.bg-primary{color:var(--accent-fg)!important}
.q-header.mb-top{background:var(--bg);color:var(--text);border-bottom:1px solid var(--border)}
.mb-crumbs{color:var(--text-3)}.mb-crumbs .now{color:var(--text);font-weight:560}
.mb-pill{display:flex;align-items:center;gap:8px;height:28px;padding:0 10px;border:1px solid var(--border);
  border-radius:99px;font-size:12px;color:var(--text-2);background:var(--surface);text-decoration:none}
.mb-pill:hover{border-color:var(--border-strong)}
.mb-dot{width:8px;height:8px;border-radius:50%;background:var(--good);flex:none}
.mb-dot.loading{background:var(--warn)}.mb-dot.stopped{background:var(--bad)}
.q-drawer{background:var(--side);border-right:1px solid var(--border)}
.q-drawer__content{overflow:visible!important}
.q-drawer--mini{background:var(--rail);border-right-color:transparent}
.mb-sidecol{height:100%;padding:10px 10px 12px;gap:10px;flex-wrap:nowrap;position:relative}
.q-drawer--mini .mb-sidecol{padding:8px 0;align-items:center;gap:4px}
.mb-app{display:flex;align-items:center;gap:10px;padding:6px 8px;border-radius:7px;cursor:pointer;width:100%}
.mb-app:hover{background:color-mix(in srgb,var(--text) 5%,transparent)}
.mb-faint{color:var(--text-3)}
.q-drawer--mini .mb-app{padding:4px;width:auto}
.mb-logo{width:26px;height:26px;border-radius:7px;background:var(--accent);color:var(--accent-fg);display:grid;
  place-items:center;font:700 12px Consolas,monospace;flex:none}
.mb-logo.brain{background:linear-gradient(135deg,#8b5cf6,#ec4899);color:#fff}
.mb-searchbtn{display:flex;align-items:center;gap:8px;height:30px;padding:0 9px;border:1px solid var(--border);
  background:var(--surface);border-radius:7px;color:var(--text-3);width:100%;cursor:pointer}
.mb-searchbtn .mb-kbd{margin-left:auto;font-size:10.5px;border:1px solid var(--border);border-radius:4px;padding:0 4px}
.q-drawer--mini .mb-searchbtn{width:40px;height:34px;justify-content:center;border:0;background:transparent;
  color:#8b96a3}
.mb-navlist{overflow-y:auto;overflow-x:hidden;min-height:0;flex:1 1 auto;gap:1px;flex-wrap:nowrap;width:100%}
.mb-grp{font-size:11px;font-weight:600;color:var(--text-3);padding:12px 9px 4px}
.q-drawer--mini .mb-grp{height:1px;width:24px;background:#ffffff1a;padding:0;margin:8px auto;font-size:0}
.mb-nav{position:relative;display:flex;align-items:center;gap:9px;padding:0 9px;height:30px;border-radius:6px;
  color:var(--text-2);text-decoration:none;font-weight:520;flex:none}
.mb-nav:hover{background:color-mix(in srgb,var(--text) 5%,transparent);color:var(--text)}
.mb-nav.on{background:var(--surface);color:var(--text);box-shadow:0 0 0 1px var(--border)}
.mb-nav.on .q-icon{color:var(--accent)}
.mb-nav.soon{opacity:.55;cursor:default}
.mb-cnt{margin-left:auto;font-size:11px;color:var(--text-3)}
.mb-live{margin-left:auto;width:7px;height:7px;border-radius:50%;background:var(--good)}
.q-drawer--mini .mb-nav{width:40px;height:38px;padding:0;justify-content:center;color:#8b96a3;margin:0 auto}
.q-drawer--mini .mb-nav:hover{color:#fff;background:#ffffff12}
.q-drawer--mini .mb-nav.on{color:#fff;background:transparent;box-shadow:none}
.q-drawer--mini .mb-nav.on .q-icon{color:#fff}
.q-drawer--mini .mb-nav.on:before{content:"";position:absolute;left:-8px;top:8px;bottom:8px;width:2px;
  background:var(--accent);border-radius:2px}
.q-drawer--mini .mb-live{position:absolute;right:7px;top:7px;margin:0;box-shadow:0 0 0 2px var(--rail)}
.mb-foot{margin-top:auto;gap:10px;width:100%;flex-wrap:nowrap}
.q-drawer--mini .mb-foot{align-items:center}
.mb-srv{border:1px solid var(--border);background:var(--surface);border-radius:9px;padding:10px;gap:2px}
.mb-srv .t{font-weight:620;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.mb-meters{border-top:1px solid var(--border);padding:10px 4px 0;gap:8px}
.mb-meters .lab{font-size:11.5px;color:var(--text-2)}
.mb-railsrv{width:36px;height:36px;border-radius:9px;display:grid;place-items:center;color:#8b96a3;position:relative;
  background:#ffffff0d;cursor:pointer}
.mb-railsrv:hover{color:#fff}
.mb-railsrv .mb-dot{position:absolute;right:3px;top:3px;box-shadow:0 0 0 2px var(--rail)}
.mb-minibars{display:flex;gap:5px;align-items:flex-end;height:40px;padding:4px 0}
.mb-minibars>div{width:6px;height:100%;border-radius:3px;background:#ffffff14;position:relative;overflow:hidden}
.mb-minibars i{position:absolute;left:0;right:0;bottom:0;background:var(--accent);border-radius:3px;
  transition:height .6s}
.mb-minibars i.over{background:var(--warn)}
.mb-edge{position:absolute;right:-11px;top:58px;width:22px;height:22px;border-radius:50%;
  border:1px solid var(--border-strong);background:var(--surface);color:var(--text-2);display:grid;place-items:center;
  z-index:5;opacity:0;transition:opacity .15s;cursor:pointer}
.q-drawer:hover .mb-edge{opacity:1}
.q-drawer--mini .mb-edge .q-icon{transform:rotate(180deg)}
.mb-searchgrp{font-size:11px;font-weight:600;color:var(--text-3);padding:8px 10px 2px}
.mb-hit{border-radius:6px;min-height:36px}
.mb-hit.on{background:color-mix(in srgb,var(--accent) 13%,var(--surface))}
"""

# Ctrl K and Ctrl B anywhere on the page, even in a text box; the browser's own use of them is prevented
KEYS_SCRIPT = """<script>document.addEventListener('keydown', e => {
  if (e.ctrlKey && !e.altKey && !e.shiftKey && ['k', 'b'].includes(e.key.toLowerCase())) {
    e.preventDefault(); emitEvent('mb_key', e.key.toLowerCase());
  }
});</script>"""


def root():
    mode = theme.apply()
    ui.add_css(CSS)
    ui.add_body_html(KEYS_SCRIPT)
    with app.store() as s:
        rail = s.setting("sidebar", "expanded") == "rail"
    router = ui.context.client.sub_pages_router
    state = {"rail": rail, "path": router.current_path, "app": "brain" if _section(router.current_path) == "/brain"
             else "bench", "counts": {}, "live": False}
    links, counts, live_dot = {}, {}, {}

    # the sidebar

    drawer = ui.left_drawer(value=True, fixed=True).props(
        f"width=244 mini-width=56 breakpoint=0 {'mini' if rail else ''}").classes("p-0")

    def toggle_rail():
        state["rail"] = not state["rail"]
        with app.store() as s:
            s.set_setting("sidebar", "rail" if state["rail"] else "expanded")
        if state["rail"]:
            drawer.props("mini")
        else:
            drawer.props(remove="mini")
        nav.refresh()  # the tooltips belong to the rail only

    def switch_theme():
        theme.save(theme="light" if mode == "dark" else "dark")
        ui.navigate.reload()  # charts take their colours when built

    @ui.refreshable
    def app_menu():
        name, about = APPS[state["app"]]
        with ui.element("div").classes("mb-app").mark("app-menu"):
            if state["app"] == "bench":
                ui.label("mb").classes("mb-logo")
            else:
                with ui.element("div").classes("mb-logo brain"):
                    ui.icon("psychology", size="16px")
            with ui.column().classes("gap-0 flex-1 q-mini-drawer-hide"):
                ui.label(name).classes("text-[13px] font-bold")
                ui.label(about).classes("text-[11.5px] mb-faint")
            ui.icon("expand_more", size="14px").classes("q-mini-drawer-hide")
            if state["rail"]:
                ui.tooltip(f"{name}: switch apps")
            with ui.menu().classes("min-w-[15rem]"):
                ui.label("Apps on this PC").classes("text-xs px-3 pt-2 text-gray-500")
                for key, target in (("bench", "/"), ("brain", "/brain")):
                    title, small = APPS[key]
                    with ui.menu_item(on_click=lambda target=target: ui.navigate.to(target)).classes(
                            "items-center gap-2").mark(f"app-{key}"):
                        ui.label(title).classes("flex-1")
                        if key == state["app"]:
                            ui.icon("check", size="16px")
                        elif key == "brain":
                            ui.badge("planned").props("outline")
                        ui.tooltip(small)

    @ui.refreshable
    def nav():
        links.clear()
        counts.clear()
        live_dot.clear()
        items = NAV if state["app"] == "bench" else BRAIN_NAV
        with ui.column().classes("mb-navlist"):
            group = None
            for grp, label, path, icon in items:
                if grp != group:
                    group = grp
                    if grp:
                        ui.label(grp).classes("mb-grp")
                if path is None:  # planned: shown, not a link
                    with ui.element("div").classes("mb-nav soon"):
                        ui.icon(icon, size="19px" if state["rail"] else "16px")
                        ui.label(label).classes("q-mini-drawer-hide")
                        ui.label("soon").classes("mb-cnt q-mini-drawer-hide")
                        if state["rail"]:
                            ui.tooltip(f"{label} · soon")
                    continue
                with ui.link(target=path).classes("mb-nav").mark(f"nav-{label.lower()}") as link:
                    ui.icon(icon, size="19px" if state["rail"] else "16px")
                    ui.label(label).classes("q-mini-drawer-hide")
                    if path == "/":
                        live_dot["/"] = ui.element("span").classes("mb-live")
                        live_dot["/"].visible = state["live"]
                    elif path in ("/profiles", "/queue", "/results"):
                        counts[path] = ui.label(str(state["counts"].get(path, ""))).classes(
                            "mb-cnt q-mini-drawer-hide")
                    if state["rail"]:
                        ui.tooltip(label).props('anchor="center right" self="center left"')
                links[path] = link
        mark_current()

    def mark_current():
        current = _section(state["path"])
        for path, link in links.items():
            if path == current:
                link.classes(add="on")
            else:
                link.classes(remove="on")

    @ui.refreshable
    def server_cards():
        sessions = dict(SESSIONS.by_server)
        speeds.clear()
        with ui.column().classes("w-full gap-2 q-mini-drawer-hide"):
            if not sessions:
                with ui.column().classes("mb-srv w-full"):
                    ui.label("No server running").classes("text-sm text-gray-500")
                    ui.button("Start a model", icon="play_arrow", on_click=lambda: open_start()).props(
                        "dense unelevated no-caps").classes("w-full mt-2").mark("side-start")
            for name, session in sessions.items():
                state_now = _server_state(session)
                with ui.column().classes("mb-srv w-full").mark(f"server-card-{name}"):
                    with ui.row().classes("w-full items-center no-wrap gap-2"):
                        ui.badge(state_now, color=STATE_COLOURS[state_now])
                        ui.space()
                        ui.label(f":{session.launch.port}").classes("text-xs font-mono text-gray-500")
                    ui.label(session.model["name"]).classes("t mt-1")
                    speeds[name] = ui.label(name).classes("text-xs text-gray-500")
                    with ui.row().classes("w-full gap-2 mt-1 no-wrap"):
                        if session.run_id:
                            ui.button("Log", icon="article",
                                      on_click=lambda run_id=session.run_id: ui.navigate.to(f"/run/{run_id}")).props(
                                "dense flat no-caps").classes("flex-1")
                        ui.button(icon="stop", on_click=lambda name=name: stop(name)).props(
                            "dense flat color=negative").tooltip("Stop" if state_now != "stopped" else "Close").mark(
                            f"side-stop-{name}")
        with ui.column().classes("w-full items-center gap-1 q-mini-drawer-only"):
            for name, session in sessions.items() or [(None, None)]:
                state_now = _server_state(session) if session else None
                with ui.element("div").classes("mb-railsrv").on("click", lambda: ui.navigate.to("/")):
                    ui.icon("dns", size="17px")
                    if session:
                        ui.element("span").classes(f"mb-dot {state_now}")
                    ui.tooltip(f"{session.model['name']} · {name} :{session.launch.port} · {state_now}" if session
                               else "No server running").props('anchor="center right" self="center left"')

    speeds = {}
    meters, minibars = {}, {}

    with drawer:
        with ui.column().classes("mb-sidecol"):
            app_menu()
            with ui.element("div").classes("mb-searchbtn").on("click", lambda: open_search()).mark("search"):
                ui.icon("search", size="16px")
                ui.label("Search or jump to…").classes("text-sm q-mini-drawer-hide")
                ui.label("Ctrl K").classes("mb-kbd q-mini-drawer-hide")
                ui.tooltip("Search · Ctrl K").props('anchor="center right" self="center left"').classes(
                    "q-mini-drawer-only")
            nav()
            with ui.column().classes("mb-foot"):
                server_cards()
                with ui.column().classes("mb-meters w-full q-mini-drawer-hide"):
                    for key, label, _, _ in METERS:
                        with ui.column().classes("w-full gap-1"):
                            with ui.row().classes("w-full items-baseline justify-between"):
                                ui.label(label).classes("lab")
                                value = ui.label("-").classes("lab font-mono").mark(f"meter-{key}")
                            bar = ui.linear_progress(0, show_value=False, size="4px", color="primary").props(
                                "rounded")
                        meters[key] = (value, bar)
                with ui.element("div").classes("mb-minibars q-mini-drawer-only"):
                    for key, *_ in METERS:
                        with ui.element("div"):
                            minibars[key] = ui.element("i").style("height:0%")
                    ui.tooltip("RAM · VRAM · commit").props('anchor="center right" self="center left"')
            with ui.element("div").classes("mb-edge").on("click", toggle_rail).mark("sidebar-edge"):
                ui.icon("chevron_left", size="14px")
                ui.tooltip("Collapse or expand the sidebar (Ctrl B)")

    # the top bar

    with ui.header().classes("mb-top items-center gap-3 px-4 py-0 h-12"):
        ui.button(icon="view_sidebar", on_click=toggle_rail).props("flat round dense").tooltip(
            "Toggle the sidebar (Ctrl B)").mark("sidebar-toggle")
        crumbs = ui.row().classes("mb-crumbs items-center gap-1 text-sm")
        ui.space()
        with ui.link(target="/").classes("mb-pill").mark("server-pill"):
            pill_dot = ui.element("span").classes("mb-dot")
            pill_text = ui.label("No server running")
        with ui.link(target="/queue").classes("mb-pill").mark("queue-pill") as queue_pill:
            ui.icon("playlist_play", size="14px")
            queue_text = ui.label("")
        queue_pill.visible = False
        ui.button(icon="light_mode" if mode == "dark" else "dark_mode", on_click=switch_theme).props(
            "flat round dense").tooltip("light mode" if mode == "dark" else "dark mode").mark("theme-toggle")
        ui.button(icon="settings", on_click=lambda: ui.navigate.to("/settings")).props("flat round dense").tooltip(
            "Settings")

    def show_crumbs():
        current = _section(state["path"])
        items = NAV if state["app"] == "bench" else BRAIN_NAV
        label = next((label for _, label, path, _ in items if path == current), current.strip("/") or "Home")
        trail = [APPS[state["app"]][0], label]
        parts = state["path"].split("?")[0].strip("/").split("/")
        if len(parts) == 2 and parts[0] in ("run", "sweep", "profiles"):
            trail.append(f"{'Run' if parts[0] == 'run' else 'Sweep' if parts[0] == 'sweep' else ''} {parts[1]}".strip())
        crumbs.clear()
        with crumbs:
            for i, part in enumerate(trail):
                if i:
                    ui.icon("chevron_right", size="14px")
                ui.label(part).classes("now" if i == len(trail) - 1 else "")

    def on_path(path):
        state["path"] = path
        now = "brain" if _section(path) == "/brain" else "bench"
        if now != state["app"]:
            state["app"] = now
            app_menu.refresh()
            nav.refresh()
        else:
            mark_current()
        show_crumbs()

    router.on_path_changed(on_path)
    show_crumbs()

    # starting and stopping a server

    async def start(server_name, model_name, profile_name=None):
        client = ui.context.client
        ctx, flags, system_prompt = None, (), ""
        if profile_name:
            with app.store() as s:
                p = s.profile(profile_name)
            if p is None:
                _notify_error(f"no profile named {profile_name}")
                return
            server_name, model_name, ctx = p["server"], p["model"], p["ctx"]
            flags, system_prompt = profiles.flags(p), p["system_prompt"]
        if not server_name or not model_name:
            _notify_error("choose a model and a server first")
            return
        ui.notify(f"starting {model_name} on {server_name}…")
        try:
            await run.io_bound(SESSIONS.start, server_name, model_name, ctx, flags, (system_prompt or "").strip())
        except Busy as exc:
            with client:
                _notify_error(f"Not started: {exc}")
        except Exception as exc:
            with client:
                _notify_error(f"{server_name} did not come up: {exc}")
        else:
            with client:
                ui.notify(f"{model_name} is ready on {server_name}", type="positive")
        with client:
            live()

    async def stop(server_name):
        await run.io_bound(SESSIONS.stop, server_name)
        live()

    with ui.dialog() as start_dialog, ui.card().classes("w-[30rem] max-w-full"):
        @ui.refreshable
        def start_form(model_name=None):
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
                start_dialog.close()
                await start(server.value, model.value, profile.value or None)

            with ui.row().classes("w-full justify-end"):
                ui.button("Cancel", on_click=start_dialog.close).props("flat")
                ui.button("Start", icon="play_arrow", on_click=go).mark("start-go")
        start_form()

    async def open_start(model_name=None):
        await start_form.refresh(model_name)
        start_dialog.open()

    # Ctrl K

    found = {"hits": [], "shown": [], "i": 0}
    with ui.dialog().props("position=top") as search_dialog, ui.card().classes(
            "w-[38rem] max-w-full p-0 gap-0 mt-16"):
        box = ui.input(placeholder="Pages, actions, models, profiles, runs…").props(
            "autofocus borderless dense clearable").classes("w-full px-3 py-1").mark("search-input")

        @ui.refreshable
        def results():
            group = None
            for i, hit in enumerate(found["shown"]):
                if hit.group != group:
                    group = hit.group
                    ui.label(group).classes("mb-searchgrp")
                with ui.item(on_click=lambda hit=hit: choose(hit)).classes(
                        "mb-hit" + (" on" if i == found["i"] else "")).mark(f"hit-{i}"):
                    with ui.item_section().props("avatar").classes("min-w-0 pr-2"):
                        ui.icon(hit.icon, size="18px")
                    with ui.item_section():
                        ui.label(hit.label)
            if not found["shown"]:
                ui.label("Nothing matches.").classes("text-sm text-gray-500 p-3")

        with ui.column().classes("w-full max-h-[26rem] overflow-auto gap-0 px-2 pb-2"):
            results()
        with ui.row().classes("w-full gap-4 px-4 py-2 text-xs text-gray-500"):
            ui.label("↑↓ move · ↵ open · Esc close")
            ui.space()
            ui.label("Ctrl B sidebar")

    def refilter():
        found["shown"], found["i"] = find(found["hits"], box.value or "")[:SHOWN], 0
        results.refresh()

    def move(step):
        if found["shown"]:
            found["i"] = (found["i"] + step) % len(found["shown"])
            results.refresh()

    async def choose(hit):
        search_dialog.close()
        if hit.do == "go":
            ui.navigate.to(hit.arg)
        elif hit.do == "start":
            await open_start(hit.arg)
        elif hit.do == "start-profile":
            await start(None, None, hit.arg)
        elif hit.do == "stop":
            await stop(hit.arg)
        elif hit.do == "rail":
            toggle_rail()
        elif hit.do == "theme":
            switch_theme()

    async def choose_current():
        if found["shown"]:
            await choose(found["shown"][found["i"]])

    box.on_value_change(lambda _: refilter())
    box.on("keydown.down", lambda: move(1))
    box.on("keydown.up", lambda: move(-1))
    box.on("keydown.enter", choose_current)

    def open_search():
        with app.store() as s:
            found["hits"] = search_items(s, dark=mode == "dark")
        box.value = ""
        refilter()
        search_dialog.open()

    def on_key(e):
        if e.args == "k":
            open_search()
        elif e.args == "b":
            toggle_rail()
    ui.on("mb_key", on_key)

    # live values, in place

    def live():
        sessions = dict(SESSIONS.by_server)
        signature = tuple((name, _server_state(session)) for name, session in sessions.items())
        if signature != state.get("servers"):
            state["servers"] = signature
            server_cards.refresh()
        with app.store() as s:
            limits = {key: s.setting(setting, default) if setting else default
                      for key, _, setting, default in METERS}
            state["counts"] = {"/profiles": len(s.profiles()), "/queue": len(s.queued()),
                               "/results": s.run_count()}
            for name, session in sessions.items():
                if name in speeds:
                    line = s.last_line(session.run_id, "eval_timing") if session.run_id else None
                    tps = line and line["fields"] and line["fields"].get("tps")
                    speeds[name].text = f"{name} · {tps:.1f} tok/s" if tps else name
        for path, label in counts.items():
            label.text = str(state["counts"][path])
        queued = state["counts"]["/queue"]
        queue_pill.visible, queue_text.text = bool(queued), f"{queued} queued"
        state["live"] = any(session.running for session in sessions.values())
        if "/" in live_dot:
            live_dot["/"].visible = state["live"]
        if sessions:
            name, session = next(iter(sessions.items()))
            more = f" +{len(sessions) - 1}" if len(sessions) > 1 else ""
            pill_text.text = f"{session.model['name']} :{session.launch.port}{more}"
            pill_dot.classes(replace=f"mb-dot {_server_state(session)}")
            pill_dot.visible = True
        else:
            pill_text.text, pill_dot.visible = "No server running", False
        system.MONITOR.watch()
        readings = system.MONITOR.readings()
        values = _memory(readings[-1]) if readings else {}
        for key, (label, bar) in meters.items():
            value = values.get(key)
            over = value is not None and value >= limits[key]
            label.text = "-" if value is None else f"{value:.0f} %"
            bar.value = 0 if value is None else min(value, 100) / 100
            bar.props(f"color={'warning' if over else 'primary'}")
            minibars[key].style(f"height:{0 if value is None else min(value, 100):.0f}%")
            minibars[key].classes(replace="over" if over else "")

    live()
    ui.timer(LIVE_EVERY, live)

    ui.sub_pages(ROUTES).classes("w-full")
