"""The machine, live: the System page."""

from nicegui import run, ui

from .. import app, hwinfo, telemetry, views
from . import style
from .shared import HWINFO_HINT, LiveChart, _fmt


def _machine_probe():
    with app.store() as s:
        pattern = hwinfo.configured(s)
    return telemetry.Probe(hwinfo_pattern=pattern)


MONITOR = telemetry.Monitor(probe=_machine_probe)

# the memory meters the sidebar and Home show: (key, label, the setting that holds its limit, the limit without one)
METERS = (("ram", "RAM", "ram_limit_pct", 85), ("vram", "VRAM", None, 95), ("commit", "Commit", "commit_limit_pct", 90))


def memory_pct(reading):
    """RAM, VRAM, commit and GPU load in % from one telemetry reading (None where it has none)."""
    used, total = reading.get("gpu_used_mib"), reading.get("gpu_total_mib")
    return {"ram": reading.get("ram_pct"), "commit": reading.get("commit_pct"), "gpu": reading.get("gpu_util_pct"),
            "vram": 100 * used / total if used is not None and total else None}


def meter_limits(store):
    """Each meter's limit in %, from its setting where it has one: past it the bar turns amber."""
    return {key: store.setting(setting, default) if setting else default for key, _, setting, default in METERS}

# (group, icon, [(label, field, unit, scale, what it is)])
SYSTEM_TILES = [
    ("CPU", "memory", [
        ("Load", "cpu_pct", "%", 1, "How busy the processor is, all cores together."),
        ("Temperature", "cpu_temp_c", "°C", 1, "CPU package temperature, from HWiNFO's log."),
        ("Package power", "cpu_power_w", "W", 1, "What the whole CPU package draws, from HWiNFO's log."),
        ("Clock (average)", "cpu_clock_mhz", "MHz", 1, "The cores' average clock, from HWiNFO's log.")]),
    ("GPU", "developer_board", [
        ("Load", "gpu_util_pct", "%", 1, "How busy the graphics card's cores are."),
        ("Temperature", "gpu_temp_c", "°C", 1, "The graphics chip's temperature."),
        ("Power", "gpu_power_w", "W", 1, "What the graphics card draws."),
        ("Core clock", "gpu_clock_mhz", "MHz", 1, "The graphics cores' clock."),
        ("Memory clock", "gpu_mem_clock_mhz", "MHz", 1, "The clock of the card's memory (VRAM)."),
        ("VRAM used", "gpu_used_mib", "GiB", 1 / 1024, "Graphics memory in use, by every program; a model's layers "
                                                       "and KV cache live here when they fit.")]),
    ("Memory", "sd_card", [
        ("RAM", "ram_pct", "%", 1, "Physical memory in use. A run is aborted at the RAM limit (Settings)."),
        ("RAM used", "ram_used_mib", "GiB", 1 / 1024, "Physical memory in use, in GiB."),
        ("Commit", "commit_pct", "%", 1, "Memory promised to programs (RAM + page file) as a share of the commit "
                                         "limit. At 100 % allocations fail; a run is aborted at the commit limit "
                                         "(Settings)."),
        ("Committed", "commit_mib", "GiB", 1 / 1024, "Memory promised to programs, in GiB.")]),
]
SYSTEM_CHARTS = {
    "temp": ("Temperatures", "°C", [("GPU", "°C", "gpu_temp_c"), ("CPU", "°C", "cpu_temp_c")]),
    "load": ("Load", "%", [("GPU", "%", "gpu_util_pct"), ("CPU", "%", "cpu_pct")]),
    "power": ("Power", "W", [("GPU", "W", "gpu_power_w"), ("CPU package", "W", "cpu_power_w")]),
    "memory": ("RAM and commit", "%", [("RAM", "%", "ram_pct"), ("commit", "%", "commit_pct")]),
    "clock": ("Clocks", "MHz", [("GPU core", "MHz", "gpu_clock_mhz"), ("CPU avg", "MHz", "cpu_clock_mhz")]),
    "vram": ("VRAM", "MiB", [("card", "MiB", "gpu_used_mib")]),
}

CSS = """
.mb-sysgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:16px;width:100%;
  align-items:stretch}
.mb-sysgrid>*{min-width:0}
.mb-sysgroup{padding:0!important;gap:0!important;overflow:hidden}
.mb-sysgroup .gh{display:flex;align-items:center;gap:8px;padding:11px 14px;border-bottom:1px solid var(--border);
  font-weight:600;width:100%}
.mb-sysgroup .gh .q-icon{color:var(--text-3)}
.mb-systiles{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1px;background:var(--border);width:100%;
  flex:1 1 auto}
.mb-systile{background:var(--surface);padding:10px 14px 11px;min-width:0}
.mb-systile .k{font-size:12px;color:var(--text-3);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
  cursor:help}
.mb-systile .kr{display:flex;align-items:baseline;gap:6px;min-width:0}
.mb-systile .lim{font-size:11px;color:var(--text-3);white-space:nowrap;margin-left:auto}
.mb-systile .v{font-size:22px;font-weight:650;letter-spacing:-.02em;font-variant-numeric:tabular-nums;
  line-height:1.3;white-space:nowrap}
.mb-systile .v.over{color:var(--warn)}
.mb-systile .r{font-size:11.5px;color:var(--text-3);font-variant-numeric:tabular-nums;min-height:16px;
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.mb-sysnote{display:flex;align-items:flex-start;gap:8px;padding:9px 12px;border:1px solid var(--border);
  border-radius:8px;background:var(--sunken);color:var(--text-2);font-size:12.5px;line-height:1.5;width:100%;
  margin-top:12px}
.mb-sysnote .q-icon{color:var(--warn);margin-top:1px}
.mb-syscharts{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr));gap:16px;width:100%}
.mb-syscharts>*{min-width:0}
"""


def _points(readings, field):
    return [[round(r["t"] * 1000), round(r[field], 1)] for r in readings if r.get(field) is not None]


def system_page():
    ui.add_css(CSS)
    MONITOR.watch()
    with app.store() as s:
        limits = (s.setting("ram_limit_pct", 85), s.setting("commit_limit_pct", 90))
        pattern = hwinfo.configured(s)
    tile_limits = {"ram_pct": limits[0], "commit_pct": limits[1]}
    tiles = {}
    with ui.column().classes("mb-page"):
        style.header("System", "This PC now, read every second: the same readings a run stores in its telemetry, "
                               "so you can see what a benchmark will start from.")
        style.section("Now")
        with ui.element("div").classes("mb-sysgrid"):
            for group, icon, items in SYSTEM_TILES:
                with ui.column().classes("mb-card mb-sysgroup"):
                    with ui.element("div").classes("gh"):
                        ui.icon(icon, size="18px")
                        ui.label(group)
                    with ui.element("div").classes("mb-systiles"):
                        for label, field, unit, scale, about in items:
                            with ui.element("div").classes("mb-systile"):
                                with ui.element("div").classes("kr"):
                                    ui.label(label).classes("k").tooltip(about)
                                    if field in tile_limits:
                                        ui.label(f"limit {tile_limits[field]} %").classes("lim").tooltip(
                                            "A run is aborted here; set in Settings")
                                value = ui.label("-").classes("v").mark(f"tile-{field}")
                                span = ui.label("").classes("r")
                            tiles[field] = (value, span, unit, scale)
        with ui.element("div").classes("mb-sysnote") as hint:
            ui.icon("info", size="17px")
            ui.label(HWINFO_HINT)

        with style.section("History"):
            mode = ui.toggle({"live": "Live", "log": "Since the log started"}, value="live").mark("system-timeline")
        window_min = round(MONITOR.history.maxlen * MONITOR.every / 60)
        style.hint(f"Live: the last {window_min} minutes this page's monitor read, one point a second. Since the log "
                   "started: the whole HWiNFO log, thinned to one point per step with the highest reading in it. "
                   "The dashed red lines are the abort limits from Settings.")
        about = ui.label("").classes("mb-small mt-1").mark("system-timeline-about")
        with ui.element("div").classes("mb-syscharts mt-3"):
            charts = {name: LiveChart(title, [(n, unit) for n, unit, _ in series], y_name,
                                      (("RAM limit", limits[0]), ("commit limit", limits[1])) if name == "memory"
                                      else (), x="time")
                      for name, (title, y_name, series) in SYSTEM_CHARTS.items()}
    for chart in charts.values():  # clock times are wide: fewer of them, none drawn over another
        chart.chart.options["xAxis"].update(splitNumber=4, axisLabel={"hideOverlap": True})
    seen = {"t": 0.0}

    def fill(readings):
        for name, (_, _, series) in SYSTEM_CHARTS.items():
            for i, (_, _, field) in enumerate(series):
                charts[name].replace(i, _points(readings, field))
            charts[name].flush()

    async def show_log():
        if mode.value != "log":
            return
        path, readings, step = await run.io_bound(hwinfo.timeline, pattern)
        if mode.value != "log":  # switched back while the log was read
            return
        if not readings:
            about.text = f"no HWiNFO log with rows matches {pattern}"
        else:
            about.text = (f"{path.name}, from {views.clock(readings[0]['t'])} over "
                          f"{views.duration(readings[-1]['t'] - readings[0]['t'])}: one point per "
                          f"{views.duration(step)}, the highest reading in it")
        fill(readings)

    async def switch():
        if mode.value == "log":
            about.text = "reading the HWiNFO log…"
            await show_log()
        else:
            about.text = ""
            readings = MONITOR.readings()
            seen["t"] = readings[-1]["t"] if readings else 0.0
            fill(readings)

    mode.on_value_change(switch)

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
            limit = tile_limits.get(field)
            value.classes(**({"add": "over"} if limit and now is not None and now >= limit else {"remove": "over"}))
            window = [r[field] * scale for r in readings if r.get(field) is not None]
            span.text = (f"{_fmt(min(window))} – {_fmt(max(window))} over {views.duration(span_s)}"
                         if window and span_s >= 2 else "")
        hint.visible = latest.get("cpu_temp_c") is None
        if mode.value == "log":
            return  # the charts show the log, read on its own timer
        for name, (_, _, series) in SYSTEM_CHARTS.items():
            for i, (_, _, field) in enumerate(series):
                charts[name].extend(i, _points(new, field), keep=MONITOR.history.maxlen)
            charts[name].flush()

    ui.timer(1.0, tick, immediate=True)
    ui.timer(30.0, show_log)  # what HWiNFO appended since
