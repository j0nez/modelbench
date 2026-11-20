"""The overview: every model's configs, the best per suite and test, the most balanced."""

from nicegui import run, ui

from .. import app, overview
from .shared import MAX_OTHERS, SAVE_PNG, SUMMARY_BADGES, _echart, _line, _num, _overlay, _section, _series

MORE_COLOURS = ("#7b61c4", "#d14d8f", "#0f8b8d", "#8a6d3b", "#5f6368")  # after the theme's series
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
              "too few pairs": "too few repeats to tell", "only one config": "the only config that ran it",
              "no paired test": "one score per run: no test of the gap"}
SUITE_CELL_FORMAT = {"speed": "v => v == null ? '-' : typeof v === 'string' ? v : v.toFixed(1) + ' tok/s'",
                     "quality": "v => v == null ? '-' : typeof v === 'string' ? v : v.toFixed(0) + ' %'"}
SUITE_CELL_FORMAT["sessions"] = SUITE_CELL_FORMAT["quality"]  # the share of hidden tests passing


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
    palette = (*_series(), *MORE_COLOURS)  # a model keeps its colour per page
    colours = {m: palette[i % len(palette)] for i, m in enumerate(sorted({u["model"] for u in units}))}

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
                 "reference run.")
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
