"""The overview: every model's configs, the best per suite and test, the most balanced."""

from nicegui import run, ui

from .. import app, overview
from . import style, theme
from .shared import MAX_OTHERS, SAVE_PNG, SUMMARY_BADGES, _echart, _line, _num, _overlay, _series

MORE_COLOURS = ("#7b61c4", "#d14d8f", "#0f8b8d", "#8a6d3b", "#5f6368")  # after the theme's series
# (field, header, align, tooltip): the columns after the suites
OVERVIEW_COLUMNS = [
    ("balanced", "Balanced", "right", "The balanced score, 0-100: quality, speed and memory mixed by the weights "
                                      "above. Blank when the config misses a suite in view. \"frontier\": no other "
                                      "config is at least as good on all of them and better on one."),
    ("quality", "Quality", "right", "The mean score over the quality and sessions suites in view, in %."),
    ("decode", "Decode", "right", "Writing speed: tokens per second the model writes, at the 4k-token prompt "
                                  "(the speed suite's median)."),
    ("prefill", "Prefill", "right", "Reading speed: tokens per second the model reads the prompt, at the 4k-token "
                                    "prompt."),
    ("vram", "VRAM", "right", "The graphics card's memory at its peak, GiB."),
    ("ram", "RAM +", "right", "How much more RAM the PC used during the run than just before it, GiB."),
    ("commit", "Commit +", "right", "How much more memory Windows promised to programs (RAM + page file) during the "
                                    "run, GiB."),
    ("needs", "Needs", "right", "What the config needs in all: VRAM peak + RAM added + commit added, GiB. Less is "
                                "better in the balanced score."),
]
COLUMN_GROUPS = {"suites": "suites", "speed": "speed", "memory": "memory"}
GROUP_OF = {"decode": "speed", "prefill": "speed", "vram": "memory", "ram": "memory", "commit": "memory",
            "needs": "memory"}
WEIGHT_LABELS = {"quality": "quality (mean score)", "speed": "speed (decode and prefill at 4k)",
                 "needs": "needs (less memory is better)"}
BEST_WORDS = {"better": "a real lead", "no difference": "inside the noise: no real lead",
              "too few pairs": "too few repeats to tell", "only one config": "the only config that ran it",
              "no paired test": "one score per run: no test of the gap"}
SUITE_CELL_FORMAT = {"speed": "v => v == null ? '-' : typeof v === 'string' ? v : v.toFixed(1) + ' tok/s'",
                     "quality": "v => v == null ? '-' : typeof v === 'string' ? v : v.toFixed(0) + ' %'"}
SUITE_CELL_FORMAT["sessions"] = SUITE_CELL_FORMAT["quality"]  # the share of hidden tests passing
SUITE_CELL_FORMAT["brain"] = SUITE_CELL_FORMAT["quality"]  # the share of the brain's cases passed
SUITE_TIPS = {"speed": "writing speed (decode tok/s) at the 4k-token prompt",
              "quality": "the share of its samples passed",
              "sessions": "the share of the hidden tests passing at the end",
              "brain": "the share of the brain's cases passed"}

CSS = """
.mb-board td,.mb-board th{white-space:nowrap}
.mb-board .q-table th{padding:6px 10px}
.mb-board .q-table td{padding:5px 10px}
.mb-board .nm{max-width:15rem;overflow:hidden;text-overflow:ellipsis;font-weight:550;line-height:1.3}
.mb-board .sub2{max-width:15rem;overflow:hidden;text-overflow:ellipsis;font-size:12px;color:var(--text-3);
  line-height:1.3}
.mb-board .q-table th:first-child,.mb-board .q-table td:first-child{position:sticky;left:0;z-index:2;
  width:44px;min-width:44px;max-width:44px;background:var(--surface)}
.mb-board .q-table th:nth-child(2),.mb-board .q-table td:nth-child(2){position:sticky;left:44px;z-index:2;
  background:var(--surface);box-shadow:inset -1px 0 0 var(--border)}
.mb-board .q-table tbody tr:hover>td:first-child,.mb-board .q-table tbody tr:hover>td:nth-child(2){
  background:color-mix(in srgb,var(--text) 3%,var(--surface))}
.mb-board .muted{color:var(--text-3)}
.mb-weights{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px 28px;width:100%}
.mb-filters{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;width:100%}
@media (max-width:1100px){.mb-filters{grid-template-columns:repeat(2,minmax(0,1fr))}}
.mb-best{display:grid;grid-template-columns:minmax(9rem,max-content) max-content minmax(0,1fr) max-content;
  column-gap:14px;row-gap:6px;align-items:baseline;width:100%}
.mb-best .t{font-size:13px;color:var(--text-2)}
.mb-best .t.top{font-weight:650;color:var(--text)}
.mb-best .x{font-size:13px;min-width:0}
.mb-best .mb-pill{justify-self:start}
.mb-charts{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;width:100%}
@media (max-width:1200px){.mb-charts{grid-template-columns:minmax(0,1fr)}}
"""

BODY_CELL = """<q-td :props="props" :class="props.value === 'other settings' || props.value == null ||
    props.value === '-' ? 'muted' : ''">{{ props.value == null || props.value === '' ? '-' : props.value }}</q-td>"""
HEADER_CELL = """<q-th :props="props">{{ props.col.label }}<q-tooltip v-if="props.col.tip" max-width="22rem">
    {{ props.col.tip }}</q-tooltip></q-th>"""
NAME_CELL = """<q-td :props="props"><div class="nm" :title="props.row.model">{{ props.row.model }}</div>
    <div class="sub2" :title="props.row.config">{{ props.row.config }}</div></q-td>"""
SERVER_CELL = """<q-td :props="props"><div class="nm" :title="props.row.server">{{ props.row.server }}</div>
    <div class="sub2" :title="props.row.machine">{{ props.row.machine }}</div></q-td>"""
BALANCED_CELL = """<q-td :props="props"><span v-if="props.row.frontier" class="mb-pill primary q-mr-xs">frontier
    <q-tooltip>On the frontier: no other config is at least as good on all of the weighed parts and better on one
    </q-tooltip></span>{{ props.value == null ? '-' : props.value.toFixed(1) }}</q-td>"""
LINKS_CELL = """<q-td :props="props">
    <q-btn flat dense no-caps size="sm" icon-right="expand_more"
           :label="props.row.runs.length + (props.row.runs.length == 1 ? ' run' : ' runs')">
      <q-menu><q-list dense style="min-width:15rem">
        <q-item-label header>Its runs</q-item-label>
        <q-item v-for="r in props.row.runs" :key="r.id" clickable tag="a" :href="'/run/' + r.id">
          <q-item-section>#{{ r.id }} · {{ r.suite }}</q-item-section></q-item>
        <template v-if="props.row.compare.length">
          <q-separator />
          <q-item-label header>Compare with the top config in</q-item-label>
          <q-item v-for="c in props.row.compare" :key="c.suite" clickable tag="a" :href="'/compare/' + c.ids">
            <q-item-section>{{ c.suite }}</q-item-section></q-item>
        </template>
      </q-list></q-menu></q-btn></q-td>"""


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


def _columns(suites, groups):
    """The table's columns: the config, its server, the suites, the balanced score, speed and memory; each header
    with its tooltip."""
    columns = [{"name": "model", "label": "Model · config", "field": "model", "align": "left", "sortable": True,
                "tip": "The model and its config: a profile, or the server, ctx and flags a run was queued with."},
               {"name": "server", "label": "Server · machine", "field": "server", "align": "left", "sortable": True,
                "tip": "The inference server it ran on, and the PC."}]
    if "suites" in groups:
        columns += [{"name": f"suite{i}", "label": s["name"], "field": f"suite{i}", "align": "right",
                     "sortable": True, ":format": SUITE_CELL_FORMAT[s["kind"]],
                     "tip": f"The {s['name']} suite: {SUITE_TIPS.get(s['kind'], 'its score')}. \"other settings\": "
                            "this config ran it only in another version of the suite (other tests, limits or "
                            "lengths)."} for i, s in enumerate(suites)]
    columns += [{"name": f, "label": h, "field": f, "align": a, "sortable": True, "tip": tip}
                for f, h, a, tip in OVERVIEW_COLUMNS if GROUP_OF.get(f, "always") in (*groups, "always")]
    columns.append({"name": "links", "label": "Runs", "field": "runs", "align": "left",
                    "tip": "Its runs, and a Compare link against the top config of each suite."})
    return columns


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


def _bar_label():
    """Value labels on bars in the page's ink, without ECharts' outline."""
    return {"show": True, "position": "top", "fontSize": 11, "color": theme.current()["text-2"],
            "textBorderWidth": 0}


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
        "title": {"text": "Quality against writing speed", "textStyle": {"fontSize": 13}},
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
        "title": {"text": f"{bar['suite']} ({'decode tok/s @4k' if speed else 'score %'})",
                  "textStyle": {"fontSize": 13}}, "animation": False, "toolbox": SAVE_PNG,
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"left": 50, "right": 20, "top": 45, "bottom": 50},
        "xAxis": {"type": "category", "data": [f"{m}\n{c}" for m, c in zip(bar["models"], bar["configs"],
                                                                             strict=True)],
                  "axisLabel": {"interval": 0, "width": max(56, 330 // max(len(bar["models"]), 1)),
                                "overflow": "truncate", "fontSize": 11}},
        "yAxis": {"type": "value", "min": 0, **({} if speed else {"max": 100})},
        "series": [{"type": "bar", "name": bar["suite"], "label": _bar_label(), "barMaxWidth": 60,
                    "data": [{"value": round(v, 1), "itemStyle": {"color": colours.get(m)}}
                             for m, v in zip(bar["models"], bar["values"], strict=True)]}],
    }).classes("w-full h-64")


def _how_it_works():
    with ui.expansion("How the overview works", icon="help_outline").classes("w-full"):
        with ui.column().classes("gap-2 mb-hint"):
            ui.label("A config is a profile, or the server, ctx and flags a run was queued with. Each row is a model "
                     "with one config on one machine, showing its latest finished run per suite.")
            ui.label("Runs sit side by side only when they ran the same version of a suite (the same tests, limits "
                     "and lengths). A config that ran a suite only with other settings shows \"other settings\" "
                     "there.")
            ui.label("The balanced score (0-100) mixes three parts by the weights you set: quality (the mean score), "
                     "speed (decode and prefill at the 4k prompt, scaled to the fastest on the page) and needs (the "
                     "memory it takes, the least on the page scores best). A config that misses a suite in view has "
                     "no balanced score; filter by suite to rank those.")
            ui.label("On the frontier: no other config is at least as good on every weighed part and better on one. "
                     "These are the configs worth choosing between; everything else is beaten by one of them.")


async def overview_page():
    """Every model x config x machine with its suite results, speed, memory and balanced score; the best config per
    suite and test and whether its lead is real; charts. The weights stay as the owner leaves them."""
    ui.add_css(CSS)
    page = ui.column().classes("mb-page")
    with page:
        style.header("Overview", "Every model with each config on each machine, side by side: the best config per "
                                 "suite, and the best all-rounder.")
    here = await run.io_bound(overview.this_machine)
    with app.store() as s:
        data = overview.build(s)
        weights = {**overview.DEFAULT_WEIGHTS, **(s.setting("overview_weights") or {})}
    units = data["units"]
    palette = (*_series(), *MORE_COLOURS)  # a model keeps its colour per page
    colours = {m: palette[i % len(palette)] for i, m in enumerate(sorted({u["model"] for u in units}))}

    with page:
        if not units:
            with style.card():
                style.empty("insights", "No finished suite runs yet: queue some on the Queue or Profiles page.")
            return
        _how_it_works()
        machines = sorted({u["machine"] for u in units})
        style.section("Filter and weigh")
        with style.card():
            with ui.element("div").classes("mb-filters"):
                models = ui.select(sorted(colours), label="model", multiple=True).props(
                    "use-chips clearable").classes("w-full")
                servers = ui.select(sorted({u["server"] for u in units}), label="server", multiple=True).props(
                    "use-chips clearable").classes("w-full")
                machine_filter = ui.select(machines, label="machine", multiple=True,
                                           value=[here] if here in machines else []).props(
                    "use-chips clearable").classes("w-full").mark("overview-machine")
                suite_filter = ui.select([s["name"] for s in data["suites"]], label="suite", multiple=True).props(
                    "use-chips clearable").classes("w-full")
            ui.separator()
            with ui.column().classes("gap-0"):
                ui.label("Balanced score weights").classes("text-sm font-medium")
                style.hint("How much each part counts in the Balanced column (0 leaves it out). The table re-ranks "
                           "when you let go of a slider, and the weights are kept for next time.")
            sliders = {}
            with ui.element("div").classes("mb-weights"):
                for name, label in WEIGHT_LABELS.items():
                    with ui.column().classes("gap-0"):
                        with ui.row().classes("w-full items-baseline no-wrap gap-2"):
                            ui.label(label.split(" (")[0].capitalize()).classes("text-sm")
                            ui.label("(" + label.split(" (")[1]).classes("mb-small")
                            ui.space()
                            value = ui.label().classes("mb-mono")
                        sliders[name] = ui.slider(min=0, max=5, step=0.5, value=weights[name]).props(
                            "label").mark(f"overview-weight-{name}")
                        value.bind_text_from(sliders[name], "value", lambda v: f"× {v:g}")
        ranked_box, per_suite_box = ui.column().classes("w-full gap-0"), ui.column().classes("w-full gap-0")
    shown = {"groups": list(COLUMN_GROUPS)}

    def page_view():
        return overview.view(data, {k: sl.value for k, sl in sliders.items()}, models=models.value or (),
                             servers=servers.value or (), machines=machine_filter.value or (),
                             suites=suite_filter.value or ())

    @ui.refreshable
    def ranked():
        view = page_view()
        suites = view["suites"]
        ranked_on = ", ".join(WEIGHT_LABELS[c].split(" (")[0] for c in view["components"]) or "nothing yet"
        style.section("Leaderboard")
        style.hint(f"Best balanced first; balanced weighs {ranked_on}. Hover a column name for what it measures; "
                   "click it to sort. Tick configs to compare them in one suite.")
        with ui.row().classes("w-full items-end gap-3 mt-2 mb-2"):
            columns_in = ui.select(COLUMN_GROUPS, label="columns", multiple=True, value=shown["groups"]).props(
                "use-chips").classes("min-w-[16rem]")
            ui.space()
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

            ui.button("Compare ticked configs", icon="compare_arrows", on_click=compare_ticked).mark(
                "overview-compare")
        with ui.element("div").classes("mb-board w-full"):
            table = ui.table(columns=_columns(suites, shown["groups"]),
                             rows=[_overview_row(r, suites, here) for r in view["rows"]], row_key="key",
                             selection="multiple", pagination={"rowsPerPage": 50}).props("dense").classes(
                "w-full").mark("overview-table")
        table.add_slot("header-cell", HEADER_CELL)
        table.add_slot("body-cell", BODY_CELL)
        table.add_slot("body-cell-model", NAME_CELL)
        table.add_slot("body-cell-server", SERVER_CELL)
        table.add_slot("body-cell-balanced", BALANCED_CELL)
        table.add_slot("body-cell-links", LINKS_CELL)

        def regroup():
            shown["groups"] = [g for g in COLUMN_GROUPS if g in (columns_in.value or ())]
            table.columns = _columns(suites, shown["groups"])
        columns_in.on_value_change(regroup)

        charts = overview.charts(view)
        if charts["scatter"]:
            style.section("Quality against speed")
            style.hint("Each dot is a config, coloured by model: right is faster writing, up is a higher quality "
                       "score, and a bigger dot needs more memory. The dashed line joins the configs nothing beats on "
                       "both speed and quality; the best trade-offs lie on it.")
            with style.card().classes("mt-2"):
                _scatter_chart(charts["scatter"], charts["frontier"], colours)

    @ui.refreshable
    def per_suite():
        view = page_view()
        with app.store() as s:
            best = overview.best_for(s, view)
        charts = overview.charts(view)
        style.section("Best for")
        style.hint("Per suite and per test, the top config and its lead over the next one. \"A real lead\" means the "
                   "repeats or the paired samples agree on it (Compare's 95 % interval); \"inside the noise\" means "
                   "the next config may be as good. Compare opens the two with the runner-up as the reference run.")
        with ui.column().classes("w-full gap-2 mt-2"):
            for suite in view["suites"]:
                entries = [b for b in best if b["suite"] == suite["name"]]
                if entries:
                    _best_card(suite, entries)
        if charts["bars"]:
            style.section("Each model's best config per suite")
            style.hint("Per suite, the best config of each model: one bar per model, in its colour.")
            with ui.element("div").classes("mb-charts mt-2"):
                for bar in charts["bars"]:
                    if bar["models"]:
                        with style.card():
                            _best_bars(bar, colours)
        if charts["by_ctx"]:
            style.section("Writing speed by prompt size")
            style.hint("Per model, its fastest config at the 4k prompt: how its writing speed holds up as the prompt "
                       "grows (the speed suite's median per prompt size).")
            with style.card().classes("mt-2"):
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
    with ranked_box:
        ranked()
    with per_suite_box:
        per_suite()


def _best_card(suite, entries):
    """A suite's winner on top, then each test's in a fold: the config, whether its lead is real, a Compare link."""
    top = [e for e in entries if e["test"] is None]
    tests = [e for e in entries if e["test"] is not None]
    with ui.column().classes("mb-card gap-2").mark(f"best-{suite['name']}"):
        with ui.element("div").classes("mb-best"):
            for entry in top:
                _best_line(entry, suite["name"], True)
        if tests:
            with ui.expansion(f"Per test ({len(tests)})").props("dense").classes("w-full"):
                with ui.element("div").classes("mb-best q-pa-sm"):
                    for entry in tests:
                        _best_line(entry, entry["test"], False)


def _best_line(entry, name, top):
    colour, word = SUMMARY_BADGES.get(entry["verdict"], ("grey-6", entry["verdict"]))
    ui.label(name).classes("t" + (" top" if top else ""))
    style.pill(BEST_WORDS.get(entry["verdict"], word), colour)
    ui.label(_best_text(entry)).classes("x")
    if entry["compare"]:
        ui.link("Compare →", f"/compare/{','.join(map(str, entry['compare']))}").classes("mb-more")
    else:
        ui.label("")
