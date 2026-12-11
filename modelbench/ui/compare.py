"""Comparing runs: speed and quality deltas against a reference run, with their charts."""

from nicegui import ui

from .. import app, compare
from ..quality import datasets as quality_tests
from . import style, theme
from .shared import (
    DEPTH_ABOUT,
    MAX_OTHERS,
    QUALITY_ABOUT,
    SAVE_PNG,
    SCORE_TINTS,
    SUMMARY_BADGES,
    VERDICT_COLOURS,
    _depth_heatmap,
    _echart,
    _line,
    _num,
    _overlay,
    _series,
    _speed_about,
    _test_list,
)

DELTA_COLUMNS = ("run", "prompt", "metric", "reference run", "this run", "delta", "%", "95 % interval", "pairs",
                 "verdict")

CSS = """
.mb-pick{display:grid;grid-template-columns:minmax(14rem,1fr) minmax(18rem,1.6fr) auto;gap:12px;align-items:end;
  width:100%}
@media (max-width:1100px){.mb-pick{grid-template-columns:minmax(0,1fr)}}
.mb-pick input::placeholder{color:var(--text-3);opacity:1}
.mb-runs{display:grid;grid-template-columns:repeat(auto-fill,minmax(17rem,1fr));gap:10px;width:100%;margin-top:14px}
.mb-run{border:1px solid var(--border);background:var(--surface);border-radius:8px;padding:10px 12px;min-width:0}
.mb-run .sw{display:inline-block;width:12px;height:12px;border-radius:3px;flex:none}
.mb-run .letter{font-weight:700;font-size:15px}
.mb-run a{color:var(--text);text-decoration:none;font-size:13px;overflow-wrap:anywhere}
.mb-run a:hover{color:var(--accent)}
.mb-note{display:flex;gap:8px;align-items:flex-start;width:100%;margin-top:8px;padding:8px 12px;border-radius:8px;
  border:1px solid color-mix(in srgb,var(--warn) 40%,transparent);
  background:color-mix(in srgb,var(--warn) 8%,transparent);font-size:13px;line-height:1.5}
.mb-note .q-icon{color:var(--warn);margin-top:2px}
.mb-sum{display:grid;grid-template-columns:max-content max-content minmax(0,1fr);column-gap:14px;row-gap:6px;
  align-items:baseline}
.mb-sum .t{font-size:13px;font-weight:550}
.mb-sum .x{font-size:13px;color:var(--text-2)}
.mb-sum .mb-pill,.mb-best .mb-pill{justify-self:start}
.mb-charts{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;width:100%}
@media (max-width:1200px){.mb-charts{grid-template-columns:minmax(0,1fr)}}
.mb-qgrid{display:grid;gap:4px;width:100%}
.mb-qgrid .h{font-size:12px;font-weight:650;color:var(--text-2);display:flex;gap:6px;align-items:center;min-width:0;
  padding:0 2px 4px}
.mb-qgrid .cell{border-radius:6px;display:flex;flex-direction:column;align-items:center;justify-content:center;
  padding:4px 0}
.mb-setup{display:grid;column-gap:24px;row-gap:2px;font-size:13px;width:100%}
.mb-setup .h{font-weight:650}
.mb-setup .d{color:var(--warn);font-weight:600}
.mb-about .q-tab-panel{padding:14px 4px 4px}
.mb-about .mb-kv>.k{color:var(--text);font-weight:550;font-size:13px}
"""


def _delta_row(name, d):
    digits = 0 if d["metric"].endswith("_mib") else 2 if d["metric"].startswith("itl") else 1
    return {"run": name, "prompt": d["rung"] or "-", "metric": d["metric"], "reference run": _num(d["base"], digits),
            "this run": _num(d["other"], digits), "delta": _num(d["delta"], digits),
            "%": None if d["pct"] is None else f"{d['pct']:+.1f}",
            "95 % interval": f"{d['ci'][0]:+.{digits}f} .. {d['ci'][1]:+.{digits}f}" if d["ci"] else "-",
            "pairs": d["pairs"], "verdict": d["verdict"]}


QUALITY_DELTA_COLUMNS = ("run", "test", "metric", "reference run", "this run", "delta", "95 % interval", "pairs",
                         "verdict")


def _quality_delta_row(name, d):
    return {"run": name, "test": d["test"], "metric": d["metric"], "reference run": _num(d["base"], 3),
            "this run": _num(d["other"], 3), "delta": _num(d["delta"], 3),
            "95 % interval": f"{d['ci'][0]:+.3f} .. {d['ci'][1]:+.3f}" if d["ci"] else "-", "pairs": d["pairs"],
            "verdict": d["verdict"]}


def _delta_table(rows, columns=DELTA_COLUMNS):
    table = ui.table(columns=[{"name": c, "label": c, "field": c, "align": "left"} for c in columns],
                     rows=rows).props("dense").classes("w-full")
    colours = ", ".join(f"{k}: '{v}'" for k, v in VERDICT_COLOURS.items())
    table.add_slot("body-cell-verdict", f"""<q-td :props="props">
        <span :class="'mb-pill ' + (({{{colours}}})[props.value] || 'grey')">{{{{ props.value }}}}</span></q-td>""")
    return table


def _bars(title, categories, names, values, y_name, digits=0):
    """Grouped bars from 0, a group per category and a bar per run in the run's colour, each bar's value on top:
    `values[i]` is run i's value per category (None where it has none)."""
    label = {"show": True, "position": "top", "fontSize": 11, "color": theme.current()["text-2"], "textBorderWidth": 0}
    return _echart({
        "title": {"text": title, "textStyle": {"fontSize": 13}}, "animation": False,
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "legend": {"type": "scroll", "bottom": 0, "textStyle": {"width": 150 if len(names) > 1 else 400,
                                                                "overflow": "truncate"}},
        "toolbox": SAVE_PNG, "grid": {"left": 60, "right": 20, "top": 45, "bottom": 60},
        "xAxis": {"type": "category", "data": categories, "axisLabel": {"interval": 0, "fontSize": 11}},
        "yAxis": {"type": "value", "name": y_name, "min": 0},
        "series": [{"name": n, "type": "bar", "data": [None if v is None else round(v, digits) for v in vs],
                    "label": label, "barMaxWidth": 70}
                   for n, vs in zip(names, values, strict=True)],
    }).classes("w-full h-72")


def _rung_values(run, metric, key="p50"):
    """{prompt size: the metric's percentile} of a speed run."""
    return {r["rung"]: (r.get(metric) or {}).get(key) for r in (run.get("result") or {}).get("rungs") or []}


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
    ("reference run", "the run every other run is measured against: its numbers are the 0 of every difference"),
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


def _swatch(i):
    ui.element("span").classes("sw").style(f"background:{_series()[i]};display:inline-block;width:12px;"
                                           "height:12px;border-radius:3px;flex:none")


def _run_card(letter, i, run_id, name, kind, reference):
    with ui.column().classes("mb-run gap-1"):
        with ui.row().classes("items-center gap-2 no-wrap"):
            _swatch(i)
            ui.label(letter).classes("letter")
            if reference:
                style.pill("reference run", "primary")
            style.pill(kind)
        ui.link(name, f"/run/{run_id}")


def _note(text, marker=None):
    with ui.element("div").classes("mb-note") as box:
        ui.icon("info", size="16px")
        ui.label(text)
    if marker:
        box.mark(marker)


def compare_page(ids: str = ""):
    """A reference run and 1-3 runs on one page: the short answer, then speed, memory and quality, each with what it
    measures; the full numbers, then what the tests do and a glossary, folded, at the end."""
    ui.add_css(CSS)
    chosen = list(dict.fromkeys(int(i) for i in ids.split(",") if i.strip().isdigit()))  # the reference run once
    with app.store() as s:
        listed = s.runs(limit=1000)
        picked_runs = s.runs(ids=chosen) if chosen else []
    sessions_runs = {r["id"] for r in [*listed, *picked_runs] if compare.is_sessions(r)}
    candidates = {r["id"]: compare.label(r) + (" [sessions]" if r["id"] in sessions_runs else "") for r in listed
                  if (r["result"] or {}).get("rungs") or (r["result"] or {}).get("tests") or r["id"] in sessions_runs}
    every_sessions = bool(chosen) and set(chosen) <= sessions_runs  # workflow variants side by side (ticket 04)
    most = compare.MAX_SESSIONS_RUNS if every_sessions else MAX_OTHERS + 1
    dropped, chosen = chosen[most:], chosen[:most]
    known = {r["id"] for r in picked_runs}
    with ui.column().classes("mb-page"):
        actions = style.header("Compare", "Set runs side by side against a reference run: speed, memory and quality, "
                                          "and which differences are real.")
        with style.card():
            with ui.element("div").classes("mb-pick"):
                with ui.column().classes("gap-1 min-w-0"):
                    ui.label("Reference run (A)").classes("mb-lab")
                    base = ui.select(candidates, with_input=True,
                                     value=chosen[0] if chosen[:1] and chosen[0] in candidates else None).props(
                        "placeholder='search runs by id, model or server'").classes("w-full")
                with ui.column().classes("gap-1 min-w-0"):
                    ui.label("Runs to compare (B, C, D)").classes("mb-lab")
                    others = ui.select(candidates, multiple=True, with_input=True,
                                       value=[i for i in chosen[1:] if i in candidates]).props(
                        f"use-chips placeholder='1 to {MAX_OTHERS} runs, or more sessions runs'").classes("w-full")

                def go():
                    picked = [i for i in others.value if i != base.value]
                    room = compare.MAX_SESSIONS_RUNS - 1 if {base.value, *picked} <= sessions_runs else MAX_OTHERS
                    if base.value is None or not 1 <= len(picked) <= room:
                        ui.notify(f"choose a reference run and 1 to {room} other runs")
                        return
                    ui.navigate.to(f"/compare/{','.join(map(str, [base.value, *picked]))}")

                ui.button("Compare", icon="compare_arrows", on_click=go)
            style.hint("Pick one run as the reference run and up to three runs to measure against it, or up to "
                       f"{compare.MAX_SESSIONS_RUNS} sessions runs to set their workflow variants side by side. Runs "
                       "of the same suite compare best.")
        if len(chosen) < 2:
            with style.card().classes("mt-3"):
                style.empty("compare_arrows", "Choose a reference run and the runs to set against it, or tick runs "
                                              "on the Results page.")
            _about_tests(None)
            return
        if missing := [i for i in chosen if i not in known]:
            with style.card().classes("mt-3"):
                style.empty("search_off", f"No run {', '.join(map(str, missing))}.")
            return
        if every_sessions:
            _sessions_compare(chosen, dropped)
            return
        _runs_compare(chosen, dropped, actions)


def _runs_compare(chosen, dropped, actions):
    with app.store() as s:
        result = compare.compare(s, chosen[0], chosen[1:])
    if dropped:
        left = ', '.join(map(str, dropped))
        result["notes"].append(f"only {MAX_OTHERS} runs against one reference run: left out {left}")
    runs = [result["base"]["run"], *(o["run"] for o in result["others"])]
    labels = [result["base"]["label"], *(o["label"] for o in result["others"])]
    names = [f"{'ABCD'[i]}: {label}" for i, label in enumerate(labels)]

    with actions:
        stem = f"modelbench-compare-{'-'.join(map(str, chosen))}"
        ui.button("JSON", icon="download", color=None,
                  on_click=lambda: ui.download.content(compare.to_json(result), stem + ".json")).props(
            "outline").tooltip("Every number of this comparison as JSON")
        ui.button("CSV", icon="download", color=None,
                  on_click=lambda: ui.download.content(compare.to_csv(result), stem + ".csv")).props(
            "outline").tooltip("Every difference as CSV; each chart saves itself as PNG")

    with ui.element("div").classes("mb-runs"):
        for i, (run_, label) in enumerate(zip(runs, labels, strict=True)):
            result_ = run_.get("result") or {}
            kind = ("quality run" if result_.get("tests") else "sessions run: one score, nothing paired"
                    if "curve" in result_ else "speed run")
            _run_card("ABCD"[i], i, run_["id"], label, kind, i == 0)
    for note in result["notes"]:
        _note(f"Note: {note}")
    for apart in result["apart"]:
        _note(f"#{apart['run_id']} is left out of the comparison: {apart['reason']}")

    style.section("The short answer")
    style.hint("Each run against the reference run A. \"A real difference\" means the repeats agree on it; \"no real "
               "difference\" means the gap is smaller than the run-to-run noise, so don't read anything into it.")
    with ui.column().classes("w-full gap-2 mt-2"):
        if not result["others"]:
            with style.card():
                style.empty("block", "No run is left to set against A: see the note above. The charts below show A "
                                     "alone.")
        for i, summary in enumerate(compare.summary(result), start=1):
            with style.card().classes("gap-2"):
                with ui.row().classes("items-center gap-2 no-wrap"):
                    _swatch(i)
                    ui.label(f"{names[i]}   against   A").classes("font-medium")
                if not summary["lines"]:
                    style.hint("Nothing to set side by side: these runs share no measurements (a speed run against a "
                               "quality run?).")
                with ui.element("div").classes("mb-sum"):
                    for line in summary["lines"]:
                        colour, word = SUMMARY_BADGES.get(line["verdict"], ("grey-6", line["verdict"]))
                        ui.label(line["topic"]).classes("t")
                        style.pill(word, colour)
                        ui.label(line["text"]).classes("x")

    rungs = sorted({k for r in runs for k in _rung_values(r, "decode_tps")})
    if rungs:
        style.section("Speed")
        style.hint("How fast each run reads a prompt and writes an answer, at each prompt size the suite tried (the "
                   "median of the repeats). Bars start at 0, so bars that look equal are equal.")
        categories = [f"{n:,} token prompt" for n in rungs]
        with ui.element("div").classes("mb-charts mt-2"):
            for metric, title, unit, digits in (
                    ("decode_tps", "Writing speed (decode): higher is better", "tok/s", 1),
                    ("prefill_tps", "Reading speed (prefill): higher is better", "tok/s", 0),
                    ("ttft_ms", "Wait for the first token (TTFT): lower is better", "ms", 0),
                    ("e2e_ms", "Whole answer, start to end: lower is better", "ms", 0)):
                values = [[_rung_values(r, metric).get(n) for n in rungs] for r in runs]
                if any(v is not None for vs in values for v in vs):
                    with style.card():
                        _bars(title, categories, names, values, unit, digits)

    memory_fields = (("gpu_used_mib", "VRAM peak"), ("proc_shared_mib", "spilled to RAM"),
                     ("ram_used_mib_net", "RAM added"), ("commit_mib_net", "commit added"))
    memory = [[(((r.get("result") or {}).get("memory") or {}).get(f) or 0) / 1024 for f, _ in memory_fields]
              for r in runs]
    if any(any(values) for values in memory):
        style.section("Memory")
        style.hint("The most memory each run used. VRAM is the graphics card's; a model that needs more than the card "
                   "has spills into normal RAM and slows down a lot (\"spilled to RAM\" should be 0). \"Added\" is how "
                   "much more the PC used than just before the run. Lower is better everywhere.")
        with style.card().classes("mt-2"):
            _bars("Memory peaks (GiB): lower is better", [t for _, t in memory_fields], names, memory, "GiB", 1)
        with ui.expansion("Memory over time", icon="show_chart").classes("w-full mt-2"):
            with ui.element("div").classes("mb-charts"):
                for field, title in compare.MEMORY_SERIES.items():
                    _overlay(f"{title} (GiB)", "s", "GiB", [
                        _line(n, [[t, round(v / 1024, 2)] for t, v in m[field]], points=False)
                        for n, m in zip(names, result["charts"]["memory"], strict=True)])

    scores = result["charts"]["quality"]
    tests = list(dict.fromkeys(t for q in scores for t in q["tests"]))
    if tests:
        _quality_section(tests, scores, names, result)

    style.section("The full numbers")
    style.hint("The setup of each run and every difference with its interval. Export them with JSON or CSV at the "
               "top of the page; each chart saves itself as PNG with its download icon.")
    with ui.column().classes("w-full gap-2 mt-2"):
        with ui.expansion("Setup of each run (≠ marks a row that differs between the runs)", icon="tune").classes(
                "w-full"):
            with ui.element("div").classes("mb-setup q-pa-sm").style(
                    f"grid-template-columns:max-content repeat({len(names)}, minmax(0,1fr))"):
                ui.label("")
                for name in names:
                    ui.label(name).classes("h")
                for row in result["provenance"]["rows"]:
                    differs = row["field"] in result["provenance"]["differs"]
                    ui.label(("≠ " if differs else "") + row["field"]).classes("d" if differs else "")
                    for value in row["values"]:
                        ui.label("-" if value in (None, "") else str(value)).classes(
                            ("d " if differs else "") + "break-all")
        with ui.expansion("Every speed and memory difference, per prompt size", icon="table_chart").classes("w-full"):
            style.hint("Repeats paired by (prompt size, repetition); the 95 % interval is where the true difference "
                       "likely lies: when it includes 0, the verdict is no difference.")
            _delta_table([_delta_row(o["label"], d) for o in result["others"]
                          for d in (*o["deltas"], *o["run_deltas"])])
        if tests:
            with ui.expansion("Every quality difference, per test", icon="table_chart").classes("w-full"):
                style.hint("Samples paired by (test, sample, epoch).")
                _delta_table([_quality_delta_row(o["label"], d) for o in result["others"] for d in o["quality"]],
                             QUALITY_DELTA_COLUMNS)

    _about_tests(result["base"]["run"])


def _quality_section(tests, scores, names, result):
    style.section("Quality")
    style.hint("The share of each test's samples each run passed: green is all, red none. ▲ or ▼ marks a real "
               "difference from the reference run A; no mark means none that the samples can show. Hover a test "
               "for what it checks.")
    counts = sorted({c["n"] for q in scores for c in q["tests"].values() if c.get("n")})
    if counts and counts[0] < 10:
        _note(f"Only {counts[0]} sample{'s' if counts[0] != 1 else ''} per test in at least one run: one sample "
              f"moves a score by {100 / counts[0]:.0f} points, so runs land on the same few values and small gaps are "
              "luck. For a fair comparison raise \"samples per test\" on the Suites page (25 or more) and run again.")
    marks = {}
    for i, other in enumerate(result["others"], start=1):
        for d in other["quality"]:
            if d["metric"] == "score" and d["verdict"] in ("better", "worse"):
                marks[(i, d["test"])] = "▲" if d["verdict"] == "better" else "▼"
    with style.card().classes("mt-2"):
        with ui.element("div").classes("mb-qgrid").style(
                f"grid-template-columns:minmax(14rem, 2fr) repeat({len(names)}, minmax(7rem, 1fr))"):
            ui.label("test").classes("h")
            for i, name in enumerate(names):
                with ui.element("div").classes("h"):
                    _swatch(i)
                    ui.label(name).classes("ellipsis").tooltip(name)
            for test in tests:
                title, about = quality_tests.about(test)
                with ui.column().classes("gap-0 py-1"):
                    ui.label(title).classes("text-sm font-medium")
                    ui.label(test).classes("mb-mono mb-small")
                    ui.tooltip(about).classes("text-sm max-w-[30rem]")
                for i, q in enumerate(scores):
                    cell = q["tests"].get(test)
                    if not cell or cell.get("score") is None:
                        ui.label("not run").classes("mb-small self-center text-center")
                        continue
                    with ui.element("div").classes("cell").style(f"background:{_tint(cell['score'])}"):
                        ui.label(f"{100 * cell['score']:.0f} % {marks.get((i, test), '')}".strip()).classes(
                            "text-base font-medium")
                        if cell.get("n"):
                            ui.label(f"{cell.get('passed') or 0:g} of {cell['n']} passed").classes("text-xs")
    grids = [(name, q["depth_grid"]) for name, q in zip(names, scores, strict=True) if q.get("depth_grid")]
    if grids:
        style.section("Recall by depth and length")
        style.hint(DEPTH_ABOUT)
        with ui.element("div").classes("mb-charts mt-2"):
            for name, grid in grids:
                with style.card():
                    _depth_heatmap(name, grid)


def _about_tests(run):
    """What the speed and quality suites do, every quality test in a line, and a glossary: folded, in tabs."""
    with ui.expansion("What the benchmarks do, and what the words mean", icon="help_outline",
                      caption="the speed and quality suites, every quality test, and a glossary").classes(
            "w-full mt-6 mb-about"):
        with ui.tabs().classes("w-full") as tabs:
            words = ui.tab("Words")
            speed = ui.tab("Speed suite")
            quality = ui.tab("Quality suites")
            every = ui.tab("Every quality test")
        with ui.tab_panels(tabs, value=words).classes("w-full bg-transparent"):
            with ui.tab_panel(words):
                with ui.element("div").classes("mb-kv"):
                    for word, meaning in GLOSSARY:
                        ui.label(word).classes("k")
                        ui.label(meaning).classes("v text-sm")
            with ui.tab_panel(speed):
                ui.label(_speed_about(run or {})).classes("mb-hint")
            with ui.tab_panel(quality):
                ui.label(QUALITY_ABOUT).classes("mb-hint")
            with ui.tab_panel(every):
                _test_list(quality_tests.tests())


SESSIONS_VERDICTS = {"reference": ("primary", "reference run"), "better": ("positive", "better"),
                     "worse": ("negative", "worse"), "no difference": ("grey-6", "no real difference"),
                     "too few runs": ("grey-6", "too few runs to tell")}


def _pct(value):
    return "-" if value is None else f"{100 * value:.0f} %"


def _sessions_compare(chosen, dropped):
    """Sessions runs as workflow variants (agentic ticket 04): the settings that differ on top; per variant the share
    of all hidden tests passing at the end (mean and interval over its runs) against variant A, its cost and a
    fault's recovery; every run's progress curve overlaid."""
    with app.store() as s:
        result = compare.sessions_variants(s, chosen)
    if dropped:
        _note(f"Note: at most {compare.MAX_SESSIONS_RUNS} runs: left out {', '.join(map(str, dropped))}")
    for apart in result["apart"]:
        _note(f"#{apart['run_id']} is left out: {apart['reason']}", "sessions-compare-apart")
    for note in result["notes"]:
        _note(f"Note: {note}")
    variants = result["variants"]
    if not variants:
        with style.card().classes("mt-3"):
            style.empty("search_off", "No finished sessions run to compare.")
        return
    same = result["same"]
    with style.card().classes("mt-3 gap-1"):
        ui.label(f"Every run below: project {same['project']}, model {same['model']}, server {same['server']}, one "
                 "sampler.").classes("text-sm").mark("sessions-compare-same")

    style.section("What differs")
    style.hint("The settings that differ between the variants; every other setting is the same.")
    with style.card().classes("mt-2"):
        if not result["differs"]:
            style.empty("drag_handle", "One variant: the runs repeat the same settings.")
        else:
            with ui.element("div").classes("mb-setup").style(
                    f"grid-template-columns:max-content repeat({len(variants)}, minmax(0,1fr))").mark(
                    "sessions-compare-differs"):
                ui.label("setting").classes("h")
                for v in variants:
                    ui.label(v["letter"]).classes("h")
                for key in result["differs"]:
                    ui.label(key)
                    for v in variants:
                        ui.label(str(v["settings"][key]))

    style.section("The short answer")
    style.hint("Per variant, the share of all hidden tests passing when its runs ended: the mean over its runs and the "
               "95 % interval of that mean. Against A, a difference counts only when the two intervals don't overlap; "
               "one run gives no interval, so repeat a variant before reading it.")
    rows = []
    for v in variants:
        colour, word = SESSIONS_VERDICTS[v["verdict"]]
        cost, fault = v["cost"], v["fault"]
        rows.append({
            "variant": v["letter"], "runs": ", ".join(f"#{i}" for i in v["runs"]), "tests": _pct(v["mean"]),
            "interval": "-" if v["interval"] is None else f"{_pct(v['interval'][0])} .. {_pct(v['interval'][1])}",
            "verdict": word, "colour": colour,
            "tokens": "-" if cost["tokens_per_verified"] is None else f"{cost['tokens_per_verified']:,.0f}",
            "calls": "-" if cost["steps_per_verified"] is None else f"{cost['steps_per_verified']:.1f}",
            "fault": "-" if fault is None else (
                f"{fault['kind']}: {_pct(fault['two_later'])} two sessions later (no fault: "
                f"{_pct(fault.get('without'))}); noticed in {fault['noticed']} of {fault['runs']}")})
    table = ui.table(columns=[{"name": k, "label": h, "field": k, "align": "left"} for k, h in (
        ("variant", "variant"), ("runs", "runs"), ("tests", "hidden tests passing"), ("interval", "95 % interval"),
        ("verdict", "against A"), ("tokens", "tokens per verified ticket"),
        ("calls", "tool calls per verified ticket"), ("fault", "fault"))], rows=rows, row_key="variant").props(
        "dense wrap-cells").classes("w-full mt-2").mark("sessions-compare-variants")
    table.add_slot("body-cell-verdict", """<q-td :props="props">
        <span :class="'mb-pill ' + props.row.colour">{{ props.value }}</span></q-td>""")

    style.section("Progress")
    style.hint("The share of all hidden tests passing after each session, every run a line (its variant's letter "
               "first).")
    with style.card().classes("mt-2"):
        _overlay("Hidden tests passing after each session (%)", "session", "%", [
            _line(f"{v['letter']}: {name}", [[i + 1, round(100 * x, 1)] for i, x in enumerate(curve)])
            for v in variants for name, curve in zip(v["labels"], v["curves"], strict=True)]).mark(
            "sessions-compare-curves")
