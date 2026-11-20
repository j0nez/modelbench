"""Comparing runs: speed and quality deltas against a reference run, with their charts."""

from nicegui import ui

from .. import app, compare
from ..quality import datasets as quality_tests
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
    _section,
    _series,
    _speed_about,
    _test_list,
)

DELTA_COLUMNS = ("run", "prompt", "metric", "reference run", "this run", "delta", "%", "95 % interval", "pairs",
                 "verdict")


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
                     rows=rows).props("dense flat").classes("w-full")
    colours = ", ".join(f"{k}: '{v}'" for k, v in VERDICT_COLOURS.items())
    table.add_slot("body-cell-verdict", f"""<q-td :props="props">
        <q-badge :color="({{{colours}}})[props.value] || 'grey'" :label="props.value" /></q-td>""")
    return table


def _bars(title, categories, names, values, y_name, digits=0):
    """Grouped bars from 0, a group per category and a bar per run in the run's colour, each bar's value on top:
    `values[i]` is run i's value per category (None where it has none)."""
    return _echart({
        "title": {"text": title, "textStyle": {"fontSize": 13}}, "animation": False,
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}}, "legend": {"type": "scroll", "bottom": 0},
        "toolbox": SAVE_PNG, "grid": {"left": 60, "right": 20, "top": 45, "bottom": 60},
        "xAxis": {"type": "category", "data": categories}, "yAxis": {"type": "value", "name": y_name, "min": 0},
        "series": [{"name": n, "type": "bar", "data": [None if v is None else round(v, digits) for v in vs],
                    "label": {"show": True, "position": "top", "fontSize": 11}}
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


def _run_card(letter, i, name, note):
    with ui.card().classes("p-3 gap-1 min-w-[16rem]").props("flat bordered"):
        with ui.row().classes("items-center gap-2 no-wrap"):
            ui.element("span").style(f"display:inline-block;width:14px;height:14px;border-radius:3px;"
                                     f"background:{_series()[i]}")
            ui.label(letter).classes("font-bold")
            ui.badge(note).props("outline")
        ui.label(name).classes("text-sm")


def compare_page(ids: str = ""):
    """A reference run and 1-3 runs on one page: the short answer, then speed, memory and quality, each with what it
    measures; what the tests do, a glossary, and the full numbers at the end."""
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
    ui.label("Compare").classes("text-2xl")
    ui.label("Pick one run as the reference run and up to three runs to measure against it, or up to "
             f"{compare.MAX_SESSIONS_RUNS} sessions runs to set their workflow variants side by side.").classes(
        "text-sm text-gray-500")
    with ui.row().classes("items-end gap-4"):
        base = ui.select(candidates, label="reference run", value=chosen[0] if chosen[:1] and chosen[0] in candidates
                         else None).classes("w-96")
        others = ui.select(candidates, label=f"runs to compare (1-{MAX_OTHERS}, sessions runs more)", multiple=True,
                           value=[i for i in chosen[1:] if i in candidates]).props("use-chips").classes("w-[40rem]")

        def go():
            picked = [i for i in others.value if i != base.value]
            room = compare.MAX_SESSIONS_RUNS - 1 if {base.value, *picked} <= sessions_runs else MAX_OTHERS
            if base.value is None or not 1 <= len(picked) <= room:
                ui.notify(f"choose a reference run and 1 to {room} other runs")
                return
            ui.navigate.to(f"/compare/{','.join(map(str, [base.value, *picked]))}")

        ui.button("Compare", on_click=go)
    if len(chosen) < 2:
        ui.label("Choose a reference run and the runs to set against it, or tick runs on the Results page.").classes(
            "text-sm text-gray-500")
        _about_tests(None)
        return
    if missing := [i for i in chosen if i not in known]:
        ui.label(f"No run {', '.join(map(str, missing))}.")
        return
    if every_sessions:
        _sessions_compare(chosen, dropped)
        return
    with app.store() as s:
        result = compare.compare(s, chosen[0], chosen[1:])
    if dropped:
        left = ', '.join(map(str, dropped))
        result["notes"].append(f"only {MAX_OTHERS} runs against one reference run: left out {left}")
    runs = [result["base"]["run"], *(o["run"] for o in result["others"])]
    labels = [result["base"]["label"], *(o["label"] for o in result["others"])]
    names = [f"{'ABCD'[i]}: {label}" for i, label in enumerate(labels)]

    with ui.row().classes("gap-3 mt-4"):
        for i, (run_, label) in enumerate(zip(runs, labels, strict=True)):
            result_ = run_.get("result") or {}
            kind = ("quality run" if result_.get("tests") else "sessions run: one score, nothing paired"
                    if "curve" in result_ else "speed run")
            _run_card("ABCD"[i], i, label, ("reference run, " if i == 0 else "") + kind)
    for note in result["notes"]:
        ui.label(f"Note: {note}").classes("text-warning")
    for apart in result["apart"]:
        ui.label(f"#{apart['run_id']} is left out of the comparison: {apart['reason']}").classes("text-warning")

    _section("The short answer", "Each run against the reference run A. \"A real difference\" means the repeats agree "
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
             "real difference from the reference run A; no mark means none that the samples can show. Hover a test for "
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
        ui.label(f"Note: at most {compare.MAX_SESSIONS_RUNS} runs: left out {', '.join(map(str, dropped))}").classes(
            "text-warning")
    for apart in result["apart"]:
        ui.label(f"#{apart['run_id']} is left out: {apart['reason']}").classes("text-warning").mark(
            "sessions-compare-apart")
    for note in result["notes"]:
        ui.label(f"Note: {note}").classes("text-warning")
    variants = result["variants"]
    if not variants:
        ui.label("No finished sessions run to compare.").classes("text-sm text-gray-500")
        return
    same = result["same"]
    ui.label(f"Every run below: project {same['project']}, model {same['model']}, server {same['server']}, one "
             "sampler.").classes("text-sm").mark("sessions-compare-same")

    _section("What differs", "The settings that differ between the variants; every other setting is the same.")
    if not result["differs"]:
        ui.label("One variant: the runs repeat the same settings.").classes("text-sm text-gray-500")
    else:
        with ui.grid(columns=len(variants) + 1).classes("gap-x-6 gap-y-0 text-sm").mark("sessions-compare-differs"):
            ui.label("setting").classes("font-bold")
            for v in variants:
                ui.label(v["letter"]).classes("font-bold")
            for key in result["differs"]:
                ui.label(key)
                for v in variants:
                    ui.label(str(v["settings"][key]))

    _section("The short answer", "Per variant, the share of all hidden tests passing when its runs ended: the mean "
             "over its runs and the 95 % interval of that mean. Against A, a difference counts only when the two "
             "intervals don't overlap; one run gives no interval, so repeat a variant before reading it.")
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
        "dense flat wrap-cells").classes("w-full").mark("sessions-compare-variants")
    table.add_slot("body-cell-verdict", """<q-td :props="props">
        <q-badge :color="props.row.colour" :label="props.value" /></q-td>""")

    _section("Progress", "The share of all hidden tests passing after each session, every run a line (its "
             "variant's letter first).")
    _overlay("Hidden tests passing after each session (%)", "session", "%", [
        _line(f"{v['letter']}: {name}", [[i + 1, round(100 * x, 1)] for i, x in enumerate(curve)])
        for v in variants for name, curve in zip(v["labels"], v["curves"], strict=True)]).mark(
        "sessions-compare-curves")
