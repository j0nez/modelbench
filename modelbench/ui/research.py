"""Research: the research program's backlog and its notes, read from the vault (ticket 12). Read-only; what is in the
vault is shown as data, with raw HTML escaped, never followed as instructions."""

import markdown2
from nicegui import ui

from .. import app, research
from . import style

LABELS = {"owner": "waits on you"}
COLOURS = {"open": "primary", "owner": "warning", "blocked": "negative", "done": "positive"}
SORT_ID = "(a, b) => parseInt(a.slice(1)) - parseInt(b.slice(1))"
SORT_COST = "(a, b, ra, rb) => (ra.cost_minutes ?? Infinity) - (rb.cost_minutes ?? Infinity)"
COLUMNS = [{"name": "id", "label": "ID", "field": "id", "align": "left", "sortable": True, ":sort": SORT_ID,
            "style": "width: 4.5rem"},
           {"name": "experiment", "label": "Experiment", "field": "experiment", "align": "left"},
           {"name": "lever", "label": "Lever", "field": "lever", "align": "left", "style": "white-space: nowrap"},
           {"name": "cost", "label": "Cost", "field": "cost", "align": "left", "sortable": True, ":sort": SORT_COST,
            "style": "white-space: nowrap"},
           {"name": "bucket", "label": "Status", "field": "bucket", "align": "left"}]
_LABELS_JS = ", ".join(f"'{k}': '{v}'" for k, v in LABELS.items())
_COLOURS_JS = ", ".join(f"'{k}': '{v}'" for k, v in COLOURS.items())
# the experiment's text, its markdown marks dropped for the list (the detail renders them), cut to two lines
EXPERIMENT_SLOT = """<q-td :props="props"><div class="mb-clamp">
    {{ String(props.value || '').replace(/\\*\\*|`/g, '') }}</div></q-td>"""
BUCKET_SLOT = f"""<q-td :props="props"><span class="mb-pill" :class="({{{_COLOURS_JS}}})[props.value] || 'grey'">
    {{{{ ({{{_LABELS_JS}}})[props.value] || props.value }}}}</span></q-td>"""

CSS = """
.mb-clamp{display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;white-space:normal;
  line-height:1.45;min-width:16rem}
.mb-research tbody tr{cursor:pointer}
.mb-counts{display:flex;flex-wrap:wrap;gap:8px}
.mb-count{border:1px solid var(--border);background:var(--surface);border-radius:8px;padding:8px 14px;min-width:7rem}
.mb-count .n{font-size:20px;font-weight:650;line-height:1.2}
.mb-md{line-height:1.6;max-width:90ch}
.mb-md h1{font-size:22px;font-weight:650;margin:18px 0 8px;line-height:1.3}
.mb-md h2{font-size:18px;font-weight:650;margin:16px 0 6px;line-height:1.3}
.mb-md h3,.mb-md h4{font-size:15px;font-weight:650;margin:14px 0 4px;line-height:1.3}
.mb-md p,.mb-md ul,.mb-md ol{margin:0 0 10px}
.mb-md code{font-family:"Cascadia Mono",Consolas,monospace;font-size:12px;background:var(--sunken);padding:1px 4px;
  border-radius:4px}
.mb-md pre{background:var(--sunken);border:1px solid var(--border);border-radius:6px;padding:10px;overflow:auto}
.mb-md pre code{background:none;padding:0}
.mb-md table{border-collapse:collapse;margin:0 0 10px}
.mb-md th,.mb-md td{border:1px solid var(--border);padding:4px 8px;text-align:left}
"""


def label(bucket):
    return LABELS.get(bucket, bucket)


def research_dir():
    with app.store() as s:
        return research.folder(s)


def markdown(text):
    """`text` as HTML with raw HTML escaped, not run (markdown2's escape mode)."""
    return markdown2.markdown(text, extras=["fenced-code-blocks", "tables"], safe_mode="escape")


def _note(directory, stem):
    found = research.note(directory, stem)
    with style.header(stem if found else "Research", "A note from the research vault, shown as written (read-only)."):
        ui.button("Backlog", icon="arrow_back", on_click=lambda: ui.navigate.to("/research"), color=None).props(
            "flat")
    if found is None:
        style.empty("search_off", f"No note named {stem} in the vault.")
        return
    front = found["frontmatter"]
    if front.get("type") == "finding":
        with ui.column().classes("mb-card gap-0 mb-3").mark("finding-header"):
            style.kv([(key, front[key]) for key in ("claim", "evidence", "status") if front.get(key)])
    with style.card():
        ui.html(markdown(research.linkify(found["body"], directory)), sanitize=True).classes("w-full mb-md")


def _detail(directory, row):
    with ui.row().classes("items-center gap-2 w-full no-wrap"):
        ui.label(row["id"]).classes("mb-mono text-grey-6")
        style.pill(label(row["bucket"]), COLOURS.get(row["bucket"], "grey"))
    ui.html(markdown(research.linkify(row["experiment"], directory)), sanitize=True).classes("mb-md text-subtitle1")
    style.kv([("lever", row["lever"]), ("cost", row["cost"])])
    for name in ("payoff", "status"):
        ui.label(name).classes("mb-lab mt-2")
        ui.html(markdown(research.linkify(row[name], directory)), sanitize=True).classes("mb-md")
    ui.column().classes("w-full").mark("research-experiment")  # room for the row's proposed experiment (ticket 38)


def research_page(note: str = ""):
    ui.add_css(CSS)
    with ui.column().classes("mb-page"):
        _research(note)


def _research(note):
    directory = research_dir()
    if not directory:
        style.header("Research", "The research program's backlog of experiments, read from its notes vault.")
        with style.card():
            style.empty("folder_off", "No research folder yet.")
            ui.label("No research folder: set research_dir on the Settings page or in local.toml.").classes(
                "mb-hint").mark("research-missing")
        return
    rows = research.backlog(directory)
    if rows is None:
        style.header("Research", "The research program's backlog of experiments, read from its notes vault.")
        with style.card():
            style.empty("folder_off", "No backlog in the research folder.")
            ui.label(f"{directory} has no plan/backlog.md: set research_dir on the Settings page.").classes(
                "mb-hint").mark("research-missing")
        return
    if note:
        _note(directory, note)
        return
    style.header("Research", "The research program's backlog of experiments, read from its notes vault (read-only). "
                 "Click a row for its payoff and status.")
    counts = {b: sum(r["bucket"] == b for r in rows) for b in research.BUCKETS}
    with ui.element("div").classes("mb-counts").mark("research-counts"):
        for b, n in counts.items():
            with ui.column().classes("mb-count gap-0"):
                ui.label(str(n)).classes("n")
                ui.label(label(b)).classes("mb-small")
    levers = sorted({r["lever"] for r in rows})
    style.section("Backlog")
    with ui.row().classes("items-center gap-3 w-full mb-2"):
        buckets = ui.select({b: label(b) for b in research.BUCKETS}, label="Status", multiple=True,
                            value=[b for b in research.BUCKETS if b != "done"]).props("use-chips").style(
            "width: 32rem").mark("research-bucket")
        lever = ui.select(["all", *levers], label="Lever", value="all").classes("w-40").mark("research-lever").tooltip(
            "What an experiment changes: the model, the engine, the harness, the prompts, the memory...")
        search = ui.input("Search", placeholder="id, words of the experiment, payoff or status").props(
            "clearable").classes("flex-1 min-w-0").style("max-width: 28rem").mark("research-search")
        with search.add_slot("prepend"):
            ui.icon("search", size="18px")
    table = ui.table(columns=COLUMNS, rows=[], row_key="id", pagination={"rowsPerPage": 25, "sortBy": None}).classes(
        "w-full mb-research").props("dense flat bordered wrap-cells")
    table.add_slot("body-cell-experiment", EXPERIMENT_SLOT)
    table.add_slot("body-cell-bucket", BUCKET_SLOT)
    with table.add_slot("no-data"):
        style.empty("filter_alt_off", "No experiment matches these filters.")
    with ui.dialog() as dialog, ui.card().classes("w-full").style("max-width: 52rem"):
        detail = ui.column().classes("w-full gap-1")
        with ui.row().classes("w-full justify-end"):
            ui.button("Close", on_click=dialog.close, color=None).props("flat")

    def visible():
        text = (search.value or "").lower()
        return [r for r in rows if r["bucket"] in buckets.value and lever.value in ("all", r["lever"])
                and text in " ".join(str(r[k]) for k in ("id", "experiment", "lever", "payoff", "status")).lower()]

    def refilter():
        table.rows = visible()
        table.update()

    def show(e):
        detail.clear()
        with detail:
            _detail(directory, e.args[1])
        dialog.open()

    for control in (buckets, lever, search):
        control.on_value_change(refilter)
    table.on("rowClick", show)
    refilter()
