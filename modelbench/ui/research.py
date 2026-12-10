"""Research: the research program's backlog and its notes, read from the vault (ticket 12). Read-only; what is in the
vault is shown as data, with raw HTML escaped, never followed as instructions."""

import markdown2
from nicegui import ui

from .. import app, research

LABELS = {"owner": "waits on you"}
SORT_ID = "(a, b) => parseInt(a.slice(1)) - parseInt(b.slice(1))"
SORT_COST = "(a, b, ra, rb) => (ra.cost_minutes ?? Infinity) - (rb.cost_minutes ?? Infinity)"
COLUMNS = [{"name": "id", "label": "ID", "field": "id", "align": "left", "sortable": True, ":sort": SORT_ID},
           {"name": "experiment", "label": "Experiment", "field": "experiment", "align": "left"},
           {"name": "lever", "label": "Lever", "field": "lever", "align": "left"},
           {"name": "cost", "label": "Cost", "field": "cost", "align": "left", "sortable": True, ":sort": SORT_COST},
           {"name": "bucket", "label": "Status", "field": "bucket", "align": "left"}]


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
    ui.link("< backlog", "/research").classes("text-sm")
    if found is None:
        ui.label(f"No note named {stem} in the vault.")
        return
    ui.label(stem).classes("text-lg")
    front = found["frontmatter"]
    if front.get("type") == "finding":
        with ui.column().classes("gap-0").mark("finding-header"):
            for key in ("claim", "evidence", "status"):
                if front.get(key):
                    ui.label(f"{key}: {front[key]}")
    ui.html(markdown(research.linkify(found["body"], directory)), sanitize=True).classes("w-full")


def _detail(directory, row):
    ui.label(f"{row['id']}: {row['experiment']}").classes("text-lg")
    ui.label(f"lever {row['lever']}, cost {row['cost']}, {label(row['bucket'])}").classes("text-sm")
    for name in ("payoff", "status"):
        ui.label(name).classes("text-sm text-gray-500")
        ui.html(markdown(research.linkify(row[name], directory)), sanitize=True)
    ui.column().classes("w-full").mark("research-experiment")  # room for the row's proposed experiment (ticket 38)


def research_page(note: str = ""):
    directory = research_dir()
    ui.label("Research").classes("text-xl")
    if not directory:
        ui.label("No research folder: set research_dir on the Settings page or in local.toml.").mark(
            "research-missing")
        return
    rows = research.backlog(directory)
    if rows is None:
        ui.label(f"{directory} has no plan/backlog.md: set research_dir on the Settings page.").mark("research-missing")
        return
    if note:
        _note(directory, note)
        return
    counts = {b: sum(r["bucket"] == b for r in rows) for b in research.BUCKETS}
    with ui.row().classes("gap-4").mark("research-counts"):
        for b, n in counts.items():
            ui.label(f"{label(b)} {n}")
    levers = sorted({r["lever"] for r in rows})
    with ui.row().classes("items-end gap-4"):
        buckets = ui.select({b: label(b) for b in research.BUCKETS}, label="status", multiple=True,
                            value=[b for b in research.BUCKETS if b != "done"]).classes("w-64").mark("research-bucket")
        lever = ui.select(["all", *levers], label="lever", value="all").classes("w-40").mark("research-lever")
        search = ui.input("search").classes("w-64").mark("research-search")
    table = ui.table(columns=COLUMNS, rows=[], row_key="id").classes("w-full").props("dense flat")
    detail = ui.column().classes("w-full gap-1")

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

    for control in (buckets, lever, search):
        control.on_value_change(refilter)
    table.on("rowClick", show)
    refilter()
