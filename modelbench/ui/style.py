"""The look every page shares: Quasar defaults for the elements and the app's own classes, with small builders for a
page's frame (header, section heading, card, empty state, help text).

`install()` sets NiceGUI's per-element defaults once, before any page builds: fields are outlined and dense, buttons
keep their case, cards and tables are flat with a border. CSS restyles Quasar's pieces from the theme's tokens, so a
page that only uses plain `ui.*` elements already matches. The classes:

- `mb-page`: a page's column (padding, max width); `mb-ph`/`mb-h1`/`sub`: its header.
- `mb-sec`: a section heading in small capitals, with an optional quiet link (`mb-more`) on the right.
- `mb-card`: a bordered surface; `mb-hint`: a muted explanation under a heading; `mb-small`, `mb-lab`: small text.
- `mb-empty`: an icon and a sentence where a list has nothing to show.
- `mb-pill` with a Quasar colour name (positive, warning, negative, primary, grey): a soft status pill.
- `mb-kv`: a two-column grid of labels and values; `mb-cmd`, `mb-mono`: code and paths.
- `mb-rows` / `mb-row` (`.name`, `.meta`, `.acts`, `.on`): a list card's rows; `mb-cards2`: two cards side by side;
  `mb-ctitle`: a card's title; `mb-flush`: a card without padding (a table fills it).
- `mb-trunc`: one line cut with an ellipsis; `mb-tip`: a term with a tooltip (dotted underline); `mb-chip`: a
  monospace chip for a flag or a value.
"""

from nicegui import ui

CSS = """
.q-btn{font-weight:550;letter-spacing:0;border-radius:6px}
.q-btn:not(.q-btn--round) .q-icon{font-size:1.2em}
.q-btn--outline:before{border-color:var(--border-strong)}
.q-btn-group,.q-btn-toggle{border-radius:7px}
.q-btn-toggle{border:1px solid var(--border);background:var(--sunken);padding:2px;gap:2px}
.q-btn-toggle .q-btn{min-height:26px;padding:0 10px;border-radius:5px!important;color:var(--text-2);font-size:12.5px;
  background:transparent}
.q-btn-toggle .q-btn.bg-primary{background:var(--surface)!important;color:var(--text)!important;
  box-shadow:0 0 0 1px var(--border-strong)}
.q-field--outlined .q-field__control{border-radius:6px;background:var(--field)}
.q-field--outlined .q-field__control:before{border-color:var(--border-strong)}
.q-field--outlined:hover .q-field__control:before{border-color:var(--text-3)}
.q-field__label{color:var(--text-3)}
.q-field__bottom{color:var(--text-3)}
.q-field--float .q-field__native::placeholder,.q-field--float .q-field__input::placeholder,
.q-field:not(.q-field--labeled) .q-field__native::placeholder,
.q-field:not(.q-field--labeled) .q-field__input::placeholder{color:var(--text-3);opacity:1}
.q-card{background:var(--surface);border-radius:8px}
.q-card--bordered{border-color:var(--border)}
.q-table__card,.q-table__container{background:var(--surface);border-radius:8px}
.q-table--bordered{border-color:var(--border)}
.q-table th{font-size:12px;font-weight:650;color:var(--text-3)}
.q-table thead tr,.q-table tbody td{border-color:var(--border)}
.q-table tbody tr:hover>td{background:color-mix(in srgb,var(--text) 3%,transparent)}
.q-tabs{color:var(--text-2)}
.q-tab{text-transform:none;font-weight:550;min-height:38px;padding:0 14px}
.q-tab--active{color:var(--text)}
.q-tab__indicator{background:var(--accent)!important;height:2px}
.q-expansion-item{border:1px solid var(--border);border-radius:8px;background:var(--surface)}
.q-expansion-item .q-item{border-radius:8px}
.q-separator{background:var(--border)}
.q-menu,.q-dialog .q-card{background:var(--surface);border:1px solid var(--border)}
.q-tooltip{font-size:12px;background:var(--text);color:var(--bg);max-width:320px}
.q-chip{font-size:12px}
.q-badge{font-weight:550;padding:3px 7px;border-radius:5px}
a{color:var(--accent)}
.mb-page{width:100%;max-width:1680px;padding:12px 16px 48px;gap:0}
.mb-ph{display:flex;align-items:flex-end;gap:10px;margin-bottom:10px;flex-wrap:wrap;width:100%}
.mb-ph .mb-h1{font-size:22px;font-weight:650;letter-spacing:-.01em;line-height:1.25}
.mb-ph .sub{color:var(--text-2);margin-top:3px;max-width:80ch;line-height:1.5}
.mb-ph .mb-actions{margin-left:auto;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.mb-card{border:1px solid var(--border);background:var(--surface);border-radius:8px;padding:16px;width:100%;
  min-width:0}
.mb-sec{font-size:11.5px;font-weight:650;color:var(--text-3);text-transform:uppercase;letter-spacing:.04em;
  margin:22px 0 6px;min-height:24px;display:flex;align-items:center;gap:8px;width:100%;flex-wrap:nowrap}
.mb-sec .mb-sp{flex:1}
.mb-more{font-size:12px;color:var(--text-3);text-decoration:none;text-transform:none;letter-spacing:0;font-weight:500}
.mb-more:hover{color:var(--accent)}
.mb-hint{color:var(--text-2);font-size:12.5px;line-height:1.55;max-width:90ch}
.mb-small{font-size:12px;color:var(--text-3)}
.mb-lab{font-size:11px;font-weight:600;color:var(--text-3);text-transform:uppercase;letter-spacing:.04em}
.mb-mono{font-family:"Cascadia Mono",Consolas,monospace;font-size:12px}
.mb-cmd{font-family:"Cascadia Mono",Consolas,monospace;font-size:12px;background:var(--sunken);
  border:1px solid var(--border);border-radius:6px;padding:8px;white-space:pre-wrap;word-break:break-all}
.mb-empty{display:flex;align-items:center;gap:10px;color:var(--text-2);padding:6px 0}
.mb-empty .q-icon{color:var(--text-3)}
.mb-card:has(>.mb-empty:only-child){justify-content:center;align-items:center}
.mb-pill{font-size:11.5px;padding:1px 8px;border-radius:99px;font-weight:550;white-space:nowrap;display:inline-block}
.mb-pill.positive{background:color-mix(in srgb,var(--good) 15%,transparent);color:var(--good)}
.mb-pill.warning{background:color-mix(in srgb,var(--warn) 15%,transparent);color:var(--warn)}
.mb-pill.negative{background:color-mix(in srgb,var(--bad) 15%,transparent);color:var(--bad)}
.mb-pill.grey,.mb-pill.grey-6{background:var(--sunken);color:var(--text-2)}
.mb-pill.primary{background:color-mix(in srgb,var(--accent) 15%,transparent);color:var(--accent)}
.mb-card.mb-flush{padding:0}
.mb-cards2{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;width:100%}
@media (max-width:1100px){.mb-cards2{grid-template-columns:minmax(0,1fr)}}
.mb-ctitle{font-weight:600;font-size:14px}
.mb-rows{padding:0;gap:0}
.mb-row{width:100%;box-sizing:border-box;display:flex;align-items:center;gap:10px;padding:10px 14px;
  border-top:1px solid var(--border);flex-wrap:wrap}
.mb-row:first-child{border-top:none}
.mb-row.on{background:color-mix(in srgb,var(--accent) 7%,transparent)}
.mb-row .name{font-weight:600}
.mb-row .meta{color:var(--text-2);font-size:12.5px;min-width:0}
.mb-row .acts{margin-left:auto;display:flex;gap:4px;flex-shrink:0}
.mb-trunc{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;min-width:0;max-width:100%;display:block}
.mb-tip{text-decoration:underline dotted var(--text-3);text-underline-offset:3px;cursor:help}
.mb-chip{font-family:"Cascadia Mono",Consolas,monospace;font-size:11.5px;padding:1px 7px;border-radius:5px;
  background:var(--sunken);border:1px solid var(--border);color:var(--text-2);white-space:nowrap;max-width:100%;
  overflow:hidden;text-overflow:ellipsis}
.mb-kv{display:grid;grid-template-columns:max-content minmax(0,1fr);column-gap:16px;row-gap:5px;align-items:baseline}
.mb-kv>.k{color:var(--text-3);font-size:12.5px;white-space:nowrap}
.mb-kv>.v{min-width:0;overflow-wrap:anywhere}
"""


def install():
    """Set the elements' defaults; call once, before any page builds."""
    for field in (ui.input, ui.select, ui.number, ui.textarea):
        field.default_props("outlined dense")
    ui.button.default_props("no-caps unelevated")
    ui.toggle.default_props("no-caps unelevated")
    ui.tabs.default_props("no-caps align=left dense")
    ui.card.default_props("flat bordered")
    ui.table.default_props("flat bordered")


def header(title, subtitle=None):
    """A page's title and its one-line explanation; returns the row's action slot (`with header(...):` adds buttons
    on the right)."""
    with ui.element("div").classes("mb-ph"):
        with ui.column().classes("gap-0 min-w-0"):
            ui.label(title).classes("mb-h1")
            if subtitle:
                ui.label(subtitle).classes("sub")
        actions = ui.element("div").classes("mb-actions")
    return actions


def section(title, more=None, href=None):
    """A section's heading: small capitals, optionally a quiet link on the right; returns the row for extras."""
    row = ui.element("div").classes("mb-sec")
    with row:
        ui.label(title)
        ui.element("div").classes("mb-sp")
        if more:
            ui.link(f"{more} →", href).classes("mb-more")
    return row


def card():
    """A bordered surface, a column."""
    return ui.column().classes("mb-card gap-3")


def hint(text):
    """A muted sentence that explains what is around it."""
    return ui.label(text).classes("mb-hint")


def empty(icon, text):
    with ui.element("div").classes("mb-empty"):
        ui.icon(icon, size="18px")
        ui.label(text)


def pill(text, colour="grey"):
    return ui.label(text).classes(f"mb-pill {colour}")


def kv(rows):
    """A grid of label / value pairs; a value of None is left out."""
    with ui.element("div").classes("mb-kv"):
        for key, value in rows:
            if value is None:
                continue
            ui.label(key).classes("k")
            ui.label(str(value)).classes("v")
