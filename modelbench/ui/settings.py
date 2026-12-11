"""Settings: the colours, and the limits and paths the app runs with."""

from nicegui import ui

from .. import app, config, request
from . import style, theme
from .shared import _notify_error, _sampler_inputs, _sampler_values

# key -> (name, what it does); grouped below into the cards of "Limits and paths"
SETTINGS = {
    "ram_limit_pct": ("RAM limit, %", "A run is aborted when physical RAM use reaches this share. 85 keeps a margin "
                                      "under the 90 % at which this PC became unstable."),
    "commit_limit_pct": ("Commit limit, %", "A run is aborted when committed memory (RAM + page file) reaches this "
                                            "share of the commit limit: past it Windows refuses allocations."),
    "ready_timeout_s": ("Ready timeout, s", "How long a server may take from its start until it answers; a model "
                                            "load slower than this counts as a failed start."),
    "ui_port": ("App port", "This app's own port. Ports kept for other servers are refused. Takes effect at the next "
                            "start."),
    "inspect_view_port": ("Inspect view port", "Where a quality run's page opens its logs in Inspect's viewer."),
    "brain_models_json": ("Brain model profiles", "The brain's models.json, read by Import on the Profiles page."),
    "research_dir": ("Research folder", "The research program's vault (plan/backlog.md and its notes), read by the "
                                        "Research page."),
    "research_inbox": ("Research inbox", "on (default) or off: a finished trial's bundle is copied into "
                                         "research_dir/inbox/trials."),
    "hwinfo_pattern": ("HWiNFO logs", "A glob for HWiNFO's CSV sensor logs; the newest match is read for CPU "
                                      "temperature, power and clock. Read-only: never moved or changed."),
}
GROUPS = (("Memory guard", "The limits that keep a benchmark from taking the PC down. Memory pressure is the usual "
                           "way a local model run crashes a machine; checked every second while a run goes.",
           ("ram_limit_pct", "commit_limit_pct", "ready_timeout_s")),
          ("Ports", "The ports this app and its helpers listen on.", ("ui_port", "inspect_view_port")),
          ("Files and folders", "Where modelbench reads what other programs write.",
           ("hwinfo_pattern", "brain_models_json", "research_dir", "research_inbox")))
SAMPLER_HELP = (
    ("temperature", "randomness; 0 always picks the likeliest token (greedy)"),
    ("top_k", "sample only from the k likeliest tokens; 0 turns it off"),
    ("top_p", "sample from the smallest set of tokens whose chances add up to p"),
    ("min_p", "drop tokens less likely than this share of the likeliest one"),
    ("presence_penalty", "push away from tokens already used at all"),
    ("frequency_penalty", "push away from tokens by how often they were used"),
    ("repeat_penalty", "llama.cpp's repetition penalty; 1.0 is off"),
    ("dry_multiplier", "DRY: penalise repeated sequences; 0 is off"),
    ("seed", "fixes the random draws, so a sampled answer repeats"),
)

CSS = """
.mb-set{display:grid;grid-template-columns:minmax(0,1fr) minmax(220px,340px);gap:6px 24px;align-items:center;
  width:100%;padding:12px 0;border-top:1px solid var(--border)}
.mb-set:first-of-type{border-top:0;padding-top:2px}
@media (max-width:900px){.mb-set{grid-template-columns:minmax(0,1fr)}}
.mb-set .name{font-weight:550}
.mb-set .key{font-family:"Cascadia Mono",Consolas,monospace;font-size:11.5px;color:var(--text-3);margin-left:8px}
.mb-set .mb-hint{margin-top:2px}
.mb-setgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr));gap:16px;width:100%;
  align-items:stretch}
.mb-sampler .q-expansion-item .q-item{min-height:38px;font-size:13px;color:var(--text-2)}
.mb-sampler .q-expansion-item .q-item__section--avatar{min-width:28px}
.mb-sampler .q-expansion-item .q-icon{font-size:18px}
.mb-sampler .q-expansion-item .mb-kv{padding:4px 16px 12px}
.mb-setgrid>*{min-width:0}
.mb-fields{display:flex;flex-wrap:wrap;gap:12px;align-items:flex-start;width:100%}
.mb-fields>*{width:190px;max-width:100%}
.mb-sampler .nicegui-row{gap:10px!important}
.mb-cardfoot{display:flex;align-items:center;gap:10px;width:100%;flex-wrap:wrap}
"""


def _look():
    """Theme, accent and background tone: stored, then the page reloads in them."""
    chosen = theme.look()
    with style.card():
        ui.label("Colours").classes("font-semibold")
        style.hint("Light, dark or the system's choice, an accent colour and a background tone. The charts follow.")
        with ui.element("div").classes("mb-fields"):
            mode = ui.select(list(theme.THEMES), label="Theme", value=chosen["theme"]).mark("look-theme")
            named = chosen["accent"] in theme.ACCENTS
            accent = ui.select([*theme.ACCENTS, "custom"], label="Accent",
                               value=chosen["accent"] if named else "custom").mark("look-accent")
            tone = ui.select(list(theme.TONES), label="Background tone", value=chosen["tone"]).mark("look-tone")
            custom = ui.color_input("Custom accent", value="" if named else chosen["accent"]).mark("look-custom")
            custom.bind_visibility_from(accent, "value", value="custom")

        def save():
            try:
                theme.save(theme=mode.value, tone=tone.value,
                           accent=(custom.value or "").strip() if accent.value == "custom" else accent.value)
            except ValueError as exc:
                _notify_error(f"not saved: {exc}")
                return
            ui.navigate.reload()  # the page and its charts take the colours when built

        with ui.element("div").classes("mb-cardfoot"):
            ui.button("Apply colours", icon="palette", on_click=save).mark("look-save")
            ui.label("The page reloads in the new colours.").classes("mb-small")


LAYOUTS = {"models_layout": ("Models and servers", {"one": "one page, two tabs", "two": "two pages"}, "one"),
           "profile_view": ("Profile list", {"table": "table", "cards": "cards"}, "table"),
           "suites_view": ("Suite list", {"list": "list", "cards": "cards"}, "list")}


def _layout():
    """Models and servers on one page or two (the sidebar follows at the reload), the profile list as a table or
    cards; stored at once."""
    with app.store() as s:
        chosen = {key: s.setting(key, default) for key, (_, _, default) in LAYOUTS.items()}

    def keep(key, e):
        with app.store() as s:
            s.set_setting(key, e.value)
        if key == "models_layout":
            ui.navigate.reload()  # the sidebar takes it when built
        else:
            ui.notify("saved")

    with style.card():
        ui.label("Layout").classes("font-semibold")
        style.hint("How a few pages lay out their lists. Saved as soon as you pick; the sidebar follows the "
                   "models-and-servers choice after a reload.")
        with ui.element("div").classes("mb-fields"):
            for key, (label, options, default) in LAYOUTS.items():
                ui.select(options, label=label, value=chosen[key] if chosen[key] in options else default,
                          on_change=lambda e, key=key: keep(key, e)).mark(f"layout-{key.split('_')[0]}")


def _default_sampler():
    """The sampler a run sends when its suite pins none and it has no profile; a profile's is set over it (UI
    redesign ticket 10). Stored at once on Save."""
    with style.card().classes("mb-sampler"):
        ui.label("Default sampler").classes("font-semibold")
        style.hint("What a run sends when its suite pins no sampler and it has no profile; a profile's sampler is set "
                   "over it key by key. Greedy as shipped: the same answer every time. An empty field is not sent, "
                   "so the server's own default applies.")
        with app.store() as s:
            knobs = _sampler_inputs("default-sampler", s.setting("default_sampler") or {}, None)
        for key, about in SAMPLER_HELP:
            if key in knobs:
                knobs[key].tooltip(about)
        with ui.expansion("What the fields do", icon="help_outline").classes("w-full"):
            style.kv([(key, about) for key, about in SAMPLER_HELP if key in request.SAMPLER])

        def save():
            try:
                sampler = _sampler_values(knobs)
                request.check_sampler(sampler)
            except ValueError as exc:
                _notify_error(f"not saved: {exc}")
                return
            with app.store() as s:
                s.set_setting("default_sampler", sampler)
            ui.notify("default sampler saved; it applies to runs queued from now")

        with ui.element("div").classes("mb-cardfoot"):
            ui.button("Save the default sampler", icon="save", on_click=save).mark("default-sampler-save")
            ui.label("Applies to runs queued from now.").classes("mb-small")


def settings_page():
    ui.add_css(CSS)
    with ui.column().classes("mb-page"):
        style.header("Settings", "How modelbench looks, the sampler a run falls back on, and the limits and paths it "
                                 "runs with. Layout saves as you pick; the rest has its own Save button.")
        style.section("Appearance")
        with ui.element("div").classes("mb-setgrid"):
            _look()
            _layout()
        style.section("Runs")
        _default_sampler()
        _limits()


def _limits():
    with app.store() as s:
        values = {key: s.setting(key) for key in SETTINGS}
    reserved = ", ".join(str(port) for port in app.RESERVED_PORTS)
    inputs = {}
    style.section("Limits and paths")
    style.hint("Read at the start of each run; a change applies from the next one.")
    for title, about, keys in GROUPS:
        with style.card().classes("mt-3 gap-1"):
            ui.label(title).classes("font-semibold")
            style.hint(about).classes("mb-2")
            for key in keys:
                name, help_text = SETTINGS[key]
                if key == "ui_port":
                    help_text += f" Kept for other servers: {reserved}."
                with ui.element("div").classes("mb-set"):
                    with ui.element("div").classes("min-w-0"):
                        with ui.row().classes("items-baseline gap-0"):
                            ui.label(name).classes("name")
                            ui.label(key).classes("key")
                        style.hint(help_text)
                    inputs[key] = ui.input(key, value="" if values[key] is None else str(values[key])).classes(
                        "w-full").mark(f"setting-{key}")
            if title == "Files and folders":
                with ui.element("div").classes("mb-set"):
                    with ui.element("div").classes("min-w-0"):
                        ui.label("Database").classes("name")
                        style.hint("Where runs, profiles and chats are stored. The MODELBENCH_HOME environment "
                                   "variable sets the folder; it is not changed here.")
                    ui.label(str(config.db_path())).classes("mb-cmd")

    def save():
        changed = {}
        try:
            for key, field in inputs.items():
                text = field.value.strip()
                if key.endswith(("_pct", "_s", "_port")):
                    value = float(text)
                    value = int(value) if value.is_integer() else value
                    if key.endswith("_pct") and not 0 < value <= 100:
                        raise ValueError(f"{key}: a percentage between 0 and 100")
                    if key == "ui_port" and value in app.RESERVED_PORTS:
                        raise ValueError(f"ui_port: {value} is taken by {app.RESERVED_PORTS[value]}")
                else:
                    value = text
                changed[key] = value
        except ValueError as exc:
            _notify_error(f"not saved: {exc}")
            return
        with app.store() as s:
            for key, value in changed.items():
                s.set_setting(key, value)
        ui.notify("saved; the limits apply from the next run")

    with ui.element("div").classes("mb-cardfoot mt-3"):
        ui.button("Save limits and paths", icon="save", on_click=save).mark("settings-save")
        ui.label("Saves the three cards above together.").classes("mb-small")
