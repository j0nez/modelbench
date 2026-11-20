"""Briefs: the ideas trials build from, with the gate each is judged by. A simple form (ticket 21); the full editor is
ticket 28."""

from nicegui import events, ui

from .. import briefs, gates


def briefs_page():
    ui.label("Briefs").classes("text-h5")
    ui.label("A brief is the idea a trial builds from: a prompt, its references and assets, and the gate that gives "
             "the final verdict. Two workflows on one brief are judged by the same gate.").classes("text-sm")
    listing = ui.column().classes("w-full gap-1")

    def show_list():
        listing.clear()
        with listing:
            for name in briefs.names():
                b = briefs.load(name)
                gate = briefs.gate(b)
                fails = sum(c["level"] == "fail" for c in gate["checks"])
                ui.label(f"{name}: gate {gate['name']} v{gate['version']} ({len(gate['checks'])} checks, {fails} "
                         f"decide), {len(b['references'])} references, {len(b['assets'])} assets, network "
                         f"{'on' if b['network'] else 'off'}").classes("text-sm")

    show_list()
    ui.separator()
    ui.label("New brief").classes("text-h6")
    name = ui.input("name", placeholder="lower-case-with-dashes").mark("brief-name")
    gate = ui.select(gates.names(), label="gate", value="web-game").mark("brief-gate")
    network = ui.switch("network on (default off)")
    links = ui.input("links (one per line)").props("type=textarea autogrow")
    prompt = ui.textarea("prompt").classes("w-full").mark("brief-prompt")
    pending = {"references": {}, "assets": {}}

    async def reference(e: events.UploadEventArguments):
        pending["references"][e.file.name] = await e.file.read()

    async def asset(e: events.UploadEventArguments):
        pending["assets"][e.file.name] = await e.file.read()

    with ui.row():
        ui.upload(label="references", multiple=True, auto_upload=True, on_upload=reference)
        ui.upload(label="assets", multiple=True, auto_upload=True, on_upload=asset)

    def save():
        try:
            briefs.save({"name": name.value.strip(), "gate": gate.value, "network": network.value,
                         "links": [s.strip() for s in (links.value or "").splitlines()], "prompt": prompt.value or ""},
                        files=pending)
        except (ValueError, KeyError) as e:
            ui.notify(str(e), type="negative")
            return
        ui.notify(f"saved brief {name.value.strip()}")
        show_list()

    ui.button("Save brief", on_click=save)
