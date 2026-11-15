"""Chat: talk to a server the app started, with the profile's system prompt (editable for this chat) and thinking
switch, the answer streamed and its speed and first-token time under it. Conversations are kept per model in the
store: the list beside the chat shows the running model's (or every model's, on the switch), newest first, each
renameable and deletable. A chat of a model not running reopens read-only and offers to start its model; nothing here
stops a server."""

import time

from nicegui import run, ui

from .. import app, request
from ..chat import split_inline_reasoning
from .shared import SESSIONS, _server_state, start_dialog, stop_server

TITLE_CHARS = 60
LIVE_EVERY = 0.1  # seconds between two updates of an answer while it streams
WATCH_EVERY = 2.0  # seconds between two looks at which servers run
THINKING_CHOICES = {"on": "On", "off": "Off"}

CSS = """
.mb-chat{width:100%;padding:12px 16px 16px;display:grid;grid-template-columns:240px minmax(0,1fr) 300px;gap:16px;
  align-items:start}
@media (max-width:1180px){.mb-chat{grid-template-columns:minmax(0,1fr)}}
.mb-chat>*{min-width:0}
.mb-chat .mb-card{border:1px solid var(--border);background:var(--surface);border-radius:8px;padding:14px;width:100%}
.mb-chatmain{height:calc(100vh - 150px);min-height:380px;padding:0!important;display:flex;flex-direction:column}
.mb-msgs{flex:1 1 auto;min-height:0}
.mb-msgs .q-scrollarea__content{display:flex;flex-direction:column;gap:14px;padding:16px}
.mb-msg{max-width:78%;line-height:1.55;white-space:pre-wrap;overflow-wrap:anywhere}
.mb-msg.user{align-self:flex-end;background:var(--accent);color:var(--accent-fg);padding:9px 13px;
  border-radius:14px 14px 4px 14px}
.mb-msg.assistant{align-self:flex-start}
.mb-msg .think{color:var(--text-3);font-size:12.5px;border-left:2px solid var(--border-strong);padding-left:8px;
  margin-bottom:6px}
.mb-msg .meta{display:block;margin-top:6px;font-size:11.5px;color:var(--text-3)}
.mb-msg.error{color:var(--bad)}
.mb-composer{display:flex;gap:8px;padding:12px 16px;border-top:1px solid var(--border);align-items:center}
.mb-notice{padding:12px 16px;border-bottom:1px solid var(--border);background:var(--sunken);gap:10px}
.mb-chatitem{display:flex;align-items:center;gap:4px;padding:6px 8px;border-radius:6px;cursor:pointer;width:100%}
.mb-chatitem:hover{background:color-mix(in srgb,var(--text) 5%,transparent)}
.mb-chatitem.on{background:color-mix(in srgb,var(--accent) 13%,var(--surface))}
.mb-chatitem .t{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.mb-chatitem .q-btn{opacity:.5}.mb-chatitem:hover .q-btn{opacity:1}
.mb-chatsmall{font-size:11.5px;color:var(--text-3)}
"""


def chat_title(text):
    """A chat's title from its first message: one line, at most TITLE_CHARS characters."""
    title = " ".join(text.split())
    return title if len(title) <= TITLE_CHARS else title[:TITLE_CHARS - 1] + "…"


def request_body(adapter, turns, system_prompt, thinking, sampler):
    """The streamed request for the chat so far: its turns (only role and content go to the server), the system
    prompt first, the profile's sampler and the thinking switch (`on` is the model's default, `off` turns it off)."""
    messages = request.with_system([{"role": m["role"], "content": m["content"]} for m in turns], system_prompt)
    return {"messages": messages, "stream": True, **(sampler or {}), **request.thinking_fields({"thinking": thinking}),
            **adapter.model_fields()}


def answer_meta(adapter, streamed):
    """An answer's numbers: decode speed (the server's own when it says, else from the chunks' times), first-token
    time and output tokens."""
    times, t0 = streamed["times"], streamed["t0"]
    server = adapter.server_numbers(streamed, None) or {}
    tps = server.get("decode_tps")
    if not tps and len(times) > 1 and times[-1] > times[0]:
        tps = (len(times) - 1) / (times[-1] - times[0])
    return {"tps": round(tps, 1) if tps else None, "ttft_s": round(times[0] - t0, 2) if times else None,
            "tokens": server.get("output_tokens") or len(times)}


def meta_text(meta):
    parts = [f"{meta['tps']:.1f} tok/s" if meta.get("tps") else None,
             f"first token {meta['ttft_s']:.2f} s" if meta.get("ttft_s") is not None else None,
             f"{meta['tokens']} tokens" if meta.get("tokens") else None]
    return " · ".join(p for p in parts if p)


def _ready(model_name=None):
    """(server name, session) of the first ready server of the app's (with the model `model_name` when given)."""
    for name, session in list(SESSIONS.by_server.items()):
        if _server_state(session) == "ready" and model_name in (None, session.model["name"]):
            return name, session
    return None, None


def _ago(t):
    s = time.time() - t
    return "just now" if s < 60 else f"{s // 60:.0f} min ago" if s < 3600 else f"{s // 3600:.0f} h ago" \
        if s < 86400 else time.strftime("%d %b", time.localtime(t))


def chat_page(chat_id: str = ""):
    ui.add_css(CSS)
    with app.store() as s:
        chat = s.chat(int(chat_id)) if chat_id.isdigit() else None
    if chat_id and chat is None:
        ui.label(f"There is no chat {chat_id}.").classes("p-4")
        ui.link("New chat", "/chat").classes("px-4")
        return
    messages = chat["messages"] if chat else []
    system = messages[0]["content"] if messages and messages[0]["role"] == "system" else None
    state = {"chat": chat, "turns": [m for m in messages if m["role"] != "system"], "busy": False, "all": False,
             "system": system, "thinking": "profile", "servers": None, "last": None}

    def servers_now():
        return tuple((name, s.model["name"], _server_state(s)) for name, s in list(SESSIONS.by_server.items()))

    def watch():
        if not state["busy"] and servers_now() != state["servers"]:
            view.refresh()
            chat_list.refresh()
    open_start = start_dialog(after=watch)

    # the list of chats, beside the chat

    def rename(item):
        state["picked"] = item
        rename_box.value = item["title"]
        rename_dialog.open()

    def save_rename():
        item, title = state["picked"], chat_title(rename_box.value or "")
        rename_dialog.close()
        if not title:
            return
        with app.store() as s:
            s.rename_chat(item["id"], title)
        if state["chat"] and state["chat"]["id"] == item["id"]:
            state["chat"]["title"] = heading.text = title
        chat_list.refresh()

    def delete(item):
        state["picked"] = item
        delete_text.text = f"Delete the chat “{item['title']}”? Its messages are gone for good."
        delete_dialog.open()

    def confirm_delete():
        item = state["picked"]
        delete_dialog.close()
        with app.store() as s:
            s.delete_chat(item["id"])
        if state["chat"] and state["chat"]["id"] == item["id"]:
            ui.navigate.to("/chat")
        else:
            chat_list.refresh()

    with ui.dialog() as rename_dialog, ui.card().classes("w-[26rem] max-w-full"):
        ui.label("Rename the chat").classes("text-lg")
        rename_box = ui.input("title").classes("w-full").mark("chat-rename-input")
        rename_box.on("keydown.enter", save_rename)
        with ui.row().classes("w-full justify-end"):
            ui.button("Cancel", on_click=rename_dialog.close).props("flat")
            ui.button("Save", on_click=save_rename).mark("chat-rename-save")
    with ui.dialog() as delete_dialog, ui.card():
        delete_text = ui.label("")
        with ui.row().classes("w-full justify-end"):
            ui.button("Cancel", on_click=delete_dialog.close).props("flat")
            ui.button("Delete", color="negative", on_click=confirm_delete).mark("chat-delete-yes")

    @ui.refreshable
    def chat_list():
        _, session = _ready()
        running = session.model["name"] if session else None
        show_all = state["all"] or running is None
        with app.store() as s:
            items = s.chats(None if show_all else running)
        with ui.row().classes("w-full items-center no-wrap"):
            ui.label("Chats").classes("font-semibold")
            ui.space()
            switch = ui.switch("all models", value=show_all).props("dense").classes("mb-chatsmall").mark("chat-all")
            switch.enabled = running is not None
            switch.on_value_change(lambda e: (state.update(all=e.value), chat_list.refresh()))
        if not items:
            ui.label("No chats yet." if show_all else f"No chats with {running} yet.").classes("mb-chatsmall")
        current = state["chat"]["id"] if state["chat"] else None
        with ui.column().classes("w-full gap-0 mt-1"):
            for item in items:
                with ui.element("div").classes("mb-chatitem" + (" on" if item["id"] == current else "")).on(
                        "click", lambda item=item: ui.navigate.to(f"/chat/{item['id']}")).mark(
                        f"chat-item-{item['id']}"):
                    with ui.column().classes("gap-0 flex-1 min-w-0"):
                        ui.label(item["title"]).classes("t")
                        ui.label((f"{item['model']} · " if show_all else "") + _ago(item["updated_at"])).classes(
                            "mb-chatsmall t")
                    ui.button(icon="edit", on_click=lambda item=item: rename(item)).props(
                        "flat round dense size=sm").on("click.stop", lambda: None).tooltip("Rename").mark(
                        f"chat-rename-{item['id']}")
                    ui.button(icon="delete", on_click=lambda item=item: delete(item)).props(
                        "flat round dense size=sm").on("click.stop", lambda: None).tooltip("Delete").mark(
                        f"chat-delete-{item['id']}")

    # the conversation and its settings

    def message(turn):
        """One message; an answer's parts (reasoning, text, numbers) as labels its stream fills in."""
        with ui.element("div").classes(f"mb-msg {turn['role']}") as box:
            think = ui.label(turn.get("reasoning", "")).classes("think")
            think.visible = bool(turn.get("reasoning"))
            text = ui.label(turn["content"])
            meta = ui.label(meta_text(turn.get("meta") or {})).classes("meta")
            meta.visible = turn["role"] == "assistant" and bool(turn.get("meta"))
        return box, think, text, meta

    @ui.refreshable
    def view():
        state["servers"] = servers_now()
        model = state["chat"]["model"] if state["chat"] else None
        server_name, session = _ready(model)
        state["session"] = session
        with app.store() as s:
            profile = s.profile(session.profile) if session and session.profile else None
        state["profile"] = profile
        if state["system"] is None:
            state["system"] = (profile or {}).get("system_prompt") or ""

        with ui.column().classes("mb-card mb-chatmain gap-0"):
            if session is None:
                notice(model)
            area = ui.scroll_area().classes("mb-msgs")
            state["area"] = area
            with area:
                for turn in state["turns"]:
                    message(turn)
                state["empty"] = None
                if not state["turns"]:
                    state["empty"] = ui.label("New conversation" if session else "Nothing said yet.").classes(
                        "mb-chatsmall self-center my-auto")
            if session is not None:
                with ui.element("div").classes("mb-composer"):
                    box = ui.input(placeholder=f"Message {session.model['name']}…").props(
                        "outlined dense autofocus").classes("flex-1").mark("chat-input")
                    state["box"] = box
                    box.on("keydown.enter", send)
                    ui.button("Send", icon="send", on_click=send).props("unelevated no-caps").mark("chat-send")
        area.scroll_to(percent=1.0)

        with ui.column().classes("mb-card gap-3"):
            ui.label("This conversation").classes("font-semibold")
            if session:
                ui.label(f"{session.model['name']} on {server_name} :{session.launch.port}").classes("mb-chatsmall")
            prompt = ui.textarea("System prompt", value=state["system"]).props("outlined autogrow").classes(
                "w-full").mark("chat-system")
            prompt.on_value_change(lambda e: state.update(system=e.value))
            ui.label(f"From the profile “{profile['name']}”. Edits here last for this chat only." if profile
                     and profile["system_prompt"] else "Edits here last for this chat only.").classes("mb-chatsmall")
            own = (profile or {}).get("thinking") or "default"
            ui.label("Thinking").classes("mb-chatsmall")
            ui.toggle({"profile": f"Profile: {own}", **THINKING_CHOICES}, value=state["thinking"],
                      on_change=lambda e: state.update(thinking=e.value)).props("dense no-caps").mark(
                "chat-thinking")
            ui.separator()
            last = state["last"] or next((t.get("meta") for t in reversed(state["turns"]) if t.get("meta")), None)
            with ui.grid(columns=2).classes("gap-x-4 gap-y-1 mb-chatsmall"):
                ui.label("Last answer")
                ui.label(f"{last['tps']:.1f} tok/s" if last and last.get("tps") else "-")
                ui.label("First token")
                ui.label(f"{last['ttft_s']:.2f} s" if last and last.get("ttft_s") is not None else "-")
                ui.label("Context")
                ui.label(f"{session.launch.ctx:,} tokens" if session else "-")

    def notice(model):
        """Why this chat can't go on, and the start that lets it."""
        others = list(SESSIONS.by_server.items())
        with ui.row().classes("mb-notice items-center w-full no-wrap").mark("chat-notice"):
            ui.icon("info", size="18px")
            if model is None:
                text = ("The server is still loading." if others else "No server is running. Chat talks to a "
                        "server modelbench started.")
            elif others:
                name, other = others[0]
                text = f"This chat is with {model}; {other.model['name']} is running on {name}."
            else:
                text = f"This chat is with {model}. No server is running."
            ui.label(text).classes("flex-1")
            if model is not None and others:  # one model server at a time: the app's own one stops first
                ui.button(f"Stop {others[0][1].model['name']} and start {model}", icon="swap_horiz",
                          on_click=lambda: switch(others[0][0], model)).props("unelevated dense no-caps").mark(
                    "chat-start-model")
            elif not others:
                ui.button(f"Start {model}" if model else "Start a model", icon="play_arrow",
                          on_click=lambda: open_start(model)).props("unelevated dense no-caps").mark(
                    "chat-start-model")

    async def switch(server_name, model):
        """Stop a server of the app's (SESSIONS holds only those), then offer the start of the chat's model."""
        await stop_server(server_name)
        watch()
        await open_start(model)

    async def send():
        box, session = state.get("box"), state.get("session")
        text = (box.value or "").strip() if box else ""
        if not text or state["busy"] or session is None:
            return
        state["busy"] = True
        box.value = ""
        try:
            if state["chat"] is None:
                with app.store() as s:
                    chat_id = s.add_chat(session.model["name"], chat_title(text), [])
                    state["chat"] = s.chat(chat_id)
                chat_list.refresh()
            state["turns"].append({"role": "user", "content": text})
            profile = state["profile"] or {}
            thinking = profile.get("thinking", "") if state["thinking"] == "profile" else state["thinking"]
            body = request_body(session.adapter, state["turns"], state["system"].strip(), thinking,
                                profile.get("sampler"))
            if state["empty"] is not None:
                state["empty"].delete()
                state["empty"] = None
            with state["area"]:
                message(state["turns"][-1])
                bubble, think, answer, meta = message({"role": "assistant", "content": ""})
            state["area"].scroll_to(percent=1.0)
            parts = {"think": [], "text": []}

            def on_chunk(reasoning, content):  # on the request's thread: only collects
                if reasoning:
                    parts["think"].append(reasoning)
                if content:
                    parts["text"].append(content)

            def show():
                think.text, answer.text = "".join(parts["think"]), "".join(parts["text"])
                think.visible = bool(think.text)
                state["area"].scroll_to(percent=1.0)
            timer = ui.timer(LIVE_EVERY, show)
            try:
                streamed = await run.io_bound(session.adapter.stream, body, on_chunk)
            except Exception as exc:  # the server went away or refused: say so in the answer's place
                timer.cancel()
                show()
                answer.text = f"No answer: {exc}"
                bubble.classes(add="error")
                save()
                return
            timer.cancel()
            reasoning, text_out = split_inline_reasoning(streamed["reasoning"], streamed["answer"])
            numbers = answer_meta(session.adapter, streamed)
            reply = {"role": "assistant", "content": text_out, "meta": numbers}
            if reasoning:
                reply["reasoning"] = reasoning
            state["turns"].append(reply)
            state["last"] = numbers
            think.text, think.visible, answer.text = reasoning, bool(reasoning), text_out
            meta.text, meta.visible = meta_text(numbers), True
            save()
            view.refresh()
        finally:
            state["busy"] = False

    def save():
        # kept even when empty, so a chat whose prompt was cleared reopens without the profile's
        with app.store() as s:
            s.set_chat_messages(state["chat"]["id"],
                                [{"role": "system", "content": state["system"].strip()}, *state["turns"]])
        chat_list.refresh()

    # the page

    with ui.column().classes("w-full gap-0"):
        with ui.row().classes("w-full items-end px-4 pt-3"):
            with ui.column().classes("gap-0"):
                ui.label("Chat").classes("text-[22px] font-semibold")
                heading = ui.label(state["chat"]["title"] if state["chat"] else "Talk to the model you started.")
                heading.classes("text-[var(--text-2)]")
            ui.space()
            ui.button("New chat", icon="add", on_click=lambda: ui.navigate.to("/chat"), color=None).props(
                "outline no-caps").mark("chat-new")
        with ui.element("div").classes("mb-chat"):
            with ui.column().classes("mb-card gap-1"):
                chat_list()
            view()
    ui.timer(WATCH_EVERY, watch)
