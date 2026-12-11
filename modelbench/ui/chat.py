"""Chat: talk to a server the app started, with the profile's system prompt (editable for this chat) and thinking
switch, the answer streamed and its speed and first-token time under it. Conversations are kept per model in the
store: the list beside the chat shows the running model's (or every model's, on the switch), newest first, each
renameable and deletable. A chat of a model not running reopens read-only and offers to start its model; nothing here
stops a server."""

import re
import time

from nicegui import run, ui

from .. import app, request
from ..chat import split_inline_reasoning
from . import style
from .shared import SESSIONS, _server_state, start_dialog, stop_server

TITLE_CHARS = 60
LIVE_EVERY = 0.1  # seconds between two updates of an answer while it streams
WATCH_EVERY = 2.0  # seconds between two looks at which servers run
THINKING_CHOICES = {"on": "On", "off": "Off"}
DAY_S = 24 * 3600

CSS = """
.mb-chatwrap{container-type:inline-size;width:100%}
.mb-chat{display:grid;grid-template-columns:250px minmax(0,1fr) 290px;grid-template-areas:"list main aside";
  gap:16px;align-items:start;width:100%}
.mb-chat>*{min-width:0}
.mb-chat .a-list{grid-area:list}.mb-chat .a-main{grid-area:main}.mb-chat .a-aside{grid-area:aside}
@container (max-width:1240px){.mb-chat{grid-template-columns:270px minmax(0,1fr);
  grid-template-areas:"list main" "aside main";grid-template-rows:auto 1fr}
  .mb-chatlist{max-height:42vh!important}}
@container (max-width:760px){.mb-chat{grid-template-columns:minmax(0,1fr);grid-template-areas:"main" "aside" "list"}}
.mb-chatlist{padding:12px 8px 8px!important;max-height:calc(100vh - 176px);display:flex;flex-direction:column}
.mb-chatlist .head{display:flex;align-items:center;gap:8px;padding:0 6px 6px;width:100%}
.mb-chatscroll{overflow-y:auto;min-height:0;flex:1 1 auto;width:100%;display:flex;flex-direction:column}
.mb-chatgrp{font-size:11px;font-weight:600;color:var(--text-3);padding:10px 10px 3px}
.mb-chatitem{display:flex;align-items:center;gap:2px;padding:6px 4px 6px 10px;border-radius:6px;cursor:pointer;
  width:100%;min-width:0}
.mb-chatitem:hover{background:color-mix(in srgb,var(--text) 5%,transparent)}
.mb-chatitem.on{background:color-mix(in srgb,var(--accent) 13%,var(--surface));box-shadow:inset 2px 0 0 var(--accent)}
.mb-chatitem .txt{flex:1 1 auto;min-width:0}
.mb-chatitem .t{display:block;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:100%;font-size:13px}
.mb-chatitem .acts{display:flex;flex:none;opacity:0;transition:opacity .12s}
.mb-chatitem:hover .acts,.mb-chatitem.on .acts,.mb-chatitem:focus-within .acts{opacity:1}
.mb-chatitem .acts .q-btn{color:var(--text-3)}.mb-chatitem .acts .q-btn:hover{color:var(--text)}
.mb-chatsmall{font-size:11.5px;color:var(--text-3)}
.mb-chatmain{height:calc(100vh - 176px);min-height:420px;padding:0!important;display:flex;flex-direction:column;
  overflow:hidden}
.mb-chathead{display:flex;align-items:center;gap:10px;padding:11px 16px;border-bottom:1px solid var(--border);
  min-width:0;width:100%}
.mb-chathead .ttl{font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0;flex:1 1 auto}
.mb-notice{display:flex;flex-wrap:wrap;align-items:center;gap:8px 12px;padding:10px 16px;width:100%;
  border-bottom:1px solid var(--border);background:var(--sunken)}
.mb-notice .q-icon{color:var(--text-3)}
.mb-notice .txt{flex:1 1 260px;min-width:0;color:var(--text-2)}
.mb-notice .q-btn{max-width:100%}.mb-notice .q-btn .block{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.mb-msgs{flex:1 1 auto;min-height:0;width:100%}
.mb-msgs .q-scrollarea__content{width:100%;display:flex;flex-direction:column;gap:22px;padding:20px 22px 26px}
.mb-turn{display:flex;flex-direction:column;gap:5px;min-width:0;max-width:100%}
.mb-turn .who{display:flex;align-items:center;gap:7px;font-size:12px;font-weight:600;color:var(--text-2)}
.mb-turn .av{width:22px;height:22px;border-radius:6px;display:grid;place-items:center;flex:none;
  background:var(--sunken);border:1px solid var(--border);color:var(--text-2)}
.mb-turn.user{align-self:flex-end;align-items:flex-end;max-width:80%}
.mb-turn.user .who{flex-direction:row-reverse}
.mb-turn.user .av{background:color-mix(in srgb,var(--accent) 20%,var(--surface));color:var(--accent);
  border-color:color-mix(in srgb,var(--accent) 35%,transparent)}
.mb-turn.user .body{background:color-mix(in srgb,var(--accent) 12%,var(--surface));padding:9px 13px;
  border:1px solid color-mix(in srgb,var(--accent) 28%,transparent);border-radius:12px 4px 12px 12px;
  white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.55;max-width:100%}
.mb-turn.assistant{align-self:stretch;padding-left:29px}
.mb-turn.assistant .who{margin-left:-29px}
.mb-turn.error .mb-md{color:var(--bad)}
.mb-turn .meta{font-size:11.5px;color:var(--text-3);display:flex;align-items:center;gap:5px;margin-top:2px}
.mb-think{border:1px solid var(--border)!important;background:var(--sunken)!important;border-radius:8px;
  max-width:100%;margin-bottom:4px}
.mb-think:not(.q-expansion-item--expanded){width:fit-content;min-width:200px}
.mb-think .q-item{min-height:32px;padding:4px 10px;font-size:12.5px;color:var(--text-2)}
.mb-think .q-item__section--avatar{min-width:26px;padding-right:6px}
.mb-think .q-item__section--avatar .q-icon{font-size:17px}
.mb-think .txt{color:var(--text-3);font-size:12.5px;line-height:1.55;white-space:pre-wrap;overflow-wrap:anywhere;
  padding:0 12px 10px;max-height:320px;overflow-y:auto}
.mb-md{line-height:1.62;overflow-wrap:anywhere;min-width:0;max-width:100%}
.mb-md>:first-child{margin-top:0}.mb-md>:last-child{margin-bottom:0}
.mb-md p{margin:0 0 .75em}
.mb-md h1,.mb-md h2,.mb-md h3,.mb-md h4,.mb-md h5,.mb-md h6{font-size:14.5px;font-weight:650;margin:1.1em 0 .45em;
  line-height:1.35;letter-spacing:0}
.mb-md h1{font-size:18px}.mb-md h2{font-size:16.5px}.mb-md h3{font-size:15px}
.mb-md ul,.mb-md ol{margin:0 0 .75em;padding-left:1.5em}
.mb-md ul{list-style:disc}.mb-md ol{list-style:decimal}.mb-md li{margin:.2em 0}
.mb-md li>p{margin:0}
.mb-md strong{font-weight:650}
.mb-md code{font-family:"Cascadia Mono",Consolas,monospace;font-size:12.5px;background:var(--sunken);
  border:1px solid var(--border);border-radius:4px;padding:0 4px}
.mb-md pre{background:var(--sunken)!important;border:1px solid var(--border);border-radius:8px;padding:10px 14px;
  margin:0 0 .85em;overflow-x:auto;white-space:pre;max-width:100%;line-height:1.5}
.mb-md pre code{background:none;border:0;padding:0;white-space:pre;overflow-wrap:normal;font-size:12.5px}
.mb-md .codehilite{background:transparent;margin:0 0 .85em}.mb-md .codehilite pre{margin:0}
.mb-md blockquote{border-left:3px solid var(--border-strong);padding:0 0 0 12px;color:var(--text-2);margin:0 0 .75em}
.mb-md table{border-collapse:collapse;margin:0 0 .85em;display:block;overflow-x:auto;max-width:100%}
.mb-md th,.mb-md td{border:1px solid var(--border);padding:5px 9px;text-align:left;vertical-align:top}
.mb-md th{background:var(--sunken);font-weight:600}
.mb-md hr{border:0;border-top:1px solid var(--border);margin:1.1em 0}
.mb-chatempty{margin:auto;display:flex;flex-direction:column;align-items:center;gap:8px;text-align:center;
  max-width:420px;color:var(--text-2);padding:24px}
.mb-chatempty .q-icon{color:var(--text-3)}
.mb-chatempty .big{font-size:15px;font-weight:600;color:var(--text)}
.mb-composer{display:flex;gap:8px;padding:12px 16px;border-top:1px solid var(--border);align-items:center;width:100%;
  background:var(--surface)}
.mb-aside{gap:12px}
.mb-aside .mb-card{padding:14px;gap:10px}
.mb-aside .ttl{font-weight:600;font-size:13.5px}
.mb-aside .mb-name{overflow-wrap:anywhere;max-width:100%;margin-bottom:-4px}
.mb-aside .mb-kv{width:100%}
.mb-chatstats{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1px;background:var(--border);
  border:1px solid var(--border);border-radius:8px;overflow:hidden;width:100%}
.mb-chatstats>div{background:var(--surface);padding:8px 10px;min-width:0}
.mb-chatstats .v{font-size:16px;font-weight:620;font-variant-numeric:tabular-nums;white-space:nowrap}
.mb-chatstats .k{font-size:11px;color:var(--text-3);white-space:nowrap}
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


LIST_ITEM = re.compile(r"\s*([-*+]|\d+[.)])\s+\S")
FENCE = re.compile(r"\s*(```|~~~)")


def answer_markdown(text):
    """An answer as the Markdown renderer wants it: models start a list straight under its paragraph ("Steps:\\n- a"),
    which Markdown reads as one paragraph, so a blank line goes in before such a list (not inside code fences)."""
    out, fenced, previous = [], False, ""
    for line in text.split("\n"):
        if FENCE.match(line):
            fenced = not fenced
        elif not fenced and LIST_ITEM.match(line) and previous.strip() and not LIST_ITEM.match(previous) \
                and not previous.startswith((" ", "\t")):
            out.append("")
        out.append(line)
        previous = "" if FENCE.match(line) else line
    return "\n".join(out)


def _when(t, now=None):
    """The list's group for a chat last written at `t`: Today, Previous 7 days or Older."""
    now = time.time() if now is None else now
    if time.localtime(t)[:3] == time.localtime(now)[:3]:
        return "Today"
    return "Previous 7 days" if now - t < 7 * DAY_S else "Older"


def chat_page(chat_id: str = ""):
    ui.add_css(CSS)
    with app.store() as s:
        chat = s.chat(int(chat_id)) if chat_id.isdigit() else None
    if chat_id and chat is None:
        with ui.column().classes("mb-page"):
            with style.header("Chat", "Talk to a model modelbench started."):
                ui.button("New chat", icon="add", on_click=lambda: ui.navigate.to("/chat")).props("outline")
            with style.card():
                style.empty("search_off", f"There is no chat {chat_id}; it may have been deleted.")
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
            state["chat"]["title"] = title
            if state.get("heading") is not None:
                state["heading"].text = title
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

    with ui.dialog() as rename_dialog, ui.card().classes("w-[26rem] max-w-full gap-3"):
        ui.label("Rename the chat").classes("text-base font-semibold")
        rename_box = ui.input("Title").classes("w-full").mark("chat-rename-input")
        rename_box.on("keydown.enter", save_rename)
        with ui.row().classes("w-full justify-end gap-2"):
            ui.button("Cancel", on_click=rename_dialog.close).props("flat")
            ui.button("Save", on_click=save_rename).mark("chat-rename-save")
    with ui.dialog() as delete_dialog, ui.card().classes("w-[26rem] max-w-full gap-3"):
        ui.label("Delete the chat").classes("text-base font-semibold")
        delete_text = ui.label("").classes("text-[var(--text-2)]")
        with ui.row().classes("w-full justify-end gap-2"):
            ui.button("Cancel", on_click=delete_dialog.close).props("flat")
            ui.button("Delete", color="negative", on_click=confirm_delete).mark("chat-delete-yes")

    @ui.refreshable
    def chat_list():
        _, session = _ready()
        running = session.model["name"] if session else None
        show_all = state["all"] or running is None
        with app.store() as s:
            items = s.chats(None if show_all else running)
        with ui.element("div").classes("head"):
            ui.label("Chats").classes("font-semibold")
            ui.label(str(len(items))).classes("mb-pill grey")
            ui.space()
            switch = ui.switch("all models", value=show_all).props("dense").classes("mb-chatsmall").mark("chat-all")
            switch.enabled = running is not None
            switch.tooltip("Show the chats of every model, not only the running one's" if running else
                           "No model runs: every model's chats are shown")
            switch.on_value_change(lambda e: (state.update(all=e.value), chat_list.refresh()))
        current = state["chat"]["id"] if state["chat"] else None
        with ui.element("div").classes("mb-chatscroll"):
            if not items:
                with ui.element("div").classes("px-2 py-3"):
                    style.empty("chat_bubble_outline", "No chats yet." if show_all else f"No chats with {running} yet.")
            group = None
            for item in items:
                when = _when(item["updated_at"])
                if when != group:
                    group = when
                    ui.label(when).classes("mb-chatgrp")
                with ui.element("div").classes("mb-chatitem" + (" on" if item["id"] == current else "")).on(
                        "click", lambda item=item: ui.navigate.to(f"/chat/{item['id']}")).mark(
                        f"chat-item-{item['id']}"):
                    with ui.element("div").classes("txt"):
                        ui.label(item["title"]).classes("t").tooltip(item["title"])
                        ui.label((f"{item['model']} · " if show_all else "") + _ago(item["updated_at"])).classes(
                            "mb-chatsmall t")
                    with ui.element("div").classes("acts"):
                        ui.button(icon="edit", on_click=lambda item=item: rename(item)).props(
                            "flat round dense size=sm").on("click.stop", lambda: None).tooltip("Rename").mark(
                            f"chat-rename-{item['id']}")
                        ui.button(icon="delete_outline", on_click=lambda item=item: delete(item)).props(
                            "flat round dense size=sm").on("click.stop", lambda: None).tooltip("Delete").mark(
                            f"chat-delete-{item['id']}")

    # the conversation and its settings

    def message(turn, model=None, live=False):
        """One message; an answer's parts (reasoning, text, numbers) as elements its stream fills in."""
        user = turn["role"] == "user"
        with ui.element("div").classes(f"mb-turn {turn['role']}") as box:
            with ui.element("div").classes("who"):
                with ui.element("div").classes("av"):
                    ui.icon("person" if user else "smart_toy", size="15px")
                ui.label("You" if user else model or "Assistant")
            if user:
                text = ui.label(turn["content"]).classes("body")
                return box, None, text, None
            with ui.expansion("Thinking", icon="psychology", value=live).classes("mb-think") as think_box:
                think = ui.label(turn.get("reasoning", "")).classes("txt")
            think_box.visible = bool(turn.get("reasoning"))
            text = ui.markdown(answer_markdown(turn["content"])).classes("mb-md")
            with ui.element("div").classes("meta") as meta_row:
                ui.icon("speed", size="14px")
                meta = ui.label(meta_text(turn.get("meta") or {}))
            meta_row.visible = bool(turn.get("meta"))
        return box, (think_box, think), text, (meta_row, meta)

    def empty_state(session):
        with ui.element("div").classes("mb-chatempty") as box:
            if session:
                ui.icon("forum", size="34px")
                ui.label("New conversation").classes("big")
                ui.label(f"Ask {session.model['name']} anything below. Each answer streams in with its speed and "
                         "first-token time; the system prompt and thinking switch sit beside the chat.")
            else:
                ui.icon("chat_bubble_outline", size="34px")
                ui.label("Nothing said yet.").classes("big")
                ui.label("Start a model to chat with it: pick one from the notice above.")
        return box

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
        speaker = model or (session.model["name"] if session else None)

        with ui.column().classes("mb-card mb-chatmain a-main gap-0"):
            with ui.element("div").classes("mb-chathead"):
                ui.icon("chat", size="18px").classes("text-[var(--text-3)]")
                state["heading"] = ui.label(state["chat"]["title"] if state["chat"] else "New chat").classes("ttl")
                if speaker:
                    style.pill(speaker, "primary" if session else "grey").classes(
                        "max-w-[45%] overflow-hidden text-ellipsis")
            if session is None:
                notice(model)
            area = ui.scroll_area().classes("mb-msgs")
            state["area"] = area
            with area:
                for turn in state["turns"]:
                    message(turn, speaker)
                state["empty"] = None
                if not state["turns"]:
                    state["empty"] = empty_state(session)
            if session is not None:
                with ui.element("div").classes("mb-composer"):
                    box = ui.input(placeholder=f"Message {session.model['name']}… (Enter sends)").props(
                        "autofocus").classes("flex-1").mark("chat-input")
                    state["box"] = box
                    box.on("keydown.enter", send)
                    ui.button("Send", icon="send", on_click=send).mark("chat-send")
        area.scroll_to(percent=1.0)

        with ui.column().classes("a-aside mb-aside"):
            with style.card():
                ui.label("Model").classes("ttl")
                if session:
                    ui.label(session.model["name"]).classes("font-medium mb-name")
                    style.pill("ready", "positive").tooltip("The server answers: the chat can go on")
                    ui.label(f"{session.model['name']} on {server_name} :{session.launch.port}").classes(
                        "mb-chatsmall")
                    style.kv([("Server", server_name), ("Port", session.launch.port),
                              ("Context", f"{session.launch.ctx:,} tokens"),
                              ("Profile", profile["name"] if profile else "none")])
                else:
                    ui.label(model or "No model").classes("font-medium mb-name")
                    style.pill("not running")
                    style.hint("This chat can be read but not continued until its model runs." if model else
                               "Chat talks only to a server modelbench started; start one to begin.")
            with style.card():
                ui.label("System prompt").classes("ttl")
                prompt = ui.textarea(value=state["system"], placeholder="none: the model's own behaviour").props(
                    "autogrow").classes("w-full").mark("chat-system")
                prompt.on_value_change(lambda e: state.update(system=e.value))
                style.hint(f"From the profile “{profile['name']}”. Edits here last for this chat only." if profile
                           and profile["system_prompt"] else "Sent before the conversation. Edits here last for "
                           "this chat only.")
                ui.label("Thinking").classes("ttl mt-1")
                own = (profile or {}).get("thinking") or "default"
                ui.toggle({"profile": f"Profile: {own}", **THINKING_CHOICES}, value=state["thinking"],
                          on_change=lambda e: state.update(thinking=e.value)).mark("chat-thinking")
                style.hint("Whether a reasoning model thinks before it answers: “Profile” keeps the profile's choice, "
                           "On and Off override it. The thinking shows folded above the answer.")
            last = state["last"] or next((t.get("meta") for t in reversed(state["turns"]) if t.get("meta")), None)
            with style.card():
                ui.label("Last answer").classes("ttl")
                with ui.element("div").classes("mb-chatstats"):
                    for value, key, tip in (
                            (f"{last['tps']:.1f}" if last and last.get("tps") else "-", "tok/s",
                             "Decode speed: output tokens per second while the answer streamed"),
                            (f"{last['ttft_s']:.2f} s" if last and last.get("ttft_s") is not None else "-",
                             "first token", "Time to first token: from sending to the first streamed token"),
                            (f"{last['tokens']:,}" if last and last.get("tokens") else "-", "tokens",
                             "Output tokens in the answer, thinking included")):
                        with ui.element("div").tooltip(tip):
                            ui.label(value).classes("v")
                            ui.label(key).classes("k")
                answers = sum(t["role"] == "assistant" for t in state["turns"])
                count = len(state["turns"])
                ui.label(f"{count} message{'s' * (count != 1)} in this chat, {answers} "
                         f"answer{'s' * (answers != 1)}" if count else "No answer yet in this chat.").classes(
                    "mb-chatsmall")

    def notice(model):
        """Why this chat can't go on, and the start that lets it."""
        others = list(SESSIONS.by_server.items())
        with ui.element("div").classes("mb-notice").mark("chat-notice"):
            ui.icon("info", size="18px")
            if model is None:
                text = ("The server is still loading." if others else "No server is running. Chat talks to a "
                        "server modelbench started.")
            elif others:
                name, other = others[0]
                text = f"This chat is with {model}; {other.model['name']} is running on {name}."
            else:
                text = f"This chat is with {model}. No server is running."
            ui.label(text).classes("txt")
            if model is not None and others:  # one model server at a time: the app's own one stops first
                ui.button(f"Stop {others[0][1].model['name']} and start {model}", icon="swap_horiz",
                          on_click=lambda: switch(others[0][0], model)).props("dense").classes("px-2").mark(
                    "chat-start-model")
            elif not others:
                ui.button(f"Start {model}" if model else "Start a model", icon="play_arrow",
                          on_click=lambda: open_start(model)).props("dense").classes("px-2").mark(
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
                if state.get("heading") is not None:
                    state["heading"].text = state["chat"]["title"]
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
                bubble, (think_box, think), answer, (meta_row, meta) = message(
                    {"role": "assistant", "content": ""}, session.model["name"], live=True)
            state["area"].scroll_to(percent=1.0)
            parts = {"think": [], "text": []}

            def on_chunk(reasoning, content):  # on the request's thread: only collects
                if reasoning:
                    parts["think"].append(reasoning)
                if content:
                    parts["text"].append(content)

            def show():
                think.text, answer.content = "".join(parts["think"]), answer_markdown("".join(parts["text"]))
                think_box.visible = bool(think.text)
                state["area"].scroll_to(percent=1.0)
            timer = ui.timer(LIVE_EVERY, show)
            try:
                streamed = await run.io_bound(session.adapter.stream, body, on_chunk)
            except Exception as exc:  # the server went away or refused: say so in the answer's place
                timer.cancel()
                show()
                answer.content = f"No answer: {exc}"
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
            think.text, think_box.visible, answer.content = reasoning, bool(reasoning), answer_markdown(text_out)
            meta.text, meta_row.visible = meta_text(numbers), True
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

    with ui.column().classes("mb-page"):
        with style.header("Chat", "Talk to a model modelbench started. Conversations are kept per model, and each "
                                  "answer shows its decode speed and first-token time."):
            ui.button("New chat", icon="add", on_click=lambda: ui.navigate.to("/chat")).props("outline").mark(
                "chat-new")
        with ui.element("div").classes("mb-chatwrap"):
            with ui.element("div").classes("mb-chat"):
                with ui.column().classes("mb-card mb-chatlist a-list gap-0"):
                    chat_list()
                view()
    ui.timer(WATCH_EVERY, watch)
    ui.timer(0.5, lambda: ui.run_javascript(  # the open chat in sight in a long list
        "document.querySelector('.mb-chatitem.on')?.scrollIntoView({block: 'nearest'})"), once=True)
