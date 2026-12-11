"""Chat: talk to a server the app started, conversations kept per model, through NiceGUI's in-process user simulation
(no browser) against the fake server."""

from types import SimpleNamespace

import pytest
from conftest import FAKE, FakeProbe
from nicegui.testing import user_simulation

from modelbench import config, procs, telemetry, ui
from modelbench.ui import chat, shell, system

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def fake_monitor(monkeypatch):
    """The sidebar reads the machine monitor: a fake one here, never this PC."""
    monitor = telemetry.Monitor(probe=lambda: FakeProbe(), every=0.05)
    monkeypatch.setattr(system, "MONITOR", monitor)
    yield monitor
    monitor.stop()


@pytest.fixture
def seeded(store):
    store.import_defaults(config.load_defaults())
    store.add_model("qwen-moe", "D:/models/Qwen3.6-35B-A3B-Q4_K_M.gguf", ctx=16384)
    store.add_model("gemma", "D:/models/gemma-4-12b-Q4_K_M.gguf", ctx=8192)
    return store


def fake_session(name="qwen-moe", server="fake"):
    """A ready server of the app's that the page only lists (nothing is sent to it)."""
    return SimpleNamespace(model={"name": name}, server={"name": server}, profile=None,
                           launch=SimpleNamespace(host="127.0.0.1", port=8099, ctx=8192), run_id=None,
                           running=True, loading=False, pid=None)


@pytest.fixture
def running(seeded, free_port, monkeypatch, no_other_servers):
    """qwen-moe on the fake llama-server, started from a profile with a sampler and thinking off."""
    monkeypatch.setattr(telemetry, "Probe", FakeProbe)
    seeded.add_server("fake2", "llamacpp", FAKE, port=free_port)
    seeded.add_profile("moe-chat", "fake2", "qwen-moe", sampler={"temperature": 0.3}, thinking="off")
    ui.SESSIONS.start("fake2", "qwen-moe", profile="moe-chat")
    yield seeded
    ui.SESSIONS.stop_all()  # never leave a fake server behind


async def test_a_chat_is_streamed_saved_listed_under_its_model_and_reopened(running):
    async with user_simulation(root=ui.root) as user:
        await user.open("/chat")
        await user.should_see("qwen-moe on fake2")
        user.find(marker="chat-input").type("Hello there")
        user.find(marker="chat-send").click()
        await user.should_see("w15", retries=100)  # the fake streams 16 words
        await user.should_see("tok/s", retries=20)
        await user.should_see("first token")
    [saved] = running.chats("qwen-moe")
    assert saved["title"] == "Hello there"
    system_message, user_message, answer = saved["messages"]
    assert system_message == {"role": "system", "content": ""}  # the profile has none; an empty one stays empty
    assert user_message == {"role": "user", "content": "Hello there"}
    assert answer["content"].startswith("w0 w1") and answer["meta"]["tps"] > 0 and answer["meta"]["tokens"] == 16
    async with user_simulation(root=ui.root) as user:
        await user.open(f"/chat/{saved['id']}")
        await user.should_see("Hello there")
        await user.should_see("w15")
        await user.should_see(marker=f"chat-item-{saved['id']}")


def test_a_request_carries_the_chat_the_system_prompt_and_the_profiles_sampler_and_thinking():
    adapter = SimpleNamespace(model_fields=lambda: {})
    turns = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello", "meta": {"tps": 9.0},
                                                   "reasoning": "hm"}, {"role": "user", "content": "And?"}]
    body = chat.request_body(adapter, turns, "Be brief.", "off", {"temperature": 0.3})
    assert body["messages"] == [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"},
                                {"role": "assistant", "content": "Hello"}, {"role": "user", "content": "And?"}]
    assert body["stream"] and body["temperature"] == 0.3
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "chat_template_kwargs" not in chat.request_body(adapter, turns, "", "on", {})


def test_a_chat_is_titled_from_its_first_message():
    assert chat.chat_title("  Write a   haiku\nabout rain ") == "Write a haiku about rain"
    assert chat.chat_title("x" * 100) == "x" * 59 + "…"


def test_a_list_straight_under_its_paragraph_is_rendered_as_a_list_but_code_is_left_alone():
    answer = "Steps:\n- one\n- two\n\n```\nx:\n- not a list\n```\n1. first"
    assert chat.answer_markdown(answer) == "Steps:\n\n- one\n- two\n\n```\nx:\n- not a list\n```\n1. first"


async def test_the_list_shows_the_running_models_chats_and_every_chat_on_the_switch(seeded, monkeypatch):
    mine = seeded.add_chat("qwen-moe", "About experts", [])
    other = seeded.add_chat("gemma", "About gemmas", [])
    monkeypatch.setitem(ui.SESSIONS.by_server, "fake", fake_session())
    monkeypatch.setattr(procs, "running_model_servers", lambda: [])
    async with user_simulation(root=ui.root) as user:
        await user.open("/chat")
        await user.should_see(marker=f"chat-item-{mine}")
        await user.should_not_see(marker=f"chat-item-{other}")
        user.find(marker="chat-all").click()
        await user.should_see(marker=f"chat-item-{other}")


async def test_a_chat_of_a_model_not_running_offers_to_start_it(seeded, monkeypatch):
    other = seeded.add_chat("gemma", "About gemmas", [{"role": "user", "content": "Which gemma?"}])
    monkeypatch.setattr(procs, "running_model_servers", lambda: [])
    async with user_simulation(root=ui.root) as user:
        await user.open(f"/chat/{other}")
        await user.should_see("Which gemma?")
        await user.should_see("No server is running")
        await user.should_see(marker="chat-start-model")
    monkeypatch.setitem(ui.SESSIONS.by_server, "fake", fake_session())
    async with user_simulation(root=ui.root) as user:
        await user.open(f"/chat/{other}")
        await user.should_see("qwen-moe is running on fake")
        await user.should_see("Stop qwen-moe and start gemma")  # the app's own server, stopped only on this click
        await user.should_not_see(marker="chat-input")


async def test_renaming_and_deleting_a_chat(seeded, monkeypatch):
    chat_id = seeded.add_chat("qwen-moe", "Old title", [])
    monkeypatch.setattr(procs, "running_model_servers", lambda: [])
    async with user_simulation(root=ui.root) as user:
        await user.open(f"/chat/{chat_id}")
        user.find(marker=f"chat-rename-{chat_id}").click()
        rename_box = user.find(marker="chat-rename-input")
        rename_box.clear().type("New title")
        user.find(marker="chat-rename-save").click()
        await user.should_not_see("Old title")
        assert seeded.chat(chat_id)["title"] == "New title"
        user.find(marker=f"chat-delete-{chat_id}").click()
        user.find(marker="chat-delete-yes").click()
        await user.should_not_see(marker=f"chat-item-{chat_id}")
    assert seeded.chat(chat_id) is None


async def test_chat_is_reachable_from_home_the_sidebars_server_card_and_ctrl_k(seeded, monkeypatch):
    monkeypatch.setitem(ui.SESSIONS.by_server, "fake", fake_session())
    monkeypatch.setattr(procs, "running_model_servers", lambda: [])
    assert ("Pages", "Chat") in [(h.group, h.label) for h in shell.find(shell.search_items(seeded), "chat")]
    async with user_simulation(root=ui.root) as user:
        await user.open("/")
        await user.should_see(marker="home-chat-fake")
        await user.should_see(marker="side-chat-fake")
        user.find(marker="side-chat-fake").click()
        await user.should_see(marker="chat-input")
