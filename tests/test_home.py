"""Home: what the PC is doing, through NiceGUI's in-process user simulation (no browser)."""

from types import SimpleNamespace

import pytest
from conftest import FAKE, FakeProbe
from nicegui.testing import user_simulation

from modelbench import config, procs, telemetry, ui
from modelbench.ui import system

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def fake_monitor(monkeypatch):
    """Home's machine card and the sidebar read the machine monitor: a fake one here, never this PC."""
    monitor = telemetry.Monitor(probe=lambda: FakeProbe(), every=0.05)
    monkeypatch.setattr(system, "MONITOR", monitor)
    yield monitor
    monitor.stop()


@pytest.fixture
def seeded(store):
    store.import_defaults(config.load_defaults())
    store.add_model("qwen-moe", "D:/models/Qwen3.6-35B-A3B-Q4_K_M.gguf", ctx=16384)
    store.add_server("fake", "llamacpp", FAKE, port=8099)
    model, server = store.model("qwen-moe")["id"], store.server("fake")["id"]
    run_id = store.new_run("suite", status="done", suite="speed", model_id=model, server_id=server, ctx=16384,
                           config={"ladder": [4096]},
                           result={"rungs": [{"rung": 4096, "n": 3, "prompt_tokens": 4100,
                                              "decode_tps": {"p50": 21.7}, "prefill_tps": {"p50": 900.0}}],
                                   "memory": {}})
    store.new_run("suite", status="done", suite="tool-use", model_id=model, server_id=server, ctx=16384,
                  result={"score": 0.75, "tests": [], "memory": {}})
    store.new_run("suite", status="queued", suite="speed", model_id=model, server_id=server)
    return store, run_id


async def test_home_shows_the_key_numbers_from_the_store(seeded):
    async with user_simulation(root=ui.root) as user:
        await user.open("/")
        await user.should_see("Runs this week")
        await user.should_see("21.7 tok/s")  # fastest decode
        await user.should_see("75 %")  # best quality
        await user.should_see("qwen-moe · tool-use")


async def test_home_shows_a_running_server_with_its_speed(seeded, monkeypatch):
    store, run_id = seeded
    store.add_lines(run_id, [
        (1, 1.0, 1.0, "llama-server", "stderr", "prompt eval time = ...", "prompt_timing",
         {"ms": 420.0, "tokens": 50, "tps": 119.0}),
        (2, 2.0, 2.0, "llama-server", "stderr", "eval time = ...", "eval_timing", {"ms": 2746.6, "tokens": 157,
                                                                                    "tps": 56.8})])
    session = SimpleNamespace(model={"name": "qwen-moe"}, server={"name": "fake"}, profile="moe-brain",
                              launch=SimpleNamespace(host="127.0.0.1", port=8099, ctx=8192), run_id=run_id,
                              running=True, loading=False, pid=None)
    monkeypatch.setitem(ui.SESSIONS.by_server, "fake", session)
    monkeypatch.setattr(procs, "running_model_servers", lambda: [("llama-server.exe", 4242)])
    async with user_simulation(root=ui.root) as user:
        await user.open("/")
        await user.should_see(marker="home-running-fake")
        await user.should_see("http://127.0.0.1:8099/v1")
        await user.should_see("moe-brain")
        await user.should_see("56.8 tok/s")
        await user.should_see("0.42 s")  # first token: the prompt's time
        await user.should_see("hands off")  # the server modelbench didn't start


@pytest.fixture
def startable(seeded, free_port, monkeypatch):
    """A server on a free port with a profile of its own, and telemetry without the machine."""
    store, run_id = seeded
    monkeypatch.setattr(telemetry, "Probe", FakeProbe)
    store.add_server("fake2", "llamacpp", FAKE, port=free_port)
    store.add_profile("moe-fast", "fake2", "qwen-moe", ctx=8192, start={"flash_attn": "on"}, flags=["--no-warmup"])
    yield store, run_id
    ui.SESSIONS.stop_all()  # never leave a fake server behind


async def test_quick_start_with_a_profile_starts_its_server(startable, no_other_servers):
    async with user_simulation(root=ui.root) as user:
        await user.open("/")
        user.find(marker="qs-profile").elements.pop().value = "moe-fast"
        assert user.find(marker="qs-server").elements.pop().value == "fake2"  # the profile names its server
        user.find(marker="qs-command").click()
        await user.should_see("--flash-attn on --no-warmup")
        user.find(marker="qs-start").click()
        await user.should_see("qwen-moe is ready on fake2", retries=100)
        await user.should_see(marker="home-running-fake2", retries=20)
    session = ui.SESSIONS.by_server["fake2"]
    assert session.profile == "moe-fast" and session.launch.ctx == 8192
    assert session.launch.flags[-3:] == ["--flash-attn", "on", "--no-warmup"]
    assert [r["id"] for r in startable[0].runs(profile="moe-fast")] == [session.run_id]  # on the profile's page


async def test_quick_start_is_refused_while_another_model_server_runs(startable, monkeypatch):
    monkeypatch.setattr(procs, "running_model_servers", lambda: [("llama-server.exe", 4242)])
    async with user_simulation(root=ui.root) as user:
        await user.open("/")
        user.find(marker="qs-server").elements.pop().value = "fake2"
        user.find(marker="qs-start").click()
        await user.should_see("Not started", retries=50)
    assert not ui.SESSIONS.by_server


async def test_a_hidden_widget_stays_hidden_and_the_order_and_machine_view_are_remembered(seeded):
    store, _ = seeded
    async with user_simulation(root=ui.root) as user:
        await user.open("/")
        await user.should_see(marker="widget-recent")
        user.find(marker="home-customize").click()
        user.find(marker="widget-show-recent").elements.pop().value = False
        await user.should_not_see(marker="widget-recent")
        user.find(marker="widget-up-machine").click()  # machine before running
        user.find(marker="machine-view").elements.pop().value = "rings"
        await user.open("/")  # a reload
        await user.should_see(marker="widget-kpis")
        await user.should_not_see(marker="widget-recent")
        assert user.find(marker="machine-view").elements.pop().value == "rings"
        await user.should_see("50 %", retries=50)  # FakeProbe's RAM, in the rings
    order = [w["id"] for w in store.setting("home_widgets")]
    assert order.index("machine") < order.index("running")
    assert {w["id"]: w["on"] for w in store.setting("home_widgets")}["recent"] is False
    assert store.setting("machine_view") == "rings"
