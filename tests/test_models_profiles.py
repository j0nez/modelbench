"""Models & servers on one page or two, the profile list as a table or cards, and a profile's own page, through
NiceGUI's in-process user simulation (no browser)."""


import pytest
from conftest import FAKE, FakeProbe
from nicegui.testing import user_simulation

from modelbench import config, telemetry, ui
from modelbench.ui import system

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
def profiled(store):
    store.import_defaults(config.load_defaults())
    store.add_model("qwen-moe", "D:/models/Qwen3.6-35B-A3B-Q4_K_M.gguf", ctx=16384)
    store.add_server("fake", "llamacpp", FAKE, port=8099, flags=["-ngl", "99", "--no-mmap"])
    store.add_profile("moe-brain", "fake", "qwen-moe", ctx=8192, start={"flash_attn": "on", "n_cpu_moe": 30},
                      flags=["--no-warmup"], sampler={"top_k": 20}, thinking="off", system_prompt="Be brief.")
    store.add_profile("moe-other", "fake", "qwen-moe")
    return store




async def test_models_and_servers_share_a_page_by_default_and_servers_opens_its_tab(profiled, no_other_servers):
    async with user_simulation(root=ui.root) as user:
        await user.open("/servers")
        await user.should_see("Models & servers")
        assert user.find(marker="models-tabs").elements.pop().value == "servers"
        await user.should_see(marker="nav-models")
        await user.should_not_see(marker="nav-servers")
        await user.should_see("--no-mmap")  # a server's own flags, as chips
        await user.open("/models")
        assert user.find(marker="models-tabs").elements.pop().value == "models"
        await user.should_see("2 profiles")


async def test_models_and_servers_are_two_pages_when_the_setting_says_so(profiled, no_other_servers):
    profiled.set_setting("models_layout", "two")
    async with user_simulation(root=ui.root) as user:
        await user.open("/servers")
        await user.should_see(marker="nav-servers")
        await user.should_see(marker="start-fake")
        await user.should_not_see(marker="models-tabs")
        await user.should_not_see("Models & servers")
        await user.open("/models")
        await user.should_see("qwen-moe")
        await user.should_not_see(marker="start-fake")


async def test_the_layout_setting_is_changed_on_the_settings_page(profiled):
    async with user_simulation(root=ui.root) as user:
        await user.open("/settings")
        user.find(marker="layout-models").elements.pop().value = "two"
    assert profiled.setting("models_layout") == "two"


async def test_the_brains_servers_are_listed_hands_off(profiled, monkeypatch):
    from modelbench.ui import models
    monkeypatch.setattr(models, "_other_servers", lambda: [("llama-server.exe", 4242)])
    async with user_simulation(root=ui.root) as user:
        await user.open("/servers")
        await user.should_see("not modelbench's · hands off")
        await user.should_see("llama-server.exe")


async def test_a_models_test_button_opens_the_queue_with_it(profiled):
    async with user_simulation(root=ui.root) as user:
        await user.open("/models")
        user.find(marker="qwen-moe-test").click()
        await user.should_see(marker="queue-model")
        assert user.find(marker="queue-model").elements.pop().value == "qwen-moe"


async def test_the_profile_view_is_a_table_or_cards_and_remembered(profiled):
    async with user_simulation(root=ui.root) as user:
        await user.open("/profiles")
        await user.should_see(marker="profile-table")
        user.find(marker="profile-view").elements.pop().value = "cards"
        await user.should_see(marker="profile-cards")
        await user.should_not_see(marker="profile-table")
        await user.open("/profiles")
        await user.should_see(marker="profile-cards")
        await user.should_see("--no-warmup")
    assert profiled.setting("profile_view") == "cards"


def test_the_profile_list_filters_and_sorts():
    from modelbench.ui.profiles import shown
    rows = [{"name": n, "model": m, "server": s, "server_kind": "llamacpp", "ctx": c, "start": {}, "flags": []}
            for n, m, s, c in (("b-moe", "qwen-moe", "fake", 8192), ("a-dense", "gemma", "bmoe", None),
                               ("c-moe", "qwen-moe", "bmoe", 4096))]
    use = {"c-moe": (3, 200.0), "b-moe": (1, 100.0)}
    names = lambda **kw: [p["name"] for p in shown(rows, use, **kw)]  # noqa: E731
    assert names() == ["a-dense", "b-moe", "c-moe"]
    assert names(models=["qwen-moe"]) == ["b-moe", "c-moe"]
    assert names(servers=["bmoe"], models=["qwen-moe"]) == ["c-moe"]
    assert names(typed="QWEN bmoe") == ["c-moe"]  # every word, in name, model or server
    assert names(by="runs", desc=True) == ["c-moe", "b-moe", "a-dense"]
    assert names(by="ctx") == ["a-dense", "c-moe", "b-moe"]  # the model's own ctx first
    assert names(by="model", desc=True) == ["b-moe", "c-moe", "a-dense"]  # equal models stay in name order


async def test_the_profile_list_filters_by_model_and_remembers_its_sort(profiled):
    profiled.add_model("gemma", "D:/models/gemma.gguf", ctx=8192)
    profiled.add_profile("gemma-plain", "fake", "gemma")
    async with user_simulation(root=ui.root) as user:
        await user.open("/profiles")
        await user.should_see("3 profiles")
        user.find(marker="profile-model").elements.pop().value = ["gemma"]
        await user.should_see("1 of 3 profiles")
        await user.should_see(marker="gemma-plain-open")
        await user.should_not_see(marker="moe-brain-open")
        user.find(marker="profile-th-runs").trigger("click")
    assert profiled.setting("profile_sort") == {"by": "runs", "desc": True}


async def test_the_profile_page_shows_its_settings_command_and_runs(profiled):
    model, server = profiled.model("qwen-moe")["id"], profiled.server("fake")["id"]
    mine = [profiled.new_run("suite", status="done", suite=suite, model_id=model, server_id=server,
                             config={"profile": "moe-brain"}) for suite in ("speed", "tool-use")]
    profiled.new_run("suite", status="done", suite="speed", model_id=model, server_id=server,
                     config={"profile": "moe-other"})
    async with user_simulation(root=ui.root) as user:
        await user.open("/profiles")
        user.find(marker="moe-brain-open").click()
        await user.should_see("Runs with this profile")
        rows = user.find(marker="profile-runs").elements.pop().rows
        assert [r["id"] for r in rows] == mine[::-1]
        await user.should_see("Be brief.")
        await user.should_see("top_k")
        await user.should_see("--n-cpu-moe 30")  # in the command
        await user.should_see("2 runs")


async def test_the_profile_page_starts_duplicates_and_deletes(profiled, monkeypatch):
    started = []
    monkeypatch.setattr(ui.SESSIONS, "start", lambda *args: started.append(args))
    async with user_simulation(root=ui.root) as user:
        await user.open("/profiles/moe-brain")
        user.find(marker="moe-brain-start").click()
        await user.should_see("qwen-moe is ready on fake")
        user.find(marker="moe-brain-copy").click()
        await user.should_see(marker="profile-save")  # the copy's form, on the copy's page
        assert user.find(marker="profile-name").elements.pop().value == "moe-brain-copy"
        user.find(marker="profile-save").click()
        await user.should_see("moe-brain-copy saved")
        user.find(marker="moe-brain-copy-delete").click()
        user.find(marker="profile-ok").click()
        await user.should_see("moe-brain-copy deleted")
        await user.should_see(marker="profile-table")  # back on the list
    assert started[0][5] == "moe-brain"
    assert profiled.profile("moe-brain-copy") is None


async def test_editing_from_the_profile_page_uses_the_form(profiled):
    async with user_simulation(root=ui.root) as user:
        await user.open("/profiles/moe-brain")
        user.find(marker="moe-brain-edit").click()
        user.find(marker="profile-name").clear().type("moe-renamed")
        user.find(marker="profile-save").click()
        await user.should_see("moe-renamed saved")
        await user.should_see("Runs with this profile")
    assert profiled.profile("moe-renamed") is not None


def test_a_servers_flags_split_into_chips():
    from modelbench import views
    assert views.flag_groups(["-ngl", "99", "--no-mmap", "--n-gpu-layers", "-1", "-c", "8192"]) == [
        "-ngl 99", "--no-mmap", "--n-gpu-layers -1", "-c 8192"]
