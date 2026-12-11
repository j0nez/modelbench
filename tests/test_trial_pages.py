"""The trial live view, list and clone form in NiceGUI's user simulation (ticket 24). Stored trials from
`trial_stub.py`; a stub agent under a real pseudo-terminal plays the running trial. No model, no browser."""

import os
import sys
import time
from pathlib import Path

import pytest
from conftest import FakeProbe
from nicegui import ui as nicegui_ui
from nicegui.testing import user_simulation
from trial_stub import LIVE_YML, PNG_A, make_trial

from modelbench import config, telemetry, trial_isolation, trial_view, ui
from modelbench import trial_terminal as tt
from modelbench.ui import system
from modelbench.ui import trial_view as page

pytestmark = pytest.mark.anyio
STUB = Path(__file__).parent / "stub_agent.py"


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def fake_monitor(monkeypatch, tmp_path):
    monitor = telemetry.Monitor(probe=lambda: FakeProbe(), every=0.05)
    monkeypatch.setattr(system, "MONITOR", monitor)
    live = tmp_path / "live" / "config.yml"
    live.parent.mkdir()
    live.write_text(LIVE_YML, encoding="utf-8")
    monkeypatch.setattr(trial_isolation, "live_config", lambda: live)  # never the owner's real config
    monkeypatch.setattr(page, "LIVE_EVERY", 0.2)
    yield monitor
    monitor.stop()


GATE = {"ok": False, "checks": [{"id": "loads-clean", "kind": "page", "level": "fail", "ok": False,
                                 "detail": "console error x"}]}


async def test_a_finished_trial_shows_its_stored_data(store):
    run_id = make_trial(store, gate=GATE, tags=("deep",))
    store.update_run(run_id, result={**store.run(run_id)["result"], "stats": {"turns": 7, "frames": 3,
                                                                                "repeat_frames": 1}})
    async with user_simulation(root=ui.root) as user:
        await user.open(f"/trials/{run_id}")
        await user.should_see(f"Trial {run_id}")
        await user.should_see("No live terminal")  # finished: stored data only
        await user.should_see("turns 7")
        await user.should_see("Gate: fails")
        await user.should_see("loads-clean")
        await user.should_see("console error x")
        await user.should_see("003-final.png (repeat)")  # the repeated frame is marked
        assert user.find(marker="trial-network").elements.pop().text == "soft-off"
        await user.should_see("shot (script)")
        await user.should_see("compaction.enabled: trial true, live false")
        await user.should_see("/v1/chat/completions")
        await user.should_see("temperature 0.6 (replaced)")
        await user.should_see("3 requests")
        user.find(marker="trial-file-src/main.js").click()
        await user.should_see("console.log('hi')")
        user.find(marker="trial-file-blob.bin").click()
        await user.should_see("binary file")


async def test_a_running_trial_shows_its_terminal_and_follows_new_screenshots_and_files(store):
    run_id = make_trial(store, status="running")
    folder = trial_view.folder(run_id)
    term = tt.start(str(run_id), [sys.executable, "-u", str(STUB)], cwd=config.home(), folder=folder)
    try:
        async with user_simulation(root=ui.root) as user:
            await user.open(f"/trials/{run_id}")
            await user.should_see("process running")
            await user.should_see("3 frames")
            await user.should_see("No gate verdict yet")
            (folder / "workspace" / "screens" / "history" / "004-new.png").write_bytes(PNG_A + b"new")
            (folder / "workspace" / "later.txt").write_text("later", encoding="utf-8")
            newest = folder / "workspace" / "screens" / "newest.png"
            newest.write_bytes(PNG_A + b"newest")
            os.utime(newest, (time.time() + 60, time.time() + 60))
            await user.should_see("latest: newest.png", retries=60)
            await user.should_see("4 frames", retries=60)
            await user.should_see("later.txt", retries=60)
    finally:
        term.stop()
        tt.forget(str(run_id))


async def test_the_list_filters_and_diffs_two_trials(store):
    a = make_trial(store, brief="deep-game", tags=("x",), folder=False)
    b = make_trial(store, brief="threejs-voxel", intervened=1, network=True, folder=False)
    async with user_simulation(root=ui.root) as user:
        await user.open("/trials")
        await user.should_see(f"#{a}")
        await user.should_see(f"#{b}")
        user.find(marker="trials-brief").elements.pop().value = "threejs-voxel"
        await user.should_not_see(f"#{a} ")
        await user.should_see(f"#{b} ")
        user.find(marker="trials-brief").elements.pop().value = None
        user.find(marker="trials-intervened").elements.pop().value = "no"
        await user.should_not_see(f"#{b} ")
        user.find(marker="trials-intervened").elements.pop().value = "any"
        user.find(marker="trials-a").elements.pop().value = a
        user.find(marker="trials-b").elements.pop().value = b
        user.find(marker="trials-diff").click()
        await user.should_see(marker="trials-diff-out")
        cells = [e.text for e in user.find(marker="trials-diff-out").elements.pop().descendants()
                 if isinstance(e, nicegui_ui.label)]  # a grid: setting, trial A's value, trial B's value
        for field, a_value, b_value in (("network", "soft-off", "on"), ("brief", "deep-game", "threejs-voxel")):
            at = cells.index(field)
            assert cells[at + 1:at + 3] == [a_value, b_value]


async def test_the_clone_form_is_prefilled_from_the_stored_trial(store):
    store.add_model("9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf", ctx=8192)
    store.add_server("fake-llama", "llamacpp", "fake", port=8099)
    store.add_profile("fake-9b", "fake-llama", "9b", ctx=4096)
    from modelbench import trials

    first = trials.enqueue(store, "deep-game", "fake-9b", changes={"omp": {"compaction": {"enabled": True}}},
                           notes="keep me", tags=["a", "b"], ticked=["shot"])
    async with user_simulation(root=ui.root) as user:
        await user.open(f"/trials/clone/{first}")
        await user.should_see(f"Clone of trial {first}")
        assert user.find(marker="trial-brief").elements.pop().value == "deep-game"
        assert user.find(marker="trial-profile").elements.pop().value == "fake-9b"
        assert user.find(marker="trial-tool-shot").elements.pop().value is True
        assert user.find(marker="trial-tool-browse").elements.pop().value is False
        assert user.find(marker="trial-notes").elements.pop().value == "keep me"
        assert user.find(marker="trial-tags").elements.pop().value == "a, b"
        assert '"compaction"' in user.find(marker="trial-changes").elements.pop().value
        user.find("Queue trial").click()
        await user.should_see("queued trial run")
    new = max(r["id"] for r in store.runs())
    assert new != first and store.run(new)["config"]["tags"] == ["a", "b"]


async def test_the_nav_and_launcher_still_open(store):
    async with user_simulation(root=ui.root) as user:
        await user.open("/trials/new")
        await user.should_see("New trial")
        await user.open("/trials")
        await user.should_see("New trial")  # the list links to the launcher
    assert nicegui_ui is not None
