"""Briefs (ticket 21): the library's first briefs, saving and loading, and the Briefs page's form."""

import tomllib

import pytest
from conftest import FakeProbe
from nicegui.testing import user_simulation

from modelbench import briefs, config, gates, telemetry, ui
from modelbench.ui import system

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def fake_monitor(monkeypatch):
    monitor = telemetry.Monitor(probe=lambda: FakeProbe(), every=0.05)
    monkeypatch.setattr(system, "MONITOR", monitor)
    yield monitor
    monitor.stop()


async def test_the_first_briefs_ship_with_their_gates_references_and_assets(store):
    assert briefs.names() == ["deep-game", "pygame-snake", "threejs-voxel"]
    voxel = briefs.load("threejs-voxel")
    assert voxel["gate"] == "web-game" and voxel["network"] is False
    assert len(voxel["references"]) == 3 and "three.module.min.js" in voxel["assets"]
    assert "assets/three.module.min.js" in voxel["prompt"]
    assert briefs.gate(voxel)["name"] == "web-game"
    assert briefs.load("pygame-snake")["gate"] == "pygame"


async def test_a_saved_brief_keeps_its_files_and_refuses_an_unknown_gate(store):
    saved = briefs.save({"name": "tiny", "gate": "program-with-tests", "prompt": "Write a calculator.\nWith tests.",
                         "links": ["https://example.org", ""]},
                        files={"references": {"spec.md": b"# spec"}, "assets": {"lib.js": b"x"}})
    assert saved == {"name": "tiny", "gate": "program-with-tests", "network": False, "links": ["https://example.org"],
                     "prompt": "Write a calculator.\nWith tests.", "references": ["spec.md"], "assets": ["lib.js"],
                     "system_prompt": None, "tools": [], "asset_paths": {}, "workspace": []}
    assert ((briefs.root() / "tiny") / "references" / "spec.md").read_bytes() == b"# spec"
    with pytest.raises(KeyError):
        briefs.save({"name": "other", "gate": "no-such-gate", "prompt": "x"})
    with pytest.raises(ValueError):
        briefs.save({"name": "Bad Name", "gate": "web-game", "prompt": "x"})


async def test_a_brief_made_in_the_form_round_trips(store):
    store.import_defaults(config.load_defaults())
    async with user_simulation(root=ui.root) as user:
        await user.open("/briefs")
        await user.should_see("threejs-voxel: gate web-game v1")
        user.find(marker="brief-name").type("snake-tests")
        user.find(marker="brief-gate").elements.pop().value = "program-with-tests"
        user.find(marker="brief-prompt").type("Write snake logic with pytest tests.")
        user.find("Save brief").click()
        await user.should_see("saved brief snake-tests")
        await user.should_see("snake-tests: gate program-with-tests v1")
    data = tomllib.loads(((briefs.root() / "snake-tests") / "brief.toml").read_text(encoding="utf-8"))
    assert data == {"name": "snake-tests", "gate": "program-with-tests", "network": False, "links": [],
                    "prompt": "Write snake logic with pytest tests."}
    assert briefs.load("snake-tests")["prompt"] == data["prompt"]
    assert gates.names() == ["program-with-tests", "pygame", "web-game"]
