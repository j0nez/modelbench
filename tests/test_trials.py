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


# the full editor of briefs and tools (ticket 28)

async def test_a_brief_is_edited_in_full_system_prompt_workspace_files_tools_and_asset_paths(store, tmp_path):
    store.import_defaults(config.load_defaults())
    before = briefs.load("deep-game")
    assert before["system_prompt"] == "SMALL.txt" and "docs/TASKS.md" in before["workspace"]
    async with user_simulation(root=ui.root) as user:
        await user.open("/briefs?name=deep-game")
        await user.should_see("Edit brief deep-game")
        assert user.find(marker="brief-system-name").elements.pop().value == "SMALL.txt"
        assert "one small task per session" in user.find(marker="brief-system-text").elements.pop().value
        user.find(marker="brief-system-text").elements.pop().value = "You are one session. Do one task.\n"
        user.find(marker="brief-tools").elements.pop().value = ["shot"]
        user.find(marker="brief-asset-paths").elements.pop().value = "three.module.js = lib/three.module.js"
        user.find("Save brief").click()
        await user.should_see("saved brief deep-game")
        # a workspace file: pick it, change its text, save it
        await user.should_see(marker="brief-file-pick")
        user.find(marker="brief-file-pick").elements.pop().value = "workspace/docs/TASKS.md"
        user.find(marker="brief-file-text").elements.pop().value = "# Tasks\n\n- [ ] T01 first\n"
        user.find(marker="brief-file-save").click()
        await user.should_see("saved workspace/docs/TASKS.md")
    after = briefs.load("deep-game")
    assert after["tools"] == ["shot"] and after["asset_paths"] == {"three.module.js": "lib/three.module.js"}
    assert after["gate"] == before["gate"] and after["prompt"] == before["prompt"]  # the rest stays
    assert briefs.read_text("deep-game", "SMALL.txt") == "You are one session. Do one task.\n"
    assert briefs.read_text("deep-game", "workspace/docs/TASKS.md") == "# Tasks\n\n- [ ] T01 first\n"
    briefs.remove("deep-game", "workspace/docs/PROGRESS.md")
    assert "docs/PROGRESS.md" not in briefs.load("deep-game")["workspace"]


async def test_the_editor_refuses_files_outside_the_brief_and_places_it_does_not_edit(store, tmp_path):
    store.import_defaults(config.load_defaults())
    briefs.load("deep-game")
    for rel in ("../outside.txt", "workspace/../../outside.txt", "C:/Windows/x.txt", "brief.toml", "gate.json"):
        with pytest.raises(ValueError):
            briefs.read_text("deep-game", rel)
        with pytest.raises(ValueError):
            briefs.remove("deep-game", rel)
    with pytest.raises(ValueError, match="outside"):
        briefs.save({**briefs.load("deep-game")}, text_files={"../escape.txt": "x"})
    assert not (briefs.root() / "escape.txt").exists()


async def test_a_script_tool_is_made_and_edited_in_the_library(tmp_path, monkeypatch):
    import shutil

    from modelbench import tools
    library = tmp_path / "tools"
    shutil.copytree(tools.LIBRARY, library)
    monkeypatch.setattr(tools, "LIBRARY", library)
    made = tools.save_script("lint", "Run the linter", "`node lint.mjs` prints problems.", {"lint.mjs": "// lint\n"})
    assert made["kind"] == "script" and made["files"] == ["lint.mjs"] and "lint" in tools.names()
    assert (library / "lint" / "lint.mjs").read_text(encoding="utf-8") == "// lint\n"
    again = tools.save_script("lint", "Run it", "def", {"lint2.mjs": "// two\n"})
    assert again["files"] == ["lint2.mjs"] and not (library / "lint" / "lint.mjs").exists()
    assert again["hash"] != made["hash"]
    for bad in (("Lint", {"a": "x"}), ("lint", {}), ("lint", {"tool.toml": "x"}), ("lint", {"../x": "x"})):
        with pytest.raises(ValueError):
            tools.save_script(bad[0], "d", "d", bad[1])
    with pytest.raises(ValueError, match="only script tools"):
        tools.save_script("brain", "d", "d", {"a.js": "x"})
    async with user_simulation(root=ui.root) as user:
        await user.open("/briefs")
        user.find(marker="tool-name").elements.pop().value = "fmt"
        user.find(marker="tool-description").elements.pop().value = "Format files"
        user.find(marker="tool-definition").elements.pop().value = "`node fmt.mjs` formats."
        user.find(marker="tool-file-name").elements.pop().value = "fmt.mjs"
        user.find(marker="tool-file-text").elements.pop().value = "// fmt\n"
        user.find(marker="tool-file-add").click()
        await user.should_see("files: fmt.mjs")
        user.find(marker="tool-save").click()
        await user.should_see("saved tool fmt")
    assert tools.load("fmt")["description"] == "Format files"
