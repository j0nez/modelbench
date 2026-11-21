"""Gates (ticket 21): the structure, building on gates, versions, the library's checks on stored frames, replay."""

import json
import shutil
import sys

import pytest
from conftest import FIXTURES
from PIL import Image, ImageChops

from modelbench import gates

FRAMES = FIXTURES / "gates"


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELBENCH_HOME", str(tmp_path))
    return tmp_path


def evidence(folder, frames=None, **data):
    """An evidence folder: `frames` {name: PIL image or fixture file name}, the rest goes into evidence.json."""
    (folder / "frames").mkdir(parents=True, exist_ok=True)
    data.setdefault("frames", {})
    for name, frame in (frames or {}).items():
        img = Image.open(FRAMES / frame) if isinstance(frame, str) else frame
        img.save(folder / "frames" / f"{name}.png")
        data["frames"][name] = f"frames/{name}.png"
    (folder / "evidence.json").write_text(json.dumps(data), encoding="utf-8")
    return folder


def healthy(folder):
    start = Image.open(FRAMES / "healthy.png").convert("RGB")
    moved = ImageChops.offset(start, 40, 0)  # the camera turned: the frame shifted
    return evidence(folder, {"start": start, "after_input": moved}, loaded=True, console_errors=[], draw_calls=12)


def verdict(result):
    return {c["id"].split(".", 1)[1]: c["ok"] for c in result["checks"]}


def gameplay(**base):
    return {"name": "gameplay", "builds_on": [{"gate": "web-game", **base}],
            "checks": [{"id": "score_shows", "kind": "command_runs", "level": "fail",
                        "values": {"command": "exit 0"}}]}


def test_library_gates_seed_as_version_one():
    assert set(gates.names()) == {"web-game", "program-with-tests", "pygame"}
    assert gates.versions("web-game") == [1]


def test_building_on_a_gate_gives_the_union_of_checks():
    gates.save(gameplay())
    resolved = gates.resolve("gameplay")
    ids = [c["id"] for c in resolved["checks"]]
    web = [f"web-game.{c['id']}" for c in gates.load("web-game")["checks"]]
    assert ids == [*web, "gameplay.score_shows"]
    assert resolved["builds_on"] == [{"gate": "web-game", "version": 1}]
    assert {c["source"] for c in resolved["checks"]} == {"web-game@1", "gameplay@1"}


def test_taking_single_checks_and_changing_a_level():
    gates.save(gameplay(take=["draw_calls", "scene_not_flat"], levels={"scene_not_flat": "fail"}))
    checks = {c["id"]: c["level"] for c in gates.resolve("gameplay")["checks"]}
    assert checks == {"web-game.draw_calls": "fail", "web-game.scene_not_flat": "fail", "gameplay.score_shows": "fail"}


def test_taking_a_check_that_does_not_exist_is_refused():
    gates.save(gameplay(take=["no_such_check"]))
    with pytest.raises(ValueError, match="no_such_check"):
        gates.resolve("gameplay")


def test_editing_a_gate_makes_a_new_version_new_trials_use_it_stored_copies_keep_theirs():
    gates.save(gameplay())
    stored = gates.resolve("gameplay")  # what a trial started now keeps
    web = gates.load("web-game")
    web["checks"] = [c for c in web["checks"] if c["id"] != "scene_not_flat"]
    assert gates.save(web) == 2
    assert gates.versions("web-game") == [1, 2]
    fresh = gates.resolve("gameplay")
    assert fresh["builds_on"] == [{"gate": "web-game", "version": 2}]
    assert "web-game.scene_not_flat" not in [c["id"] for c in fresh["checks"]]
    assert stored["builds_on"] == [{"gate": "web-game", "version": 1}]
    assert "web-game.scene_not_flat" in [c["id"] for c in stored["checks"]]
    assert gates.load("web-game", 1)["version"] == 1  # version 1 is still on disk, unchanged


def test_a_pinned_version_stays_pinned():
    gates.save(gameplay(version=1))
    gates.save(gates.load("web-game"))
    assert gates.resolve("gameplay")["builds_on"] == [{"gate": "web-game", "version": 1}]


def test_circles_and_bad_structures_are_refused():
    gates.save({"name": "a", "builds_on": [{"gate": "b"}], "checks": []})
    gates.save({"name": "b", "builds_on": [{"gate": "a"}], "checks": []})
    with pytest.raises(ValueError, match="circle"):
        gates.resolve("a")
    with pytest.raises(ValueError, match="unknown kind"):
        gates.save({"name": "c", "checks": [{"id": "x", "kind": "magic", "level": "fail"}]})
    with pytest.raises(ValueError, match="level"):
        gates.save({"name": "c", "checks": [{"id": "x", "kind": "page_loads", "level": "maybe"}]})


def test_web_game_passes_a_healthy_page(tmp_path):
    result = gates.judge(gates.resolve("web-game"), healthy(tmp_path / "ev"))
    assert result["ok"], result
    assert all(verdict(result).values())


def test_web_game_fails_a_blank_canvas(tmp_path):
    black = Image.new("RGB", (1024, 768))
    ev = evidence(tmp_path / "ev", {"start": black, "after_input": black}, loaded=True, console_errors=[],
                  draw_calls=0)
    result = gates.judge(gates.resolve("web-game"), ev)
    assert not result["ok"]
    v = verdict(result)
    assert not v["draw_calls"] and not v["scene_not_sky"] and not v["input_moves_camera"]
    assert v["page_loads"] and v["no_console_errors"]


def test_web_game_fails_a_console_error(tmp_path):
    ev = healthy(tmp_path / "ev")
    data = json.loads((ev / "evidence.json").read_text())
    data["console_errors"] = ["Uncaught TypeError: scene.add is not a function"]
    (ev / "evidence.json").write_text(json.dumps(data))
    result = gates.judge(gates.resolve("web-game"), ev)
    assert not result["ok"]
    assert verdict(result) == {**{k: True for k in verdict(result)}, "no_console_errors": False}


@pytest.mark.parametrize("frame", ["sky-only.png", "ornith-sky.png"])
def test_web_game_fails_a_sky_only_frame(tmp_path, frame):
    """The stored last frames of B91 run 0011 (F076) and the ornith run (F077): meshes never added, only sky and HUD."""
    sky = Image.open(FRAMES / frame).convert("RGB")
    ev = evidence(tmp_path / "ev", {"start": sky, "after_input": ImageChops.offset(sky, 0, 3)}, loaded=True,
                  console_errors=[], draw_calls=4)
    result = gates.judge(gates.resolve("web-game"), ev)
    assert not result["ok"]
    assert not verdict(result)["scene_not_sky"]


def test_a_warn_check_does_not_decide_the_verdict(tmp_path):
    ev = healthy(tmp_path / "ev")
    flat = {"name": "flat", "checks": [{"id": "flat", "kind": "scene_not_flat", "level": "warn",
                                         "values": {"max_share": 0.01}}]}
    gates.save(flat)
    result = gates.judge(gates.resolve("flat"), ev)
    assert result["ok"] and not result["checks"][0]["ok"]


def program(tmp_path, passing):
    ws = tmp_path / "proj"
    ws.mkdir()
    (ws / "main.py").write_text("import sys\nprint('ok')\n")
    (ws / "calc.py").write_text(f"def add(a, b):\n    return a + b{'' if passing else ' + 1'}\n")
    (ws / "test_calc.py").write_text("from calc import add\n\n\ndef test_add():\n    assert add(2, 2) == 4\n\n\n"
                                     "def test_other():\n    assert True\n")
    return ws


def program_gate():
    base = gates.load("program-with-tests")
    py = f'"{sys.executable}"'
    return {"name": "calc", "builds_on": [{"gate": "program-with-tests", "take": []}], "checks": [
        {**base["checks"][0], "values": {"command": f"{py} main.py"}},
        {**base["checks"][1], "values": {"command": f"{py} -m pytest -q -p no:cacheprovider",
                                         "tests": ["test_calc.py::test_add"]}}]}


@pytest.mark.parametrize("passing", [True, False])
def test_program_with_tests_passes_and_fails_a_tiny_project(tmp_path, passing):
    gates.save(program_gate())
    result = gates.judge(gates.resolve("calc"), workspace=program(tmp_path, passing))
    assert result["ok"] is passing
    assert verdict(result) == {"command_runs": True, "tests_pass": passing}


def test_replay_judges_a_stored_trial_without_a_model(tmp_path):
    trial = tmp_path / "trial"
    healthy(trial / "gate")
    resolved = gates.resolve("web-game")
    assert gates.replay(resolved, trial)["ok"]
    shutil.copy(FRAMES / "sky-only.png", trial / "gate" / "frames" / "start.png")
    assert not gates.replay(resolved, trial)["ok"]


def test_the_web_collector_gathers_evidence_from_a_real_page(tmp_path):
    """gate_web.mjs on a tiny WebGL page in headless Edge (no model): it counts draw calls, records a console error,
    and the frame changes after a key press."""
    if not shutil.which("node") or not any(p.exists() for p in map(__import__("pathlib").Path, (
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"))):
        pytest.skip("needs node and Edge")
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "index.html").write_text("""<canvas id=c width=1024 height=768></canvas><script>
const gl = document.getElementById('c').getContext('webgl');
let r = 0.2;
addEventListener('keydown', () => { r = 0.9; });
function frame() { gl.clearColor(r, 0.5, 0.3, 1); gl.clear(gl.COLOR_BUFFER_BIT); gl.drawArrays(gl.POINTS, 0, 0);
  requestAnimationFrame(frame); }
frame(); console.error('deliberate');
</script>""")
    ev = gates.collect_web(gates.resolve("web-game"), ws, tmp_path / "gate", wait_ms=1500)
    data = json.loads((ev / "evidence.json").read_text())
    assert data["loaded"] and data["draw_calls"] > 0, data
    assert any("deliberate" in e for e in data["console_errors"])
    v = verdict(gates.judge(gates.resolve("web-game"), ev))
    assert v["input_moves_camera"] and not v["no_console_errors"]


def test_a_short_id_two_checks_share_is_refused_until_the_full_id_is_used():
    """middle builds on web-game and has its own draw_calls: `draw_calls` from middle could mean either."""
    gates.save({"name": "middle", "builds_on": [{"gate": "web-game"}],
                "checks": [{"id": "draw_calls", "kind": "draw_calls", "level": "warn", "values": {"min": 100}}]})
    gates.save({"name": "top", "builds_on": [{"gate": "middle", "levels": {"draw_calls": "warn"}}], "checks": []})
    with pytest.raises(ValueError, match="use the full id"):
        gates.resolve("top")
    gates.save({"name": "top", "builds_on": [{"gate": "middle", "levels": {"web-game.draw_calls": "warn"}}],
                "checks": []})
    levels = {c["id"]: c["level"] for c in gates.resolve("top")["checks"]}
    assert levels["web-game.draw_calls"] == "warn" and levels["middle.draw_calls"] == "warn"
    assert levels["web-game.page_loads"] == "fail"


def test_a_library_update_arrives_as_a_new_version_unless_the_owner_edited_since(tmp_path, monkeypatch):
    library = tmp_path / "library"
    (library / "gates").mkdir(parents=True)
    monkeypatch.setattr(gates, "LIBRARY", library)
    gate = {"name": "lib", "version": 1, "checks": [{"id": "a", "kind": "page_loads", "level": "fail"}]}
    path = library / "gates" / "lib.toml"
    path.write_text(gates.tomli_w.dumps(gate))
    assert gates.versions("lib") == [] and gates.names() == ["lib"]
    assert gates.versions("lib") == [1] and gates.load("lib")["library"] == 1
    path.write_text(gates.tomli_w.dumps({**gate, "version": 2, "checks": [*gate["checks"],
                                                                           {"id": "b", "kind": "draw_calls"}]}))
    assert gates.seed_library() == ["lib"] and gates.versions("lib") == [1, 2]
    assert gates.seed_library() == []  # taken once
    edited = gates.load("lib")
    assert gates.save(edited) == 3 and "library" not in gates.load("lib")  # the owner's edit carries no mark
    path.write_text(gates.tomli_w.dumps({**gate, "version": 3}))
    assert gates.seed_library() == [] and gates.versions("lib") == [1, 2, 3]  # the owner's edit stays newest


def test_a_collector_that_writes_no_evidence_is_an_error(tmp_path, monkeypatch):
    broken = tmp_path / "broken.mjs"
    broken.write_text("console.error('boom'); process.exit(3);")
    monkeypatch.setattr(gates, "WEB_COLLECTOR", broken)
    if not shutil.which("node"):
        pytest.skip("needs node")
    with pytest.raises(RuntimeError, match="exited 3 without evidence: boom"):
        gates.collect_web(gates.resolve("web-game"), tmp_path, tmp_path / "gate")
