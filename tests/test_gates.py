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


# ---- calibration and levels (ticket 23) ----

def attempt(tmp_path, name, frame):
    """A stored trial of one B91 attempt: its last frame as the gate evidence a replay reads."""
    folder = tmp_path / name
    img = Image.open(FRAMES / frame).convert("RGB") if isinstance(frame, str) else frame
    moved = img.copy()
    moved.paste((255, 255, 255), (100, 200, 400, 500))  # the view changed after the keys
    evidence(folder / "gate", {"start": img, "after_input": moved}, loaded=True, console_errors=[], draw_calls=4)
    return folder


def flat_brown():
    """B91 attempt 2 (F075): the camera against a brown block face, 74 % of the scene, a strip of sky, a few others."""
    img = Image.new("RGB", (1024, 768), (0x55, 0x55, 0x33))
    scene_top, scene_height = int(768 * 0.07), int(768 * 0.80)
    for share, colour in ((0.15, (0x87, 0xCE, 0xEB)), (0.11, (0x20, 0xA0, 0x20))):
        height = int(scene_height * share)
        img.paste(colour, (0, scene_top, 1024, scene_top + height))
        scene_top += height
    return img


def b91_cases(tmp_path):
    return [{"name": "attempt 2", "folder": attempt(tmp_path, "a2", flat_brown()),
             "expect": {"scene_not_flat": "fail"}},
            {"name": "attempt 3", "folder": attempt(tmp_path, "a3", "sky-only.png"),
             "expect": {"scene_not_sky": "fail", "draw_calls": "pass"}},
            {"name": "attempt 4", "folder": attempt(tmp_path, "a4", "ornith-sky.png"),
             "expect": {"scene_not_sky": "fail"}},
            {"name": "healthy", "folder": attempt(tmp_path, "ok", "healthy.png"),
             "expect": {"scene_not_sky": "pass", "scene_not_flat": "pass"}}]


def test_replay_of_the_stored_b91_frames_gives_the_expected_verdicts(tmp_path):
    """B96: attempts 3 and 4 fail the scene check, attempt 2 is flagged (a warn that does not change the verdict)."""
    resolved = gates.resolve("web-game")
    cases = {c["name"]: gates.replay(resolved, c["folder"]) for c in b91_cases(tmp_path)}
    assert [cases[n]["ok"] for n in ("attempt 2", "attempt 3", "attempt 4", "healthy")] == [True, False, False, True]
    flagged = [c for c in cases["attempt 2"]["checks"] if not c["ok"]]
    assert [(c["id"], c["level"]) for c in flagged] == [("web-game.scene_not_flat", "warn")]


def test_calibration_reports_per_check_whether_the_replays_agree_with_the_known_verdicts(tmp_path):
    resolved = gates.resolve("web-game")
    report = gates.calibrate(resolved, b91_cases(tmp_path))
    assert report["gate"] == "web-game" and report["agrees"] is True
    sky = report["checks"]["web-game.scene_not_sky"]
    assert sky["agrees"] and [(c["case"], c["expected"], c["got"]) for c in sky["cases"]] == [
        ("attempt 3", "fail", "fail"), ("attempt 4", "fail", "fail"), ("healthy", "pass", "pass")]
    # a known verdict the check gets wrong shows up: attempt 2 is not a sky frame
    wrong = gates.calibrate(resolved, [{"name": "attempt 2", "folder": tmp_path / "a2",
                                        "expect": {"scene_not_sky": "fail"}}])
    assert wrong["agrees"] is False and wrong["checks"]["web-game.scene_not_sky"]["cases"][0]["got"] == "pass"
    with pytest.raises(ValueError, match="no_such"):
        gates.calibrate(resolved, [{"name": "x", "folder": tmp_path, "expect": {"no_such": "fail"}}])


def sky_gate():
    return {"name": "sky", "checks": [{"id": "not_sky", "kind": "scene_not_sky"}]}  # no level: a new check


def test_a_new_check_starts_at_warn_and_a_warn_check_does_not_change_the_verdict(tmp_path):
    gates.save(sky_gate())
    resolved = gates.resolve("sky")
    assert resolved["checks"][0]["level"] == "warn"
    result = gates.replay(resolved, attempt(tmp_path, "t", "sky-only.png"))
    assert result["ok"] is True and result["checks"][0]["ok"] is False


def test_after_promotion_the_check_decides_and_the_gate_records_when(tmp_path):
    gates.save(sky_gate())
    folder = attempt(tmp_path, "t", "sky-only.png")
    cases = [{"name": "sky", "folder": folder, "expect": {"not_sky": "fail"}},
             {"name": "healthy", "folder": attempt(tmp_path, "ok", "healthy.png"), "expect": {"not_sky": "pass"}}]
    report = gates.calibrate(gates.resolve("sky"), cases)
    assert gates.promote("sky", "not_sky", report, now="2026-11-26T20:00:00Z") == 2
    promoted = gates.resolve("sky")
    check = promoted["checks"][0]
    assert check["level"] == "fail" and check["promoted"] == {"at": "2026-11-26T20:00:00Z", "cases": 2}
    assert gates.replay(promoted, folder)["ok"] is False
    assert gates.load("sky", 1)["checks"][0].get("level") is None  # version 1 is as it was: warn
    # a trial that kept the old resolved copy still judges as it did
    assert gates.replay({**promoted, "checks": [{**check, "level": "warn"}]}, folder)["ok"] is True


def test_a_check_is_promoted_only_after_a_calibration_that_agrees_with_known_trials(tmp_path):
    gates.save(sky_gate())
    folder = attempt(tmp_path, "t", "healthy.png")
    wrong = gates.calibrate(gates.resolve("sky"), [{"name": "h", "folder": folder, "expect": {"not_sky": "fail"}}])
    with pytest.raises(ValueError, match="disagrees"):
        gates.promote("sky", "not_sky", wrong)
    with pytest.raises(ValueError, match="no calibration"):
        gates.promote("sky", "not_sky", gates.calibrate(gates.resolve("sky"), []))
    other = gates.calibrate(gates.resolve("web-game"), b91_cases(tmp_path))
    with pytest.raises(ValueError, match="another gate"):
        gates.promote("sky", "not_sky", other)
    assert gates.versions("sky") == [1]  # nothing was written


def test_promoting_a_check_a_gate_builds_on_changes_its_level_in_the_building_gate(tmp_path):
    gates.save({"name": "game", "builds_on": [{"gate": "web-game"}], "checks": []})
    report = gates.calibrate(gates.resolve("game"), b91_cases(tmp_path))
    gates.promote("game", "scene_not_flat", report, now="2026-11-26T20:00:00Z")
    levels = {c["id"]: c["level"] for c in gates.resolve("game")["checks"]}
    assert levels["web-game.scene_not_flat"] == "fail" and levels["web-game.scene_not_sky"] == "fail"
    assert gates.versions("web-game") == [1]  # the gate built on is untouched
    assert {c["id"]: c["level"] for c in gates.resolve("web-game")["checks"]}["web-game.scene_not_flat"] == "warn"


def test_the_ornith_run_of_f077_fails_the_draw_call_check_on_its_real_evidence(tmp_path):
    """Run 0158's workspace judged by the real collector (headless Edge, once, by hand): 0 draw calls, a sky frame."""
    folder = tmp_path / "0158"
    shutil.copytree(FRAMES / "ornith-0158" / "gate", folder / "gate")
    report = gates.calibrate(gates.resolve("web-game"), [
        {"name": "ornith 0158", "folder": folder,
         "expect": {"draw_calls": "fail", "scene_not_sky": "fail", "page_loads": "pass"}},
        {"name": "healthy", "folder": attempt(tmp_path, "ok", "healthy.png"),
         "expect": {"draw_calls": "pass", "scene_not_sky": "pass"}}])
    assert report["agrees"] is True, report
    assert report["checks"]["web-game.draw_calls"]["cases"][0]["detail"].startswith("0 draw calls")


def test_promoting_a_check_the_gate_does_not_have_is_refused_and_writes_nothing(tmp_path):
    gates.save({"name": "game", "builds_on": [{"gate": "web-game", "take": ["draw_calls"]}], "checks": []})
    healthy_case = {"name": "healthy", "folder": attempt(tmp_path, "ok", "healthy.png"),
                    "expect": {"draw_calls": "pass"}}
    report = gates.calibrate(gates.resolve("game"), [healthy_case])
    with pytest.raises(ValueError, match="no such check"):
        gates.promote("game", "scene_not_flat", report)  # taken out of this gate: it is not one of its checks
    with pytest.raises(ValueError, match="no such check"):
        gates.promote("game", "nonsense", report)
    assert gates.versions("game") == [1]


def test_a_promoted_level_carried_through_builds_on_is_honoured_by_a_gate_on_top_and_is_an_owner_edit(tmp_path):
    gates.save({"name": "game", "builds_on": [{"gate": "web-game"}], "checks": []})
    gates.save({"name": "top", "builds_on": [{"gate": "game"}], "checks": []})
    report = gates.calibrate(gates.resolve("game"), b91_cases(tmp_path))
    gates.promote("game", "scene_not_flat", report, now="2026-11-26T20:00:00Z")
    flat = {c["id"]: c for c in gates.resolve("top")["checks"]}["web-game.scene_not_flat"]
    assert flat["level"] == "fail" and flat["promoted"] == {"at": "2026-11-26T20:00:00Z", "cases": 2}
    # a promoted version is an owner edit: it drops the library marker, so a library update does not replace it
    web = gates.calibrate(gates.resolve("web-game"), b91_cases(tmp_path))
    version = gates.promote("web-game", "scene_not_flat", web)
    assert "library" not in gates.load("web-game", version)
    assert gates.seed_library() == [] and gates.versions("web-game") == [1, version]


def test_a_collector_over_its_timeout_leaves_no_process_behind(tmp_path, monkeypatch):
    """node is killed with whatever it started (the browser): a child of the collector is gone after the timeout."""
    import time

    import psutil
    if not shutil.which("node"):
        pytest.skip("needs node")
    pidfile = tmp_path / "child.pid"
    collector = tmp_path / "hang.mjs"
    collector.write_text(
        "import { spawn } from 'node:child_process'; import { writeFileSync } from 'node:fs';\n"
        f"const c = spawn({json.dumps(sys.executable)}, ['-c', 'import time; time.sleep(120)'], "
        "{ stdio: 'ignore' });\n"
        f"writeFileSync({json.dumps(str(pidfile))}, String(c.pid));\n"
        "setInterval(() => {}, 1000);\n", encoding="utf-8")
    monkeypatch.setattr(gates, "WEB_COLLECTOR", collector)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="did not run"):
        gates.collect_web(gates.resolve("web-game"), tmp_path, tmp_path / "gate", timeout=3)
    assert time.monotonic() - started < 30
    child = int(pidfile.read_text())
    deadline = time.monotonic() + 10
    while psutil.pid_exists(child) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not psutil.pid_exists(child)
