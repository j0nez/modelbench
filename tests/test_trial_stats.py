"""Run stats of a trial (ticket 23): the numbers of omp session logs, the draft tokens of a server log, RAM and VRAM at
the start, the HWiNFO rows and the UTC times. The session logs are built here to the numbers the research findings
give for the recorded runs (F077, F099, F105, F076); no model, no server."""

import json
from pathlib import Path

import pytest
from PIL import Image

from modelbench import config, trial_stats

T0 = 1795715870.0  # 2026-11-26T17:57:50Z


def turn(tool=None, path=None, command=None, think=0, out=0, stop="toolUse", error=False, result="", name=None,
         message=None):
    return {"tool": tool, "args": {k: v for k, v in (("path", path), ("command", command)) if v}, "think": think,
            "out": out, "stop": stop, "error": error, "result": result, "message": message}


def session_log(path, turns, start=T0):
    """An omp session log (header, then per turn an assistant message and, for a tool call, its result)."""
    stamp = lambda n: trial_stats.utc(start + n)  # noqa: E731
    rows = [{"type": "session", "version": 3, "id": "x", "timestamp": stamp(0), "cwd": "w"}]
    for n, t in enumerate(turns, 1):
        content = [{"type": "thinking", "thinking": "x" * t["think"]}] if t["think"] else []
        if t["tool"]:
            content.append({"type": "toolCall", "id": f"c{n}", "name": t["tool"], "arguments": t["args"]})
        message = {"role": "assistant", "content": content, "stopReason": t["stop"], "usage": {"output": t["out"]}}
        if t["message"]:
            message["errorMessage"] = t["message"]
        rows.append({"type": "message", "timestamp": stamp(n), "message": message})
        if t["tool"]:
            result = {"role": "toolResult", "toolCallId": f"c{n}", "toolName": t["tool"],
                      "content": [{"type": "text", "text": t["result"]}]}
            if t["error"]:
                result["isError"] = True
            rows.append({"type": "message", "timestamp": stamp(n + 0.5), "message": result})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


SHOT = "node shot.mjs"
WARNED = "RESULT: scene looks empty\nWARNING: one colour covers 99 %"


def ornith():
    """F077: 47 turns, 1 abort, 0 loop-guard hits, 33,853 output tokens, 12 of 46 calls errored (read 6 of 15, edit 4
    of 10, goal 2 of 2), 5 shot runs that all printed a WARNING, reasoning turns of 30,198 / 6,809 / 6,052 characters,
    the session ending inside one of 12,832."""
    turns = [turn("read", "PROMPT.md", think=30198, out=9856, error=True)]
    turns += [turn("read", "game.js", think=6809, error=n < 5) for n in range(14)]  # 6 of 15 read errors
    turns += [turn("edit", "game.js", think=6052 if n == 0 else 0, error=n < 4) for n in range(10)]
    turns += [turn("goal", error=True) for _ in range(2)]
    turns += [turn("bash", command=SHOT, result=WARNED) for _ in range(5)]
    turns += [turn("write", "notes.md") for _ in range(10)]
    assert len(turns) == 42
    turns += [turn("bash", command="ls") for _ in range(4)]
    for t in turns[1:]:
        t["out"] = 533
    turns[-1]["out"] = 545
    turns += [turn(think=12832, out=0, stop="aborted")]
    assert sum(1 for t in turns if t["tool"]) == 46 and len(turns) == 47
    return turns


def tune(turns, want):
    """Pad the output tokens of `turns` so they add up to `want`."""
    turns[1]["out"] += want - sum(t["out"] for t in turns)
    return turns


def test_the_stats_of_the_ornith_session_match_the_findings_f077(tmp_path):
    session_log(tmp_path / "sessions" / "a.jsonl", tune(ornith(), 33853))
    history = tmp_path / "workspace" / "screens" / "history"
    history.mkdir(parents=True)
    for n, colour in enumerate(["red", "green", "green", "blue", "white"]):  # 5 frames, 4 distinct
        Image.new("RGB", (8, 8), colour).save(history / f"{n}.png")
    stats = trial_stats.session_stats(tmp_path, history)
    assert (stats["turns"], stats["aborts"], stats["loop_guard"], stats["output_tokens"]) == (47, 1, 0, 33853)
    assert stats["tool_errors"] == {"read": 6, "edit": 4, "goal": 2}
    assert stats["tool_calls"]["read"] == 15 and stats["tool_calls"]["edit"] == 10
    assert stats["longest_reasoning"] == 30198
    assert (stats["shot_runs"], stats["shot_warnings"], stats["screenshot_reads"]) == (5, 5, 0)
    assert (stats["frames"], stats["repeat_frames"]) == (5, 1)


def test_the_stats_of_the_mtp_session_match_the_findings_f099(tmp_path):
    """Run 1802: 78 turns, 1 abort, 0 loop-guard hits, 22 shot runs, 22 screenshot reads."""
    turns = [turn("bash", command=SHOT, result="RESULT: page loads cleanly") for _ in range(22)]
    turns += [turn("read", "screens/latest.png") for _ in range(22)]
    turns += [turn("edit", "game.js") for _ in range(33)] + [turn(stop="aborted", think=500)]
    assert len(turns) == 78
    session_log(tmp_path / "sessions" / "a.jsonl", turns)
    stats = trial_stats.session_stats(tmp_path)
    assert (stats["turns"], stats["aborts"], stats["loop_guard"]) == (78, 1, 0)
    assert (stats["shot_runs"], stats["screenshot_reads"], stats["shot_warnings"]) == (22, 22, 0)
    assert stats["tool_errors"] == {}


def test_a_shot_run_in_the_background_wait_tool_counts_its_warning_f105(tmp_path):
    turns = []
    for _ in range(9):
        turns += [turn("bash", command=f"{SHOT} --background", result="started"),
                  turn("wait", result=WARNED), turn("edit", "game.js")]  # a warning answered by an edit
    session_log(tmp_path / "sessions" / "a.jsonl", turns)
    stats = trial_stats.session_stats(tmp_path)
    assert (stats["shot_runs"], stats["shot_warnings"], stats["warning_then_edit"]) == (9, 9, 9)


def test_reading_the_screenshot_before_the_next_edit_is_not_ignoring_the_warning(tmp_path):
    turns = [turn("bash", command=SHOT, result=WARNED), turn("read", "screens/latest.png"), turn("edit", "game.js")]
    session_log(tmp_path / "sessions" / "a.jsonl", turns)
    assert trial_stats.session_stats(tmp_path)["warning_then_edit"] == 0


def test_the_loop_guard_and_a_log_cut_off_mid_line(tmp_path):
    turns = [turn("edit", "a"), turn(stop="error", message="Thinking loop detected: 455-character cycle 3x")]
    path = session_log(tmp_path / "sessions" / "a.jsonl", turns)
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"type": "message", "message": {"role": "assi')  # the log was cut while omp wrote
    stats = trial_stats.session_stats(tmp_path)
    assert (stats["turns"], stats["loop_guard"], stats["aborts"]) == (2, 1, 0)


def test_a_log_with_no_sessions_yields_an_empty_result(tmp_path):
    assert trial_stats.session_stats(tmp_path) == {}  # no sessions folder
    (tmp_path / "sessions").mkdir()
    assert trial_stats.session_stats(tmp_path) == {}  # an empty one
    path = tmp_path / "sessions" / "a.jsonl"
    path.write_text(json.dumps({"type": "session", "timestamp": "2026-11-26T17:57:49.807Z"}) + "\n", encoding="utf-8")
    assert trial_stats.session_stats(tmp_path) == {}  # a session that never took a turn
    assert trial_stats.render({}) == ["no session log with a turn"]


def test_session_times_are_utc_and_line_up_with_unix_seconds(tmp_path):
    session_log(tmp_path / "sessions" / "a.jsonl", [turn("edit", "a"), turn("edit", "b")])
    stats = trial_stats.session_stats(tmp_path)
    assert stats["started"] == T0 and stats["started_utc"] == "2026-11-26T17:57:50.000Z"
    assert stats["ended"] == T0 + 2.5 and stats["ended_utc"] == "2026-11-26T17:57:52.500Z"
    assert trial_stats.unix("2026-11-26T19:57:50+02:00") == T0 and trial_stats.unix("garbage") is None


SESSIONS = Path(__file__).parent / "fixtures" / "sessions"


def real_log(name, tmp_path):
    """A recorded session log (trimmed: only what the counts read) as the sessions folder of a trial."""
    folder = tmp_path / name
    (folder / "sessions").mkdir(parents=True)
    (folder / "sessions" / "s.jsonl").write_bytes((SESSIONS / f"{name}.jsonl").read_bytes())
    return folder


@pytest.mark.parametrize("name, expected", [
    # F077: run 0158 (47 turns, 1 abort, 33,853 output tokens, errors goal 2 / edit 4 / read 6, a 30,198-character
    # reasoning turn); `run-stats.py` of the research prints shot_with_warning 4 for it, and so do these stats
    ("ornith-0158", dict(turns=47, aborts=1, loop_guard=0, output_tokens=33853, longest_reasoning=30198,
                         tool_errors={"goal": 2, "edit": 4, "read": 6}, shot_runs=5, screenshot_reads=2,
                         shot_warnings=4, warning_then_edit=2)),
    # F099: run 1802 (78 turns, 1 abort, 22 shot runs, 22 screenshot reads); run-stats.py: 13 shot runs with a warning
    ("mtp-1802", dict(turns=78, aborts=1, loop_guard=0, output_tokens=14293, longest_reasoning=0, shot_runs=22,
                      screenshot_reads=22, shot_warnings=13, warning_then_edit=0)),
    # F105: run 0136 ran shot.mjs through the background wait tool: 9 warnings
    ("wait-0136", dict(turns=40, aborts=1, loop_guard=0, output_tokens=9893, shot_runs=9, shot_warnings=9,
                       screenshot_reads=4, warning_then_edit=4)),
    # a trial the app ran itself (run 298, omp 19): the stats of its own session log
    ("trial-298", dict(turns=22, aborts=0, loop_guard=0, output_tokens=15753, longest_reasoning=3673,
                       tool_errors={"read": 2, "bash": 1}, shot_runs=6, screenshot_reads=1, shot_warnings=0)),
])
def test_the_stats_of_recorded_session_logs_match_the_numbers_of_the_research(tmp_path, name, expected):
    """Real logs, trimmed to what the counts read (thinking kept at its length). The expected numbers are those of the
    findings and of `run-stats.py` run on the untrimmed logs."""
    stats = trial_stats.session_stats(real_log(name, tmp_path))
    assert {k: stats[k] for k in expected} == expected


def test_draft_tokens_of_a_real_llama_server_log():
    """The lines llama-server (b12588, ngram-simple drafting) printed in modelbench run 263: a request's `draft
    acceptance = ... (N accepted / M generated)` and the cumulative `common_specu: statistics` lines, which are not
    counted again. bmoe's MTP counts print in another format: not covered until a log of one is recorded."""
    lines = (Path(__file__).parent / "fixtures" / "llama-server-draft-run263.log").read_text(encoding="utf-8")
    assert trial_stats.draft_tokens(lines.splitlines()) == (1482, 7717)
    assert trial_stats.draft_tokens(["srv  update_slots: all slots are idle"]) is None
    assert trial_stats.draft_tokens(["slot print_timing: draft acceptance = 0.5 (    1 accepted /     2 generated), "
                                     "mean len = 2.00"]) == (1, 2)


def server_run(store, run_id, lines, ram=61.5):
    """The trial's server run (a row of its own) with log lines and a first telemetry tick."""
    store.add_model("m", "D:/x.gguf")
    store.add_server("s", "llamacpp", "x")
    sid = store.new_run("server", status="done", model_id=store.model("m")["id"], server_id=store.server("s")["id"],
                        family="llamacpp", started_at=T0 + 1)
    store.add_lines(sid, [(i, T0 + i, float(i), "llama", "stdout", text, None, None) for i, text in enumerate(lines)])
    store._insert("telemetry", [{"run_id": sid, "seq": 0, "t": T0, "t_rel": 0.0, "phase": "idle", "ram_pct": ram,
                                 "ram_used_mib": 19800.0, "gpu_used_mib": 1500.0, "gpu_total_mib": 8192.0}])
    return sid


def test_collect_gathers_the_trial_the_server_the_proxy_and_the_gate(store):
    store.add_model("t", "D:/t.gguf")
    store.add_server("t", "llamacpp", "x")
    sid = server_run(store, 0, ["draft acceptance rate = 0.3 (   29 accepted /    84 generated)"])
    rid = store.new_run("trial", status="done", model_id=store.model("t")["id"], server_id=store.server("t")["id"],
                        started_at=T0, ended_at=T0 + 60)
    folder = config.trial_dir(rid)
    session_log(folder / "sessions" / "a.jsonl", [turn("bash", command=SHOT, result=WARNED), turn("edit", "a")])
    (folder / "requests.jsonl").write_text(
        json.dumps({"utc": "2026-11-26T17:57:50.643Z", "method": "POST", "received": {}}) + "\n" +
        json.dumps({"utc": "2026-11-26T17:58:08.100Z", "method": "POST", "received": {}}) + "\n", encoding="utf-8")
    gate = {"ok": False, "checks": [{"id": "web-game.draw_calls", "kind": "draw_calls", "level": "fail", "ok": False,
                                     "detail": "0 draw calls"},
                                    {"id": "web-game.scene_not_flat", "kind": "scene_not_flat", "level": "warn",
                                     "ok": False, "detail": "flat"}]}
    store.update_run(rid, result={"server_run": sid, "gate": gate})
    stats = trial_stats.collect(store, rid)
    assert stats["turns"] == 2 and stats["shot_warnings"] == 1
    assert stats["proxy"] == {"requests": 2, "first_utc": "2026-11-26T17:57:50.643Z",
                              "last_utc": "2026-11-26T17:58:08.100Z"}
    assert stats["server"] == {"draft_accepted": 29, "draft_drafted": 84, "ram_pct_at_start": 61.5,
                               "ram_used_mib_at_start": 19800.0, "vram_used_mib_at_start": 1500.0,
                               "vram_total_mib": 8192.0}
    assert stats["gate"]["ok"] is False
    assert stats["gate"]["checks"]["web-game.draw_calls"] == {"level": "fail", "ok": False, "detail": "0 draw calls"}
    assert "hwinfo" not in stats  # the tests have no HWiNFO log
    text = "\n".join(trial_stats.render(stats))
    assert "29 accepted of 84 drafted" in text and "web-game.draw_calls FAIL (fail)" in text


def test_collect_names_the_hwinfo_rows_that_cover_the_trial(store, tmp_path, monkeypatch):
    rid = store.new_run("trial", status="done", started_at=T0, ended_at=T0 + 60)
    csv = tmp_path / "hwinfo1.CSV"
    csv.write_text("Date,Time", encoding="latin-1")
    store.set_setting("hwinfo_pattern", str(tmp_path / "hwinfo*.CSV"))
    span = {"first_row": 3, "last_row": 5, "rows": 3, "first_t": T0, "last_t": T0 + 60, "path": str(csv)}
    monkeypatch.setattr(trial_stats.hwinfo, "span", lambda run, path: span if path == csv else None)
    stats = trial_stats.collect(store, rid)
    assert stats["hwinfo"]["first_row"] == 3 and stats["hwinfo"]["last_utc"] == "2026-11-26T17:58:50.000Z"


@pytest.mark.parametrize("gate, expected", [(None, None), ({"ok": True, "checks": []}, None)])
def test_a_trial_without_a_gate_result_has_no_gate_stats(store, gate, expected):
    rid = store.new_run("trial", status="done", started_at=T0)
    store.update_run(rid, result={"gate": gate} if gate else {})
    assert trial_stats.collect(store, rid).get("gate") is expected


def test_the_cli_prints_the_stats_of_a_stored_trial(store, capsys):
    from modelbench.cli import main
    rid = store.new_run("trial", status="done", started_at=T0, ended_at=T0 + 60)
    session_log(config.trial_dir(rid) / "sessions" / "a.jsonl", tune(ornith(), 33853))
    main(["trial-stats", str(rid)])
    out = capsys.readouterr().out
    assert "turns 47, aborts 1, loop-guard hits 0" in out and "tool errors: edit 4, goal 2, read 6" in out
    main(["trial-stats", str(rid), "--json"])
    assert json.loads(capsys.readouterr().out)["longest_reasoning"] == 30198
    with pytest.raises(SystemExit, match="no run 99"):
        main(["trial-stats", "99"])


def test_the_cli_calibrates_and_promotes_a_check_from_a_cases_file(store, tmp_path, capsys):
    from PIL import Image

    from modelbench import gates
    from modelbench.cli import main
    gates.save({"name": "sky", "checks": [{"id": "not_sky", "kind": "scene_not_sky"}]})
    frames = Path(__file__).parent / "fixtures" / "gates"
    cases = []
    for name, frame, expect in (("sky", "sky-only.png", "fail"), ("healthy", "healthy.png", "pass")):
        folder = tmp_path / name
        (folder / "gate").mkdir(parents=True)
        Image.open(frames / frame).convert("RGB").save(folder / "gate" / "start.png")
        (folder / "gate" / "evidence.json").write_text(json.dumps({"frames": {"start": "start.png"}}), encoding="utf-8")
        cases.append({"name": name, "folder": str(folder), "expect": {"not_sky": expect}})
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(cases), encoding="utf-8")
    main(["gate-calibrate", "sky", str(path)])
    assert "sky.not_sky: agrees on 2 trials" in capsys.readouterr().out
    main(["gate-promote", "sky", "not_sky", str(path)])
    assert "sky v2: not_sky now decides the verdict" in capsys.readouterr().out
    assert gates.resolve("sky")["checks"][0]["level"] == "fail"
    cases[0]["expect"]["not_sky"] = "pass"  # a known verdict the replay cannot agree with
    path.write_text(json.dumps(cases), encoding="utf-8")
    with pytest.raises(SystemExit, match="disagree"):
        main(["gate-calibrate", "sky", str(path)])
