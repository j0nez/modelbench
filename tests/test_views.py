from modelbench import views

RUN = {
    "id": 9, "kind": "suite", "suite": "speed", "status": "done", "started_at": 1763040000.0, "model": "qwen3.5",
    "server": "llama-server", "backend": "CUDA", "ctx": 24576, "flags": ["tokens-calibrated"], "error": None,
    "ready_s": 3.85, "config": {"ladder": [512, 4096], "flags": ["--n-cpu-moe", "30"]},
    "provenance": {"model": {"quant": "Q4_K_M", "sha256": "abcdef0123456789"},
                   "server": {"version": "version: 12248 (abc)"},
                   "launch": {"flags": ["-ngl", "99", "--n-cpu-moe", "30"]}, "gpu": {"driver": "621.14"}},
    "result": {"rungs": [{"rung": 512, "prompt_tokens": 552, "decode_tps": {"p50": 59.4},
                          "prefill_tps": {"p50": 1481.2}, "ttft_ms": {"p50": 372.0}},
                         {"rung": 4096, "prompt_tokens": 4132, "decode_tps": {"p50": 58.44},
                          "prefill_tps": {"p50": 1829.0}, "ttft_ms": {"p50": 2259.0}}],
               "memory": {"ram_pct": 81.2, "commit_pct": 66.0, "gpu_used_mib": 7475.2, "ram_used_mib_net": 1331.2,
                          "commit_mib_net": 7475.2},
               "spill": None},
}


def test_result_row_has_provenance_speed_and_peak_memory():
    row = views.result_row(RUN)
    assert row["id"] == 9 and row["model"] == "qwen3.5" and row["quant"] == "Q4_K_M"
    assert row["server"] == "llama-server" and row["build"] == "version: 12248 (abc)" and row["backend"] == "CUDA"
    assert row["launch"] == "-ngl 99 --n-cpu-moe 30" and row["driver"] == "621.14" and row["sha256"] == "abcdef01"
    assert row["prompts"] == "552 / 4132"
    assert row["decode_tps"] == "59.4 / 58.4" and row["prefill_tps"] == "1481 / 1829" and row["ttft_ms"] == "372 / 2259"
    assert row["decode_first"] == 59.4  # sortable: the smallest prompt's decode
    assert (row["ram_pct"], row["commit_pct"], row["vram_gib"]) == (81.2, 66.0, 7.3)
    assert (row["ram_net_gib"], row["commit_net_gib"], row["spill"]) == (1.3, 7.3, "no")
    assert row["load_s"] == 3.85


def test_result_row_of_a_run_without_a_result():
    row = views.result_row({"id": 1, "kind": "check", "status": "failed", "started_at": 0, "model": None,
                            "server": None, "backend": None, "ctx": None, "flags": [], "error": "boom",
                            "ready_s": None, "config": {}, "provenance": {}, "result": {}, "suite": None})
    assert row["decode_tps"] == "" and row["decode_first"] is None and row["error"] == "boom"


def test_flags_text_round_trip():
    flags = ["-m", "D:\\models\\a b.gguf", "--n-cpu-moe", "30", "-ot", "blk\\.(1|2)\\.ffn_.*=CPU"]
    assert views.parse_flags(views.flags_text(flags)) == flags
    assert views.parse_flags('  --ubatch 512   --cache-mb 4000 ') == ["--ubatch", "512", "--cache-mb", "4000"]
    assert views.parse_flags("") == []


def test_memory_status_against_the_limits():
    status = views.memory_status({"ram_pct": 82.0, "commit_pct": 60.0, "commit_mib": 19660.8,
                                  "commit_limit_mib": 32768.0}, ram_limit=85, commit_limit=90)
    assert status["ram"] == {"pct": 82.0, "limit": 85, "level": "near"}
    assert status["commit"] == {"pct": 60.0, "limit": 90, "level": "ok", "gib": 19.2, "limit_gib": 32.0}
    assert views.memory_status({"ram_pct": 86.0}, 85, 90)["ram"]["level"] == "over"
    assert views.memory_status({}, 85, 90)["ram"]["pct"] is None


def test_a_quality_run_gives_a_row_per_test_with_its_model_and_server():
    from modelbench import views
    run = {"id": 7, "started_at": 0, "kind": "suite", "suite": "quality", "status": "done", "model": "9b",
           "server": "llama-server", "provenance": {"server": {"version": "b12248"}}, "flags": [],
           "result": {"score": 0.625, "tests": [
               {"test": "bfcl.simple", "n": 4, "score": 0.75, "passed": 3, "errors": 0, "loop_rate": 0.0,
                "text_loop_rate": 0.25, "terminations": {}, "turns": None, "output_tokens": 40, "time_s": 1.234},
               {"test": "agentdojo.banking", "n": 4, "score": 0.5, "passed": 2, "errors": 1, "loop_rate": 0.5,
                "text_loop_rate": 0.0, "terminations": {"done": 3, "max_steps": 1}, "turns": 6.5,
                "output_tokens": 300, "time_s": 20.0}]}}
    assert views.result_row(run)["quality"] == 0.625 and views.result_row(run)["tests"] == 2
    rows = views.quality_rows(run)
    assert [(r["test"], r["model"], r["server"], r["build"], r["score"]) for r in rows] == [
        ("bfcl.simple", "9b", "llama-server", "b12248", 0.75),
        ("agentdojo.banking", "9b", "llama-server", "b12248", 0.5)]
    assert rows[1]["ends"] == "done 3, max_steps 1"


def test_durations_and_a_run_timeline():
    assert [views.duration(s) for s in (None, 38.4, 252, 3780)] == ["-", "38 s", "4 m 12 s", "1 h 03 m"]
    run = {"status": "done", "queued_at": 990.0, "started_at": 1000.0, "ended_at": 1252.0, "ready_s": 7.2,
           "progress": {"measuring_at": 1010.0}}
    times = views.run_times(run)
    assert (times["took"], times["load"], times["measuring"], times["waited"]) == ("4 m 12 s", "7 s", "4 m 02 s",
                                                                                  "10 s")
    running = {**run, "status": "running", "ended_at": None}
    assert views.run_times(running, now=1060.0)["took"] == "1 m 00 s so far"
    assert views.took({"status": "queued", "started_at": 1000.0}) is None


def test_progress_and_its_eta():
    run = {"status": "running", "progress": {"phase": "measuring", "done": 3, "total": 12, "unit": "samples",
                                             "current": "bfcl.simple", "measuring_at": 1000.0}}
    p = views.progress(run, now=1060.0)
    assert (p["phase"], p["fraction"], p["eta_s"], p["current"]) == ("measuring", 0.25, 180.0, "bfcl.simple")
    loading = views.progress({"status": "running", "progress": {"phase": "loading"}})
    assert loading["phase"] == "loading the model" and loading["fraction"] is None and loading["eta_s"] is None
    done = views.progress({"status": "cancelled", "progress": {"done": 5, "total": 10, "measuring_at": 1.0}})
    assert done["phase"] == "cancelled" and done["eta_s"] is None


def test_request_speed_from_each_servers_log_line():
    assert views.request_speed({"kind": "eval_timing", "fields": {"tps": 56.8}}) == (56.8, None)
    assert views.request_speed({"kind": "prompt_timing", "fields": {"tps": 612.9}}) == (None, 612.9)
    answer = {"tokens": 265, "tps": 7.1, "prompt_tokens": 362, "prefill_s": 13.5, "prefill_tps": 27}
    decode, prefill = views.request_speed({"kind": "answer", "fields": answer})
    assert decode == 7.1 and round(prefill, 2) == 26.81  # the exact count over the time, not the rounded rate
    assert views.request_speed({"kind": "buffer", "fields": {}}) is None
    assert views.request_speed({"kind": None, "fields": None}) is None


def test_a_code_tests_row_shows_its_pass_rate_interval_and_base_score():
    from modelbench import views
    run = {"id": 8, "started_at": 0, "kind": "suite", "suite": "code", "status": "done", "model": "9b",
           "server": "llama-server", "provenance": {}, "flags": [], "result": {"score": 0.5, "tests": [
               {"test": "humaneval.plus", "n": 164, "score": 0.5, "passed": 82, "interval": [0.424, 0.576],
                "base": 0.55, "errors": 0, "loop_rate": 0.0, "text_loop_rate": 0.0, "terminations": {},
                "turns": None, "output_tokens": 200, "time_s": 5.0},
               {"test": "bfcl.simple", "n": 4, "score": 0.75, "passed": 3, "errors": 0, "loop_rate": 0.0,
                "text_loop_rate": 0.0, "terminations": {}, "turns": None, "output_tokens": 40, "time_s": 1.0}]}}
    code, older = views.quality_rows(run)
    assert (code["interval"], code["base"]) == ("42% to 58%", 0.55)
    assert (older["interval"], older["base"]) == (None, None)  # a run summarised before intervals


# a sessions run

def session(seq, verified, claimed, regressions=(), flags=(), rediscovery=(3, 1200), checks=None, calls=(), diff=""):
    """One stored session as Store.sessions returns it."""
    return {"seq": seq, "started_at": 1000.0 + seq, "time_s": 62.0, "end_reason": "ended", "turns": 5, "steps": 9,
            "input_tokens": 12000, "output_tokens": 800, "rediscovery_steps": rediscovery[0],
            "rediscovery_tokens": rediscovery[1], "commits": 1, "test_runs": 2, "files_changed": ["calc.py"],
            "claimed": list(claimed), "flags": list(flags), "loop": {"looped": False},
            "transcript": {"calls": list(calls), "answer": "", "reasoning": "", "finish_reason": "tool_calls",
                           "error": None, "tampered": []},
            "diff": diff, "bundle": f"session-{seq:02d}.bundle", "verified": list(verified),
            "regressions": list(regressions), "checks": checks or {}}


SESSIONS = [session(1, ["T1"], ["T1"]),
            session(2, [], ["T1"], regressions=["T1"], flags=["uncommitted"], rediscovery=(None, None)),
            session(3, ["T1", "T2"], ["T1", "T2", "T3"])]


def sessions_run(status="done", **result):
    from modelbench.quality import sessions
    summary = sessions.summarize(["T1", "T2", "T3"], SESSIONS, "session-cap") if status == "done" else {}
    return {"id": 5, "suite": "sessions", "status": status, "ctx": 32768, "progress": {},
            "config": {"project": "todo", "session_cap": 3},
            "result": {"project": "todo", "workflow": "default", "workspace": "work/run-5/workspace", **summary,
                       **result}}


def test_a_sessions_runs_timeline_has_a_row_per_session_with_its_tests_claims_and_rediscovery():
    rows = views.session_rows(sessions_run(), SESSIONS)
    assert [(r["seq"], r["passing"], r["new"], r["regressed"], r["claimed"]) for r in rows] == [
        (1, "1 of 3", "T1", "-", "T1"), (2, "0 of 3", "-", "T1", "T1"), (3, "2 of 3", "T1, T2", "-", "T1, T2, T3")]
    assert (rows[0]["rediscovery"], rows[1]["rediscovery"]) == ("3 calls, 1,200 tokens", "-")  # 2 changed no file
    assert (rows[1]["flags"], rows[0]["flags"]) == ("uncommitted", "-")
    assert (rows[0]["turns"], rows[0]["tokens"], rows[0]["time"], rows[0]["commits"], rows[0]["test_runs"]) == (
        "5 / 9", "12,000 / 800", "1 m 02 s", 1, 2)
    assert set(rows[0]) == {field for field, _ in views.SESSION_COLUMNS}


def test_the_timeline_says_how_each_handoff_went_and_what_the_harness_did():
    assert views._handoff_cell(None) == "agent" and views._handoff_cell({"kind": "harness"}) == "harness"
    assert views._handoff_cell({"kind": "schema", "status": "valid", "reason": None}) == "schema: valid"
    assert views._handoff_cell({"kind": "schema", "status": "invalid", "reason": "invalid: no next"}) == (
        "schema: invalid (invalid: no next)")
    assert views._harness_cell(None) == "-" and views._harness_cell({"cleared": 0, "guard_step": None}) == "-"
    assert views._harness_cell({
        "plan": {"status": "accepted", "size": 4}, "guard_step": 7, "cleared": 3, "observation_cuts": 2,
        "fault": {"kind": "cut", "applied": True, "what": "ended after 5 tool calls"},
        "lesson": {"added": True, "claim": "T2"}}) == (
        "plan accepted (4 features); guard at call 7; cleared 3 results; cut 2 results; fault cut: ended after 5 tool "
        "calls; lesson added for T2")
    assert views._harness_cell({"lesson": {"added": False, "why": "no lesson proposed"}}) == (
        "no lesson: no lesson proposed")


def test_a_sessions_runs_summary_comes_from_its_result_or_from_the_sessions_while_it_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELBENCH_HOME", str(tmp_path))
    done = views.session_summary(sessions_run(), SESSIONS)
    assert done["text"] == ("session-cap after 3 of at most 3 sessions: 67 % of the hidden tests passing, 2 of 3 "
                            "tickets verified · false claims T3 · missed claims none · 1 regression · 19,200 tokens, "
                            "13.5 tool calls and 93.0 s per verified ticket")
    assert done["workflow_text"].startswith("reset each-session · state json+log · plan fixed") and done["leaks"] == []
    assert done["curve"] == [0.333, 0.0, 0.667] and done["workspace"] == str(tmp_path / "work" / "run-5" / "workspace")
    # running: no summary stored yet, the tickets from the last session's hidden tests, the cap twice the tickets
    first = session(1, ["T1"], ["T1"], checks={t: {"passed": t == "T1", "output": ""} for t in ("T1", "T2", "T3")})
    running = {**sessions_run("running"), "config": {"project": "todo"}}
    live = views.session_summary(running, [first])
    assert live["text"] == ("running after 1 of at most 6 sessions: 33 % of the hidden tests passing, 1 of 3 tickets "
                            "verified · false claims none · missed claims none · 0 regressions · 12,800 tokens, 9.0 "
                            "tool calls and 62.0 s per verified ticket")
    assert views.session_summary({**running, "result": {}}, [])["workspace"] is None
    old = {k: v for k, v in sessions_run()["result"].items() if k not in ("steps", "steps_per_verified")}
    assert views.session_summary({**sessions_run(), "result": old}, SESSIONS)["text"].endswith(
        "19,200 tokens and 93.0 s per verified ticket")  # a result stored before steps were counted


def test_a_session_opened_shows_its_diff_cut_tool_calls_and_failing_hidden_tests():
    calls = [{"turn": 1, "name": "read_file", "arguments": {"path": "AGENTS.md"}, "result": "x" * 400, "error": None},
             {"turn": 2, "name": "run_tests", "arguments": {}, "result": "1 failed", "error": "tests failed"}]
    checks = {"T1": {"passed": True, "output": "ok"}, "T2": {"passed": False, "output": "assert 0 == 3"}}
    detail = views.session_detail(session(1, ["T1"], [], calls=calls, checks=checks, diff="+def add(a, b):"))
    assert detail["diff"] == "+def add(a, b):" and detail["bundle"] == "session-01.bundle"
    assert detail["calls"][0]["arguments"] == '{"path": "AGENTS.md"}'
    assert detail["calls"][0]["result"] == "x" * views.CALL_TEXT + " …"
    assert detail["calls"][1]["error"] == "tests failed"
    assert detail["failing"] == [("T2", "assert 0 == 3")] and detail["reach"] == []
    peek = session(2, [], [])
    peek["transcript"]["reach"] = [{"file": "tests/test_peek.py", "line": "open('../../hidden/t1.py')",
                                    "why": "a path above the project"}]
    assert views.session_detail(peek)["reach"] == [
        "tests/test_peek.py: open('../../hidden/t1.py') (a path above the project)"]


def test_a_sessions_suite_says_the_context_a_session_may_fill_and_its_queued_runs_their_project():
    need = views.ctx_need({"kind": "sessions", "config": {"project": "todo", "context_tokens": 8192,
                                                          "max_tokens": 512}})
    assert need == ("context: needs 8,192 tokens: a session's conversation may grow to 7,616 beside its reply; a run "
                    "with less gets 8,192, unless a ctx is given for it (its sessions then end sooner, context-full)")
    run = {"ctx": 32768, "suite": "sessions", "config": {"project": "todo", "ctx_raised": {"from": 16384, "for": "x"}}}
    assert views.ctx_note(run) == "ctx 32,768: raised from 16,384 to the context its suite asks for"
    short = {**run, "ctx": 8192, "config": {"project": "todo", "ctx_short": "x"}}
    assert "end sooner, context-full" in views.ctx_note(short) and "skipped" not in views.ctx_note(short)
    assert views.queued_what({"project": "todo", "session_cap": 0}) == "project todo, at most twice its tickets in " \
                                                                        "sessions"
    assert views.queued_what({"project": "todo", "session_cap": 4}) == "project todo, at most 4 sessions"
    assert views.queued_what({"tests": ["a", "b"], "limit": 5}) == "2 tests, 5 samples each"
    assert views.queued_what({"tests": ["a"], "per_cell": 3}) == "1 tests, 3 samples per cell"
    assert views.queued_what({"ladder": [512]}) == "ladder [512]"
