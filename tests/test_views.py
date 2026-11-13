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
