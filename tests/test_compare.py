"""A comparison of a reference run with others: deltas per metric, aligned by (prompt size, repetition), noise shown as
no difference, and the rules (slots, context, prompt cache, spill, provenance)."""

import pytest

from modelbench import compare


@pytest.fixture
def seed(store):
    store.add_model("qwen-moe", "D:/models/Qwen3.6-35B-A3B-Q4_K_M.gguf", ctx=16384)
    store.add_server("llama", "llamacpp", "C:/tools/llama.cpp/llama-server.exe", port=8090)
    store.add_model("gemma", "D:/models/gemma-4-12b-Q4_K_M.gguf", ctx=16384)
    server = store.server("llama")["id"]

    def make(decode, prefill=(1500.0, 1510.0, 1490.0), ctx=16384, flags=(), parallel="1", sha="abc123",
             launch=("-ngl", "99"), spill=None, peak_ram=8000.0, model="qwen-moe", config=None):
        run_id = store.new_run(
            "suite", status="done", suite="speed", model_id=store.model(model)["id"], server_id=server, ctx=ctx,
            backend="CUDA", family="llamacpp", flags=list(flags), config=config or {},
            command=["llama-server.exe", "-c", str(ctx), "--parallel", parallel, *launch],
            provenance={"model": {"quant": "Q4_K_M", "sha256": sha}, "server": {"version": "b7000"},
                        "launch": {"ctx": ctx, "flags": list(launch)}, "gpu": {"driver": "621.14"}},
            result={"rungs": [{"rung": 512, "n": len(decode), "prompt_tokens": 552,
                               "decode_tps": {"p50": sorted(decode)[len(decode) // 2]},
                               "prefill_tps": {"p50": sorted(prefill)[len(prefill) // 2]},
                               "ttft_ms": {"p50": 370.0, "p90": 380.0, "p95": 385.0, "p99": 390.0}}],
                    "memory": {"ram_used_mib": peak_ram, "ram_used_mib_net": peak_ram - 6000},
                    "spill": spill})
        store.add_sample(run_id, {"rung": 512, "rep": -1, "warmup": 1, "t": 0.0, "decode_tps": 1.0,
                                  "prefill_tps": 1.0, "ttft_ms": 9999.0})
        for rep, (d, p) in enumerate(zip(decode, prefill, strict=True)):
            store.add_sample(run_id, {"rung": 512, "rep": rep, "warmup": 0, "t": 1.0 + rep, "decode_tps": d,
                                      "prefill_tps": p, "ttft_ms": 552 / p * 1000})
        store.add_telemetry(run_id, [{"seq": i, "t": 100.0 + i, "t_rel": float(i), "phase": phase,
                                      "ram_used_mib": peak_ram - 10 * (3 - i), "commit_mib": 12000.0,
                                      "gpu_used_mib": 6000.0, "adapter_shared_mib": 80.0}
                                     for i, phase in enumerate(("idle", "loading", "steady", "steady"))])
        return run_id

    return store, make


def _delta(comparison, run_id, metric, rung=512):
    other = next(o for o in comparison["others"] if o["run"]["id"] == run_id)
    return next(d for d in other["deltas"] if d["metric"] == metric and d["rung"] == rung)


def test_a_clear_gain_is_better_and_noise_is_no_difference(seed):
    store, make = seed
    base = make([50.0, 51.0, 49.0])
    faster = make([60.0, 61.0, 59.5])
    same = make([50.5, 49.0, 50.8])
    result = compare.compare(store, base, [faster, same])

    gain = _delta(result, faster, "decode_tps")
    assert gain["base"] == pytest.approx(50.0)
    assert gain["other"] == pytest.approx(60.17, abs=0.01)
    assert gain["delta"] == pytest.approx(10.17, abs=0.01)
    assert gain["pct"] == pytest.approx(20.3, abs=0.1)
    assert gain["pairs"] == 3  # the warmups are left out
    assert gain["verdict"] == "better"
    assert _delta(result, same, "decode_tps")["verdict"] == "no difference"


def test_lower_is_better_for_latency(seed):
    store, make = seed
    base = make([50.0, 51.0, 49.0])
    slower_prefill = make([50.0, 51.0, 49.0], prefill=(1000.0, 1005.0, 995.0))
    ttft = _delta(compare.compare(store, base, [slower_prefill]), slower_prefill, "ttft_ms")
    assert ttft["delta"] > 0
    assert ttft["verdict"] == "worse"


def test_provenance_differences_are_named(seed):
    store, make = seed
    base = make([50.0, 51.0, 49.0])
    other = make([50.0, 51.0, 49.0], sha="fff999", launch=("-ngl", "99", "--n-cpu-moe", "24"))
    result = compare.compare(store, base, [other])
    assert result["provenance"]["differs"] == {"sha256", "launch"}
    rows = {r["field"]: r for r in result["provenance"]["rows"]}
    assert rows["sha256"]["values"] == ["abc123", "fff999"]
    assert rows["launch"]["values"][1] == "-ngl 99 --n-cpu-moe 24"
    assert {"quant", "server", "build", "backend", "ctx", "slots", "driver"} <= rows.keys()


def test_other_slot_counts_are_shown_apart_and_another_context_is_said(seed):
    store, make = seed
    base = make([50.0, 51.0, 49.0])
    two_slots = make([50.0, 51.0, 49.0], parallel="2")
    bigger_ctx = make([50.0, 51.0, 49.0], ctx=32768)
    result = compare.compare(store, base, [two_slots, bigger_ctx])
    assert [o["run"]["id"] for o in result["others"]] == [bigger_ctx]
    assert result["apart"] == [{"run_id": two_slots, "reason": "2 slots, the reference run has 1"}]
    assert any("context" in note and "32768" in note for note in result["notes"])


def test_two_models_compare_only_at_the_same_sampler_and_one_model_at_any(seed):
    store, make = seed
    greedy = {"sampler": {"temperature": 0.0}, "sampler_source": "default"}
    card = {"sampler": {"temperature": 0.6}, "sampler_source": "profile", "profile": "card"}
    base = make([50.0, 51.0, 49.0], config=greedy)
    same_model_at_card = make([50.0, 51.0, 49.0], config=card)
    other_at_greedy = make([50.0, 51.0, 49.0], model="gemma", config=greedy)
    other_at_card = make([50.0, 51.0, 49.0], model="gemma", config=card)
    result = compare.compare(store, base, [same_model_at_card, other_at_greedy, other_at_card])
    assert [o["run"]["id"] for o in result["others"]] == [same_model_at_card, other_at_greedy]
    [(run_id, reason)] = [(a["run_id"], a["reason"]) for a in result["apart"]]
    assert run_id == other_at_card
    assert reason == ("another model at another sampler (temperature 0.6 (profile card); the reference run: "
                      "temperature 0.0 (the default sampler)): two models compare only at the same sampler")
    rows = {r["field"]: r for r in result["provenance"]["rows"]}
    assert rows["sampler"]["values"][:2] == ["temperature 0.0 (the default sampler)", "temperature 0.6 (profile card)"]


def test_a_prompt_cache_run_is_apart_and_spill_is_in_the_label(seed):
    store, make = seed
    base = make([50.0, 51.0, 49.0], spill="proc_shared_mib rose 900 MiB")
    cached = make([50.0, 51.0, 49.0], flags=("nonconforming",))
    result = compare.compare(store, base, [cached])
    assert result["others"] == []
    assert result["apart"][0]["run_id"] == cached
    assert "prompt cache" in result["apart"][0]["reason"]
    assert "spill" in result["base"]["label"]


def test_memory_peaks_and_load_are_single_value_deltas(seed):
    store, make = seed
    base = make([50.0, 51.0, 49.0], peak_ram=8000.0)
    bigger = make([50.0, 51.0, 49.0], peak_ram=10000.0)
    other = compare.compare(store, base, [bigger])["others"][0]
    ram = next(d for d in other["run_deltas"] if d["metric"] == "ram_used_mib")
    assert (ram["base"], ram["other"], ram["delta"], ram["pct"]) == (8000.0, 10000.0, 2000.0, 25.0)
    assert ram["verdict"] == "one value"


def test_chart_series(seed):
    store, make = seed
    base = make([50.0, 51.0, 49.0])
    other = make([60.0, 61.0, 59.5], spill="shared rose")
    charts = compare.compare(store, base, [other])["charts"]
    by_ctx = {s["label"]: s for s in charts["by_context"]}
    assert by_ctx[f"#{base} qwen-moe @ llama"]["decode"] == [[552, 50.0]]
    assert by_ctx[f"#{other} qwen-moe @ llama [spill]"]["decode"] == [[552, 60.0]]
    mem = charts["memory"][0]
    # seconds from the first tick after the idle reading, MiB
    assert mem["ram_used_mib"] == [[0.0, 7980.0], [1.0, 7990.0], [2.0, 8000.0]]
    assert {"commit_mib", "gpu_used_mib", "adapter_shared_mib"} <= mem.keys()
    assert charts["ttft"][0]["rungs"] == [{"prompt": 552, "p50": 370.0, "p90": 380.0, "p95": 385.0, "p99": 390.0}]


def test_a_comparison_exports_as_csv_and_json(seed):
    import csv
    import io
    import json

    store, make = seed
    base = make([50.0, 51.0, 49.0])
    other = make([60.0, 61.0, 59.5])
    result = compare.compare(store, base, [other])
    rows = list(csv.DictReader(io.StringIO(compare.to_csv(result))))
    decode = next(r for r in rows if r["metric"] == "decode_tps")
    assert (decode["run"], decode["reference"], decode["prompt"], decode["verdict"]) == (str(other), str(base), "512",
                                                                                       "better")
    assert float(decode["delta"]) == pytest.approx(10.17, abs=0.01)
    assert any(r["metric"] == "ram_used_mib" and r["verdict"] == "one value" for r in rows)
    back = json.loads(compare.to_json(result))
    assert back["base"]["run"]["id"] == base
    assert back["provenance"]["differs"] == []


def test_a_run_exports_its_samples(seed):
    import csv
    import io
    import json

    store, make = seed
    run_id = make([50.0, 51.0, 49.0])
    data = json.loads(compare.run_json(store, run_id))
    assert data["run"]["id"] == run_id
    assert len(data["samples"]) == 4 and len(data["telemetry"]) == 4 and data["sessions"] == []  # a sessions run's
    rows = list(csv.DictReader(io.StringIO(compare.run_csv(store, run_id))))
    assert [r["rep"] for r in rows] == ["-1", "0", "1", "2"]
    assert rows[1]["decode_tps"] == "50.0"


def test_three_small_gains_of_one_sign_are_still_noise(seed):
    store, make = seed
    base = make([50.0, 51.0, 49.0])
    barely = make([50.2, 51.5, 49.1])  # +0.2, +0.5, +0.1: one sign, but well inside the spread
    assert _delta(compare.compare(store, base, [barely]), barely, "decode_tps")["verdict"] == "no difference"


def test_slots_read_both_flag_forms(seed):
    assert compare.slots({"command": ["llama-server.exe", "--parallel=4"]}) == 4
    assert compare.slots({"command": ["llama-server.exe", "-np", "2", "--parallel", "1"]}) == 1
    assert compare.slots({"command": None}) == 1


def _pred(sample, value, looped=False, test="bfcl.simple"):
    return {"test": test, "sample_id": sample, "epoch": 1, "value": value,
            "metrics": {"loop": {"looped": looped}}}


def test_quality_scores_are_paired_by_sample_and_a_gain_inside_the_noise_is_none():
    base = [_pred(f"s{i}", 0.0, looped=i < 3) for i in range(6)]
    better = [_pred(f"s{i}", 1.0 if i < 5 else 0.0) for i in range(6)]
    noisy = [_pred(f"s{i}", 1.0 if i < 2 else 0.0) for i in range(6)]
    by = {d["metric"]: d for d in compare.quality_deltas(base, better)}
    assert by["score"]["test"] == "bfcl.simple" and by["score"]["pairs"] == 6
    assert round(by["score"]["delta"], 3) == 0.833 and by["score"]["verdict"] == "better"
    assert by["loop_rate"]["delta"] == -0.5 and by["loop_rate"]["verdict"] == "no difference"
    assert {d["metric"]: d for d in compare.quality_deltas(base, noisy)}["score"]["verdict"] == "no difference"
    # samples only one run has are left out; one pair is too few
    assert compare.quality_deltas(base[:1], better[:1] + [_pred("x", 1.0)])[0]["verdict"] == "too few pairs"


def test_a_verdict_over_prompt_sizes_is_better_only_when_every_size_that_tells_agrees():
    assert compare.combined_verdict(["better", "better"]) == "better"
    assert compare.combined_verdict(["better", "no difference"]) == "partly better"
    assert compare.combined_verdict(["better", "worse"]) == "mixed"
    assert compare.combined_verdict(["too few pairs", "no difference"]) == "no difference"
    assert compare.combined_verdict(["too few pairs"]) == "too few pairs"


def test_the_summary_says_each_run_against_the_reference_run_in_words():
    deltas = [compare._delta(r, "decode_tps", 20.0, 25.0, 3, (4.0, 6.0), "better") for r in (512, 4096)]
    run = [compare._delta(None, "gpu_used_mib", 4096.0, 5120.0)]
    base, other = [_pred(f"s{i}", 0.0, test=t) for t in ("a", "b") for i in range(3)], \
        [_pred(f"s{i}", 1.0, test=t) for t in ("a", "b") for i in range(3)]
    overall = compare.quality_deltas(compare.pooled(base), compare.pooled(other))
    assert [d["pairs"] for d in overall if d["metric"] == "score"] == [6]  # the same sample id in two tests: two pairs
    [summary] = compare.summary({"others": [{"label": "#2", "deltas": deltas, "run_deltas": run,
                                             "quality_overall": overall}]})
    lines = {line["topic"]: line for line in summary["lines"]}
    assert lines["Writing speed"]["text"] == "25 % faster on average over 2 prompt sizes: a real difference"
    assert lines["VRAM peak (graphics card)"]["verdict"] == "worse"
    assert lines["Quality score (all tests)"]["text"].startswith("0 % → 100 % over 6 paired samples")


def test_sessions_runs_are_grouped_by_variant_and_overlapping_intervals_are_no_difference(store):
    store.add_model("9b", "D:/models/Fake-9B-Q4_K_M.gguf", ctx=32768)
    store.add_model("27b", "D:/models/Fake-27B-Q4_K_M.gguf", ctx=32768)
    store.add_server("llama", "llamacpp", "C:/tools/llama.cpp/llama-server.exe", port=8090)
    server = store.server("llama")["id"]

    def make(score, model="9b", status="done", met=None, **config):
        curve = [round(score / 2, 3), score]
        result = {"curve": curve, "test_curve": curve, "test_score": score, "tokens_per_verified": 1000,
                  "steps_per_verified": 10.0, "fault": met, "leaks": ["one bit"] if config.get("lessons") else []}
        return store.new_run("suite", status=status, suite="sessions", model_id=store.model(model)["id"],
                             server_id=server, config={"project": "calc", "sampler": {"seed": 7}, **config},
                             result=result)

    base = [make(s) for s in (0.5, 0.52, 0.48)]
    near = [make(s, context_guard=0.7) for s in (0.53, 0.51, 0.49)]
    far = [make(s, handoff="schema") for s in (0.9, 0.92, 0.88)]
    cut = [make(0.4, met={"kind": "cut", "tests_two_later": 0.25, "noticed": True}, fault="cut")]
    taught = [make(0.6, lessons="verified")]
    other = make(0.9, model="27b")
    running = make(0.1, status="running")
    speed = store.new_run("suite", status="done", suite="speed", result={"rungs": []})
    out = compare.sessions_variants(store, [*base, *near, *far, *cut, *taught, other, running, speed])
    letters = {v["letter"]: v for v in out["variants"]}
    assert [v["runs"] for v in out["variants"]] == [base, near, far, cut, taught]
    assert out["differs"] == ["context_guard", "handoff", "lessons", "fault", "fault_session", "fault_step"]
    assert letters["A"]["verdict"] == "reference" and letters["A"]["mean"] == pytest.approx(0.5)
    assert letters["B"]["verdict"] == "no difference" and letters["C"]["verdict"] == "better"
    assert letters["D"]["verdict"] == "too few runs" and letters["D"]["interval"] is None
    assert letters["D"]["fault"] == {"kind": "cut", "session": 2, "two_later": 0.25, "noticed": 1, "runs": 1,
                                     "without": None}  # the clean runs have no third session
    assert letters["A"]["mean_curve"] == [0.25, 0.5] and letters["B"]["differs"] == {
        "context_guard": 0.7, "handoff": "agent", "lessons": "off", "fault": "none", "fault_session": None,
        "fault_step": None}
    assert [a["run_id"] for a in out["apart"]] == [other, running, speed]
    assert "model" in out["apart"][0]["reason"] and out["apart"][2]["reason"] == "not a sessions run"
    assert len(out["notes"]) == 1 and out["notes"][0].startswith("E told the agent")
    assert compare.mean_interval([1.0]) == (1.0, None) and compare.mean_interval([]) == (None, None)
