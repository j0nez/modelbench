from pathlib import Path

import pytest

from modelbench.parse import detect_backend, parse_line, parse_lines, summarize

FIXTURES = Path(__file__).parent / "fixtures"


def events(name, family):
    lines = (FIXTURES / name).read_text(encoding="utf-8").splitlines()
    return parse_lines(lines, family)


def test_bmoe_run_a_parses_to_the_hand_run_numbers():
    summary = summarize(events("bmoe-cli-run-a.log", "bmoe"))
    assert summary["prefill"] == {"tokens": 21, "s": 7.24, "tps": 2.9, "model_load_s": 8.322, "ttft_s": 15.562}
    assert summary["generation"] == {"tokens": 32, "s_per_token": 0.134, "tps": 7.469}
    assert summary["plan_check"] == {"predicted_s_per_token": 0.18, "measured_s_per_token": 0.134, "error_pct": 34,
                                     "credited_hit_pct": 56, "decode_hit_pct": 86.0, "with_prompt_hit_pct": 67.9}
    assert summary["compute"] == {"cpu_occupancy_pct": 43.1, "cpu_s_per_token": 0.231, "threads": 4}
    assert summary["mode"] == {"mode": "expert streaming", "cache_mib": 4000, "dense": "anon"}
    assert summary["moe_stream"] == {"read_mib": 1795.9, "mib_per_token": 56.12, "decode_s_per_token": 0.134,
                                     "compute_s": 0.068, "cache_mgmt_s": 0.005, "flash_io_s": 0.06,
                                     "flash_mib_s": 928}
    assert summary["moe_cache"] == {"hit_pct": 67.9, "resident_mib": 4000.0, "evictions": 900, "rereads": 97,
                                    "rereads_per_token": 3.0}
    # the first log line starts after the model's answer text, which has no trailing newline
    assert summary["ubatch_cache"] == [
        {"path": "<=8", "hits": 8845, "misses": 1403, "hit_pct": 86.31, "uploaded_mib": 1736.27},
        {"path": ">8", "hits": 0, "misses": 2714, "hit_pct": 0.0, "uploaded_mib": 3310.08},
    ]


def test_bmoe_run_b_has_no_large_ubatch_line():
    summary = summarize(events("bmoe-cli-run-b.log", "bmoe"))
    assert summary["prefill"]["tokens"] == 517 and summary["prefill"]["ttft_s"] == 75.422
    assert summary["generation"]["tps"] == 5.001
    assert summary["plan_check"]["error_pct"] == -9
    assert summary["moe_cache"]["evictions"] == 5277 and summary["moe_cache"]["rereads_per_token"] == 52.3
    assert summary["ubatch_cache"] == [
        {"path": "<=8", "hits": 7372, "misses": 3643, "hit_pct": 66.93, "uploaded_mib": 4469.37}]


def test_hand_runs_have_no_backend_evidence():
    for name in ("bmoe-cli-run-a.log", "bmoe-cli-run-b.log"):
        backend, evidence = detect_backend(events(name, "bmoe"))
        assert backend is None


def test_bmoe_plan_block():
    parsed = events("bmoe-cli-plan-no-model.log", "bmoe")
    summary = summarize(parsed)
    assert summary["plan_machine"] == {"cores": 16, "available_mib": 6587, "total_mib": 16306}
    assert [d["device"] for d in summary["plan_device"]] == ["CUDA0", "Vulkan0", "CPU"]
    assert summary["plan_device"][0]["one_token_gib_s"] == 354
    assert summary["bmoe_memory"][0] == {"phase": "auto-probe-begin", "process_footprint_mib": -1.0,
                                         "process_headroom_mib": -1.0, "rss_mib": -1.0,
                                         "compressed_or_swap_mib": -1.0, "system_available_mib": 6587.055}
    assert summary["plan_command"]["args"] == ["-m", "D:/nonexistent.gguf"]
    assert [b["backend"] for b in summary["backend_loaded"]] == ["CUDA", "Vulkan", "CPU"]
    assert any("failed to open GGUF" in e["message"] for e in summary["error"])
    # loading a backend proves nothing about which one ran: bmoe loads all it finds
    backend, evidence = detect_backend(parsed)
    assert backend is None
    assert any("loaded" in e for e in evidence)


def test_llama_server_9b():
    parsed = events("llama-server-9b-cuda.log", "llamacpp")
    summary = summarize(parsed)
    assert summary["build"] == {"build": 12248, "commit": "3837bf0bc"}
    assert summary["offload"] == {"layers": 33, "total": 33}
    assert {(b["device"], b["what"], b["mib"]) for b in summary["buffer"]} == {
        ("CPU", "model", 545.62), ("CUDA0", "model", 4851.27), ("CUDA_Host", "output", 0.95),
        ("CUDA0", "KV", 408.0), ("CUDA0", "compute", 493.0), ("CUDA_Host", "compute", 56.01)}
    assert summary["kv_cache"] == [{"mib": 408.0, "cells": 24576, "layers": 8, "k_type": "q8_0", "k_mib": 204.0,
                                    "v_type": "q8_0", "v_mib": 204.0}]
    assert summary["context"]["n_ctx"] == 24576 and summary["context"]["flash_attn"] == "enabled"
    assert summary["model_info"]["n_layer"] == 32 and summary["model_info"]["file type"] == "Q4_K - Medium"
    assert summary["prompt_timing"] == {"ms": 164.39, "tokens": 21, "tps": 127.75}
    assert summary["eval_timing"] == {"ms": 1121.88, "tokens": 64, "tps": 57.05}
    assert summary["listening"] == {"url": "http://127.0.0.1:8090"}
    assert "error" not in summary
    backend, evidence = detect_backend(parsed)
    assert backend == "CUDA"
    assert any("CUDA0 model buffer size" in e for e in evidence)


def test_sliding_window_model_keeps_both_kv_caches():
    # LFM and Gemma have a full cache and a small sliding-window one; the last line must not replace the first
    lines = [
        "0.36.301.146 I llama_kv_cache_iswa: creating non-SWA KV cache, size = 24576 cells",
        "0.36.307.674 I llama_kv_cache: size =  153.00 MiB ( 24576 cells,   6 layers,  1/1 seqs), "
        "K (q8_0):   76.50 MiB, V (q8_0):   76.50 MiB",
        "0.36.309.071 I llama_kv_cache_iswa: creating     SWA KV cache, size = 768 cells",
        "0.36.309.610 I llama_kv_cache: size =    3.98 MiB (   768 cells,   5 layers,  1/1 seqs), "
        "K (q8_0):    1.99 MiB, V (q8_0):    1.99 MiB",
    ]
    summary = summarize(parse_lines(lines, "llamacpp"))
    assert [(c["mib"], c["cells"], c["layers"]) for c in summary["kv_cache"]] == [(153.0, 24576, 6), (3.98, 768, 5)]


def test_llama_server_moe_errors_and_expert_placement():
    parsed = events("llama-server-moe-ncmoe.log", "llamacpp")
    summary = summarize(parsed)
    model = {b["device"]: b["mib"] for b in summary["buffer"] if b["what"] == "model"}
    assert model == {"CPU_Mapped": 9876.54, "CUDA0": 4321.0}
    assert summary["model_info"]["n_expert"] == 256
    assert len(summary["error"]) == 2
    assert detect_backend(parsed)[0] == "CUDA"


def test_llama_server_devices_and_version():
    summary = summarize(events("llama-server-devices.log", "llamacpp"))
    assert summary["build"] == {"version": "0.9.0-dev", "build": 12248, "commit": "3837bf0bc"}
    assert summary["device"] == [{"device": "CUDA0", "name": "NVIDIA GeForce RTX 2080", "total_mib": 8191,
                                  "free_mib": 7121}]


def test_vulkan_and_mixed_backends():
    vulkan = parse_lines([
        "ggml_vulkan: Found 1 Vulkan devices:",
        "ggml_vulkan: 0 = NVIDIA GeForce RTX 2080 (NVIDIA) | uma: 0 | fp16: 1 | bf16: 0 | warp size: 32",
        "load_tensors:      Vulkan0 model buffer size =  4851.27 MiB",
    ], "llamacpp")
    assert vulkan[1][0] == "device" and vulkan[1][1]["backend"] == "Vulkan"
    assert detect_backend(vulkan)[0] == "Vulkan"
    mixed = vulkan + parse_lines(["llama_context:      CUDA0 compute buffer size =   493.00 MiB"], "llamacpp")
    assert detect_backend(mixed)[0] == "mixed"


def test_cpu_only_and_bmoe_device_list():
    cpu = parse_lines(["load_tensors: offloaded 0/33 layers to GPU",
                       "load_tensors:          CPU model buffer size =  5396.89 MiB"], "llamacpp")
    assert detect_backend(cpu)[0] == "CPU"
    planned = parse_lines(["  bmoe-cli -m D:/m.gguf --moe-stream --device-list Vulkan0 --ubatch 512"], "bmoe")
    assert planned[0][1]["device_list"] == ["Vulkan0"] and planned[0][1]["ubatch"] == 512
    assert detect_backend(planned)[0] == "Vulkan"
    assert detect_backend(parse_lines(["  bmoe-cli -m D:/m.gguf --devices cpu"], "bmoe"))[0] == "CPU"


def test_zero_size_buffers_are_no_evidence():
    assert detect_backend(parse_lines(["llama_context:      CUDA0 compute buffer size =     0.00 MiB"],
                                      "llamacpp"))[0] is None


@pytest.mark.parametrize("line", [
    "terminate called after throwing an instance of 'std::bad_alloc'",
    "CUDA error: out of memory",
    "llama_model_load: error loading model: tensor data is not within the file bounds",
    "srv    load_model: failed to load model, 'D:/x.gguf'",
])
def test_errors(line):
    assert parse_line(line, "llamacpp")[0] == "error"


def test_ordinary_lines_stay_unparsed():
    assert parse_line("srv  update_slots: all slots are idle", "llamacpp") is None
    assert parse_line("This is a well-known pangram", "bmoe") is None


def test_bmoe_rules_do_not_apply_to_llamacpp():
    assert parse_line("generation: 32 tokens, 0.134 s/token (7.469 tok/s)", "llamacpp") is None


def test_unknown_family_is_an_error():
    with pytest.raises(ValueError):
        parse_line("x", "ollama")


def test_llama_server_prefixed_log_of_build_12248():
    """The owner's real check: uptime-and-level prefixes, the eval line behind `slot print_timing:`."""
    summary = summarize(events("llama-server-12248-default.log", "llamacpp"))
    assert summary["prompt_timing"] == {"ms": 440.81, "tokens": 19, "tps": 43.1}
    assert summary["eval_timing"] == {"ms": 262.08, "tokens": 16, "tps": 57.23}


def test_bmoe_server_answer_line():
    line = ("bmoe: answer: 16 tokens at 8.9 tok/s, prompt 19 tokens prefilled in 4.2 s (5 tok/s, 3110 MiB read), "
            "context 35 tokens, experts 1009 MiB read, cache hit 56%")
    assert parse_line(line, "bmoe") == ("answer", {
        "tokens": 16, "tps": 8.9, "prompt_tokens": 19, "prefill_s": 4.2, "prefill_tps": 5, "read_mib": 3110,
        "context_tokens": 35, "experts_read_mib": 1009, "cache_hit_pct": 56})
