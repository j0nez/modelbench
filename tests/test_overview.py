"""The overview of every model x config x machine: its latest runs per suite of one suite version, the balanced score,
the frontier, and the best config per suite and per test with whether its lead is real."""

import pytest

from modelbench import overview

SPEED = {"ladder": [512, 4096], "output_tokens": 256, "repetitions": 3, "warmup": True,
         "sampler": {"temperature": 0.0}}
TOOLS = {"tests": ["bfcl.simple", "bfcl.multiple"], "limit": 6, "max_tokens": 2048, "sampler": {"temperature": 0.0}}


@pytest.fixture
def seed(store):
    store.add_suite("speed", "speed", SPEED)
    store.add_suite("tool-use", "quality", TOOLS)
    store.add_server("llama", "llamacpp", "C:/tools/llama.cpp/llama-server.exe", port=8090)
    store.add_server("bmoe", "bmoe-server", "C:/tools/bmoe/bmoe-server.exe", port=8091)
    for name in ("9b", "35b"):
        store.add_model(name, f"D:/models/{name}-Q4_K_M.gguf", ctx=8192)

    def make(model, suite, profile="fast", server="llama", machine="16 GB 2x8 @2133", decode=(50.0, 51.0, 49.0),
             prefill=(1500.0, 1510.0, 1490.0), scores=None, vram=4096.0, ram_net=1024.0, commit_net=2048.0,
             status="done", **config):
        base = SPEED if suite == "speed" else TOOLS
        result = {"memory": {"gpu_used_mib": vram, "ram_used_mib_net": ram_net, "commit_mib_net": commit_net}}
        if suite == "speed":
            # the 4k rung: decode at its median, prefill 100 under; 512 a little faster, 12k slower
            step = {512: 1, 4096: 0, 12288: -1}
            result["rungs"] = [{"rung": n, "prompt_tokens": n + 20, "decode_tps": {"p50": sorted(decode)[1] + step[n]},
                                "prefill_tps": {"p50": sorted(prefill)[1] - 100 + 100 * step[n]}}
                               for n in config.get("ladder", base["ladder"])]
        else:
            scores = scores or {"bfcl.simple": [1, 1, 1, 0, 0, 0], "bfcl.multiple": [1, 1, 1, 1, 0, 0]}
            ran = [v for vs in scores.values() for v in vs]
            result.update(score=sum(ran) / len(ran), tests=[{"test": t, "score": sum(vs) / len(vs), "n": len(vs)}
                                                            for t, vs in scores.items()])
        run_id = store.new_run(
            "suite", status=status, suite=suite, model_id=store.model(model)["id"],
            server_id=store.server(server)["id"], ctx=8192,
            config={**base, **({"profile": profile} if profile else {}), **config},
            provenance={"machine": {"label": machine}}, result=result)
        if suite == "speed":
            for n in config.get("ladder", base["ladder"]):
                for rep, (d, p) in enumerate(zip(decode, prefill, strict=True)):
                    store.add_sample(run_id, {"rung": n, "rep": rep, "warmup": 0, "t": 1.0, "decode_tps": d,
                                              "prefill_tps": p})
        else:
            store.add_predictions(run_id, [
                {"test": t, "sample_id": f"s{i}", "epoch": 1, "target": {}, "prediction": {},
                 "score": {"value": float(v), "passed": bool(v), "explanation": "", "metrics": {}, "scorer": "1"}}
                for t, vs in scores.items() for i, v in enumerate(vs)])
        return run_id

    return store, make


def _row(view, model, config="fast", machine="16 GB 2x8 @2133"):
    return next(r for r in view["rows"] if (r["model"], r["config"], r["machine"]) == (model, config, machine))


def test_a_config_shows_its_latest_runs_of_the_suite_version_most_configs_ran(seed):
    store, make = seed
    make("9b", "speed", decode=(30.0, 30.0, 30.0))
    newest = make("9b", "speed")
    make("9b", "speed", status="failed")
    make("35b", "speed")
    odd = make("35b", "speed", profile="long", ladder=[512, 4096, 12288])  # another suite version
    make("35b", "speed", profile="long", sampler={"temperature": 0.7})  # a profile's sampler: still the same version
    view = overview.view(overview.build(store))

    cell = _row(view, "9b")["cells"]["speed"]
    assert cell["run"] == newest and cell["state"] == "ok" and cell["decode"] == 50.0
    assert cell["prefill"] == 1400.0  # the 4k rung's
    long = _row(view, "35b", "long")["cells"]["speed"]
    assert long["state"] == "ok" and long["run"] != odd
    assert odd in [r["id"] for r in _row(view, "35b", "long")["runs"]]


def test_a_config_whose_runs_are_all_of_another_suite_version_says_other_settings(seed):
    store, make = seed
    make("9b", "speed")
    make("35b", "speed")
    make("35b", "speed", profile="long", repetitions=5)
    make("35b", "tool-use", profile="long")
    view = overview.view(overview.build(store))
    long = _row(view, "35b", "long")
    assert long["cells"]["speed"]["state"] == "other settings"
    assert long["cells"]["speed"].get("decode") is None
    assert long["balanced"] is None  # missing a suite: ranked per suite only
    assert long["cells"]["tool-use"]["state"] == "ok"


def test_configs_are_profiles_or_the_server_ctx_and_flags_and_machines_stay_apart(seed):
    store, make = seed
    make("9b", "speed")
    make("9b", "speed", profile=None, flags=["-ngl", "99"])
    make("9b", "speed", machine="32 GB 4x8 @2133")
    make("9b", "speed", server="bmoe", profile=None)
    sweep = store.add_sweep({"name": "fast"}, "ubatch", [256], ["speed"])
    make("9b", "speed", sweep=sweep, sweep_value=256)  # the profile's name, another value: a config of its own
    view = overview.view(overview.build(store))
    assert sorted((r["config"], r["server"], r["machine"]) for r in view["rows"]) == [
        ("bmoe ctx 8192", "bmoe", "16 GB 2x8 @2133"),
        ("fast", "llama", "16 GB 2x8 @2133"),
        ("fast", "llama", "32 GB 4x8 @2133"),
        ("fast ubatch=256", "llama", "16 GB 2x8 @2133"),
        ("llama ctx 8192 -ngl 99", "llama", "16 GB 2x8 @2133")]


def test_filters_keep_the_rows_and_suites_asked_for(seed):
    store, make = seed
    make("9b", "speed")
    make("9b", "tool-use")
    make("35b", "speed", server="bmoe")
    make("35b", "speed", machine="32 GB 4x8 @2133")
    data = overview.build(store)
    assert {r["model"] for r in overview.view(data, models=["9b"])["rows"]} == {"9b"}
    assert {r["server"] for r in overview.view(data, servers=["bmoe"])["rows"]} == {"bmoe"}
    assert {r["machine"] for r in overview.view(data, machines=["32 GB 4x8 @2133"])["rows"]} == {"32 GB 4x8 @2133"}
    only_speed = overview.view(data, suites=["speed"])
    assert [s["name"] for s in only_speed["suites"]] == ["speed"]
    assert _row(only_speed, "9b")["balanced"] is not None  # tool-use is out of view, so nothing is missing


def test_the_balanced_score_weighs_quality_speed_and_needs_scaled_to_the_best_on_the_page(seed):
    store, make = seed
    # 9b: fast and light, scores 0.5; 35b: half the speed, double the memory, scores 1.0
    make("9b", "speed")
    make("9b", "tool-use", scores={"bfcl.simple": [1, 0], "bfcl.multiple": [1, 0]})
    make("35b", "speed", decode=(25.0, 25.5, 24.5), prefill=(750.0, 755.0, 745.0), vram=8192.0, ram_net=2048.0,
         commit_net=4096.0)
    make("35b", "tool-use", scores={"bfcl.simple": [1, 1], "bfcl.multiple": [1, 1]}, vram=8192.0, ram_net=2048.0,
         commit_net=4096.0)
    data = overview.build(store)

    view = overview.view(data)
    small, big = _row(view, "9b"), _row(view, "35b")
    assert small["quality"] == 0.5 and big["quality"] == 1.0
    assert small["speed_score"] == 1.0 and big["speed_score"] == pytest.approx((25 / 50 + 650 / 1400) / 2)
    assert small["needs_mib"] == 4096 + 1024 + 2048 and small["needs_score"] == 1.0 and big["needs_score"] == 0.5
    assert small["balanced"] == pytest.approx(100 * (0.5 + 1 + 1) / 3)
    assert view["rows"][0] is small  # the best balanced score first
    assert small["frontier"] and big["frontier"]  # each beats the other on something

    quality_only = overview.view(data, weights={"quality": 1, "speed": 0, "needs": 0})
    assert _row(quality_only, "35b")["balanced"] == 100.0 and quality_only["rows"][0]["model"] == "35b"


def test_a_config_another_beats_on_everything_is_off_the_frontier(seed):
    store, make = seed
    top = make("9b", "speed")
    slow = make("35b", "speed", decode=(20.0, 21.0, 19.0), vram=8192.0)
    view = overview.view(overview.build(store))
    assert _row(view, "9b")["frontier"] and not _row(view, "35b")["frontier"]
    # each row opens Compare against the top config of each suite, the top as the reference run
    assert _row(view, "35b")["vs_top"] == {"speed": [top, slow]} and "vs_top" not in _row(view, "9b")


def test_best_for_each_suite_and_test_says_whether_the_lead_is_real(seed):
    store, make = seed
    top = make("9b", "tool-use", scores={"bfcl.simple": [1] * 6, "bfcl.multiple": [1, 0, 1, 0, 1, 0]})
    second = make("35b", "tool-use", scores={"bfcl.simple": [0] * 6, "bfcl.multiple": [0, 1, 0, 1, 0, 0]})
    fast = make("9b", "speed", decode=(60.0, 61.0, 59.0))
    make("35b", "speed", decode=(59.8, 61.5, 58.7))
    best = {(b["suite"], b["test"]): b for b in overview.best_for(store, overview.view(overview.build(store)))}

    suite = best[("tool-use", None)]
    assert suite["top"]["model"] == "9b" and suite["runner_up"]["model"] == "35b"
    assert suite["margin"] == pytest.approx(9 / 12 - 2 / 12) and suite["verdict"] == "better"
    assert suite["compare"] == [second, top]  # the runner-up as the reference run
    assert best[("tool-use", "bfcl.simple")]["verdict"] == "better"
    multiple = best[("tool-use", "bfcl.multiple")]
    assert multiple["top"]["model"] == "9b" and multiple["verdict"] == "no difference"
    speed = best[("speed", None)]
    assert speed["top"]["model"] == "9b" and speed["compare"][1] == fast and speed["verdict"] == "no difference"


def test_a_suite_only_one_config_ran_has_no_runner_up(seed):
    store, make = seed
    make("9b", "speed")
    [best] = overview.best_for(store, overview.view(overview.build(store)))
    assert best["runner_up"] is None and best["verdict"] == "only one config" and best["compare"] is None


def test_the_charts_draw_score_against_speed_the_best_per_model_and_speed_by_prompt_size(seed):
    store, make = seed
    make("9b", "speed")
    make("9b", "tool-use", scores={"bfcl.simple": [1, 0], "bfcl.multiple": [1, 0]})
    make("35b", "speed", decode=(25.0, 25.5, 24.5))
    make("35b", "tool-use", scores={"bfcl.simple": [1, 1], "bfcl.multiple": [1, 1]})
    make("35b", "speed", profile="slow", decode=(10.0, 10.0, 10.0))
    make("35b", "tool-use", profile="slow", scores={"bfcl.simple": [0, 0], "bfcl.multiple": [0, 0]})
    charts = overview.charts(overview.view(overview.build(store)))

    points = {(p["model"], p["config"]): p for p in charts["scatter"]}
    assert points[("9b", "fast")]["decode"] == 50.0 and points[("9b", "fast")]["quality"] == 50.0
    assert points[("9b", "fast")]["needs_gib"] == pytest.approx(7.0)
    assert [(p["decode"], p["quality"]) for p in charts["frontier"]] == [(25.0, 100.0), (50.0, 50.0)]
    bars = {b["suite"]: b for b in charts["bars"]}
    assert bars["tool-use"]["models"] == ["35b", "9b"] and bars["tool-use"]["values"] == [100.0, 50.0]
    assert bars["tool-use"]["configs"] == ["fast", "fast"]
    assert bars["speed"]["values"] == [25.0, 50.0]
    by_ctx = {line["model"]: line for line in charts["by_ctx"]}
    assert by_ctx["35b"]["config"] == "fast" and by_ctx["35b"]["points"] == [[532, 26.0], [4116, 25.0]]


def test_a_sessions_suites_score_counts_as_quality_and_its_lead_has_no_paired_test(store):
    store.add_suite("project", "sessions", {"project": "todo"})
    store.add_server("llama", "llamacpp", "C:/tools/llama.cpp/llama-server.exe", port=8090)
    for name, score in (("9b", 0.8), ("4b", 0.4)):
        store.add_model(name, f"D:/models/{name}-Q4_K_M.gguf", ctx=8192)
        store.new_run("suite", status="done", suite="project", model_id=store.model(name)["id"],
                      server_id=store.server("llama")["id"], ctx=8192, config={"project": "todo", "profile": "fast"},
                      result={"score": score, "curve": [score], "memory": {"gpu_used_mib": 6000.0}})
    page = overview.view(overview.build(store))
    assert page["components"] == ["quality", "needs"]
    assert [(r["model"], r["quality"], r["balanced"]) for r in page["rows"]] == [("9b", 0.8, 90.0), ("4b", 0.4, 70.0)]
    [best] = overview.best_for(store, page)
    assert (best["top"]["model"], best["runner_up"]["model"], best["verdict"]) == ("9b", "4b", "no paired test")
