"""The trial live view (ticket 24): its data (folder reads, stats, settings against a fixture live config), the list's
filter, the diff of two trials' settings and the clone with one field changed."""

import json

import pytest
from trial_stub import LIVE_YML, make_trial

from modelbench import trial_isolation, trial_view, trials
from modelbench.runs import RunError


def test_the_list_filters_by_brief_workflow_model_tag_intervened_and_network(store):
    a = make_trial(store, brief="deep-game", model="qwen", tags=("x", "y"), folder=False)
    b = make_trial(store, brief="threejs-voxel", model="gemma", tags=("y",), intervened=2, network=True,
                   workflow="other", folder=False)
    store.new_run("suite", status="done")  # not a trial

    def ids(**kw):
        return sorted(r["id"] for r in trials.filter_trials(store, **kw))

    assert ids() == [a, b]
    assert ids(brief="deep-game") == [a]
    assert ids(workflow="other") == [b]
    assert ids(model="gemma") == [b]
    assert ids(tag="y") == [a, b] and ids(tag="x") == [a]
    assert ids(intervened=True) == [b] and ids(intervened=False) == [a]
    assert ids(network=True) == [b] and ids(network=False) == [a]
    assert ids(brief="deep-game", tag="y", intervened=True) == []


def test_the_diff_names_exactly_the_fields_that_differ(store):
    a = make_trial(store, folder=False, changes={"omp": {"compaction": {"enabled": True}}}, notes="one", tags=("t",))
    b = make_trial(store, folder=False, changes={"omp": {"compaction": {"enabled": False}}}, network=True,
                   notes="two", tags=("u",), tools=("shot", "browse"))
    rows = trials.diff(store.run(a), store.run(b))
    assert [r["field"] for r in rows] == ["changes.omp.compaction.enabled", "network", "tools"]
    assert rows[0]["a"] is True and rows[0]["b"] is False
    assert trials.diff(store.run(a), store.run(a)) == []  # notes and tags are not settings


@pytest.fixture
def served(store, no_other_servers):
    store.add_model("9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf", ctx=8192)
    store.add_model("4b", "D:/models/x/Qwen3.5-4B-Q4_K_M.gguf", ctx=8192)
    store.add_server("fake-llama", "llamacpp", "fake", port=8099)
    store.add_profile("fake-9b", "fake-llama", "9b", ctx=4096)
    return store


def test_a_clone_changes_one_field_and_nothing_else(served):
    store = served
    first = trials.enqueue(store, "deep-game", "fake-9b", changes={"omp": {"compaction": {"enabled": True}}},
                           notes="n", tags=["t"])
    second = trials.clone(store, first, "model.session", "4b")
    a, b = store.run(first), store.run(second)
    assert [r["field"] for r in trials.diff(a, b)] == ["model.session"]
    assert b["config"]["arm"]["changes"] == a["config"]["arm"]["changes"] and b["config"]["notes"] == "n"
    third = trials.clone(store, first, "changes.network", True)
    assert [r["field"] for r in trials.diff(a, store.run(third))] == ["network"]
    assert store.run(third)["config"]["network"] is True
    fourth = trials.clone(store, first, "changes.omp", None)  # None takes the change away
    assert "omp" not in store.run(fourth)["config"]["arm"]["changes"]
    with pytest.raises(RunError, match="no field"):
        trials.clone(store, first, "colour", "red")
    with pytest.raises(RunError, match="no model"):
        trials.clone(store, first, "model.session", "nope")
    assert trials.clone_spec(a)["brief"] == "deep-game"


def test_the_trials_files_screens_and_log_are_read_from_its_folder(store):
    run_id = make_trial(store)
    folder = trial_view.folder(run_id)
    shots = trial_view.screens(folder)
    assert shots["latest"] == "final.png"
    assert [(h["name"], h["repeat"]) for h in shots["history"]] == [
        ("001-default.png", False), ("002-debug.png", False), ("003-final.png", True)]
    paths = [e["path"] for e in trial_view.tree(folder / "workspace")]
    assert "src/main.js" in paths and "PROMPT.md" in paths and not any(p.startswith(".git") for p in paths)
    assert trial_view.read_file(folder / "workspace", "src/main.js")["text"] == "console.log('hi')\n"
    assert trial_view.read_file(folder / "workspace", "blob.bin")["binary"] is True
    with pytest.raises(ValueError):
        trial_view.read_file(folder / "workspace", "../trial.json")
    with pytest.raises(ValueError):
        trial_view.read_file(folder / "workspace", "C:/Windows/win.ini")
    log = trial_view.request_log(folder)
    assert log["total"] == 3 and log["rows"][-1]["prompt_tokens"] == 102
    assert log["rows"][0]["changed"] == ["temperature 0.6 (replaced)"]
    assert trial_view.request_log(folder / "nothing") == {"total": 0, "rows": []}


def test_the_stats_come_from_the_run_when_finished_and_from_the_sessions_while_it_runs(store):
    gate = {"ok": False, "checks": [{"id": "loads", "kind": "page", "level": "fail", "ok": False, "detail": "x"}]}
    done = make_trial(store, gate=gate)
    store.update_run(done, result={**store.run(done)["result"], "stats": {"turns": 7}})
    assert trial_view.stats(store, done)["turns"] == 7
    assert trial_view.gate(store.run(done))["checks"][0]["id"] == "loads"
    running = make_trial(store, status="running")
    live = trial_view.stats(store, running)
    assert live["turns"] > 0 and live["frames"] == 3 and live["repeat_frames"] == 1
    assert trial_view.gate(store.run(running)) is None


def test_the_settings_differ_from_a_fixture_live_config(store, tmp_path, monkeypatch):
    live = tmp_path / "live" / "config.yml"
    live.parent.mkdir()
    live.write_text(LIVE_YML, encoding="utf-8")
    monkeypatch.setattr(trial_isolation, "live_config", lambda: live)
    run_id = make_trial(store)
    info = trial_view.settings(store.run(run_id))
    assert info["separated"] is True
    assert {r["key"]: (r["trial"], r["live"]) for r in info["live_diff"]} == {
        "compaction.enabled": (True, False), "extra": (1, None)}
    assert info["network"] == "soft-off" and info["tools"] == [{"name": "shot", "kind": "script"}]
    monkeypatch.setattr(trial_isolation, "live_config", lambda: tmp_path / "missing.yml")
    assert trial_view.settings(store.run(run_id))["live_diff"] is None
    assert json.dumps(info)  # plain data


# review fixes

def _link(link, target):
    """A directory link (a symlink, or a junction where symlinks need a privilege) from `link` to `target`."""
    import os
    import subprocess

    try:
        os.symlink(target, link, target_is_directory=True)
    except OSError:
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)


def test_a_link_planted_under_screens_is_not_listed_or_served(store, tmp_path):
    import shutil

    run_id = make_trial(store)
    folder = trial_view.folder(run_id)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.png").write_bytes(b"\x89PNGsecret")
    shutil.rmtree(folder / "workspace" / "screens" / "history")
    _link(folder / "workspace" / "screens" / "history", outside)
    assert trial_view.screens(folder)["history"] == []
    assert trial_view.screen_path(folder, "secret.png", history=True) is None
    assert trial_view.screens(folder)["latest"] == "final.png"


def test_screenshots_are_hashed_once_while_they_do_not_change(store, monkeypatch):
    run_id = make_trial(store)
    folder = trial_view.folder(run_id)
    calls = []
    real = trial_view._sha1
    monkeypatch.setattr(trial_view, "_sha1", lambda path: calls.append(path) or real(path))
    trial_view.screens(folder)
    first = len(calls)
    trial_view.screens(folder)
    assert first == 3 and len(calls) == first
    changed = folder / "workspace" / "screens" / "history" / "003-final.png"
    changed.write_bytes(changed.read_bytes() + b"more")
    trial_view.screens(folder)
    assert len(calls) == first + 1


def test_a_changed_request_log_does_not_evict_another_trials_cache(store, monkeypatch):
    a, b = make_trial(store), make_trial(store)
    fa, fb = trial_view.folder(a), trial_view.folder(b)
    reads = []
    real = trial_view.proxy.read_log
    monkeypatch.setattr(trial_view.proxy, "read_log", lambda path: reads.append(path) or real(path))
    trial_view.request_log(fa)
    trial_view.request_log(fb)
    with open(fa / "requests.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"utc": "2026-11-26T10:00:09.000Z", "status": 200}) + "\n")
    trial_view.request_log(fa)
    trial_view.request_log(fb)
    assert len(reads) == 3  # a, b, then a again; b stayed cached


def test_the_filter_returns_up_to_the_limit_of_trials_among_many_other_runs(store):
    ids = [make_trial(store, folder=False) for _ in range(3)]
    for _ in range(30):
        store.new_run("suite", status="done")
    assert sorted(r["id"] for r in trials.filter_trials(store, limit=3)) == ids


def test_a_workflow_or_profile_clone_differs_in_that_one_field_only(served):
    import shutil

    from modelbench import config, workflows

    store = served
    store.add_profile("fake-9b-b", "fake-llama", "9b", ctx=4096)
    workflows.names()
    shutil.copytree(workflows.root() / "one-session", config.home() / "workflows" / "other")
    first = trials.enqueue(store, "deep-game", "fake-9b", models={"session": "4b"})
    a = store.run(first)
    for field, value in (("workflow", "other"), ("profile", "fake-9b-b")):
        b = store.run(trials.clone(store, first, field, value))
        assert [r["field"] for r in trials.diff(a, b)] == [field]
        assert b["config"]["arm"]["models"] == {"session": "4b"}  # the models stay


def test_a_malformed_stored_trial_cannot_be_cloned(store):
    run_id = make_trial(store, folder=False)
    store.update_run(run_id, config={"brief": "deep-game"})
    with pytest.raises(RunError, match="cannot be cloned"):
        trials.clone_spec(store.run(run_id))
    with pytest.raises(RunError):
        trials.clone(store, run_id, "notes", "x")
