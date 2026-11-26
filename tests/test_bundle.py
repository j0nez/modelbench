import csv
import json
import time

import pytest
from conftest import FAKE, FakeProbe

from modelbench import bundle, config, experiments, proxy, worker
from modelbench.cli import main

HEADER = 'Date,Time,"Physical Memory Load [%]","Fan"\n'


def stamp(t):
    lt = time.localtime(t)
    return f"{lt.tm_mday}.{lt.tm_mon}.{lt.tm_year},{lt.tm_hour}:{lt.tm_min:02d}:{lt.tm_sec}{f'{t % 1:.3f}'[1:]}"


def score(value):
    return {"value": value, "passed": value == 1.0, "explanation": "x", "metrics": {}, "scorer": "v"}


def prediction(test, sample, value, finish="stop"):
    return {"test": test, "sample_id": sample, "epoch": 1, "target": {"kind": "ast"},
            "prediction": {"answer": "a", "finish_reason": finish}, "input_tokens": 10, "output_tokens": 5,
            "time_s": 0.5, "error": None, "score": score(value)}


@pytest.fixture
def lab(store, free_port, no_other_servers):
    store.add_model("9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf", ctx=4096)
    store.add_server("fake", "llamacpp", FAKE, port=free_port, flags=["--mode", "llamacpp", "--load-seconds", "0.1"])
    store.set_setting("default_sampler", {"temperature": 0.0, "seed": 1234})
    store.add_profile("greedy", "fake", "9b", ctx=8192, start={"ubatch": 512})
    store.add_suite("speed", "speed", {"ladder": [20, 40], "output_tokens": 8, "repetitions": 2, "warmup": False})
    return store


@pytest.fixture
def two_arm_experiment(lab, tmp_path):
    """A two-arm experiment run on the fake server, a stored quality sample per run, a proxy log for one run and an
    HWiNFO log with one row in each run's first minute and others an hour away."""
    store = lab
    exp_id = experiments.create(store, experiments.parse({
        "question": "Does -ub 1024 decode faster?", "suites": ["speed"], "repeats": 1, "seed": 500,
        "arms": [{"label": "ub512", "profile": "greedy"},
                 {"label": "ub1024", "profile": "greedy", "changes": {"start": {"ubatch": 1024}}}]}))
    ids = experiments.queue(store, exp_id)
    worker.drain(store, probe=FakeProbe())
    assert [store.run(i)["status"] for i in ids] == ["done", "done"]
    for run_id in ids:
        store.add_predictions(run_id, [prediction("bfcl.simple", "s0", 1.0),
                                       prediction("bfcl.simple", "s1", 0.0, "length")])
    proxy.log_path(ids[0]).write_text('{"path": "/v1/chat/completions"}\n', encoding="utf-8")
    (config.run_dir(ids[0]) / "stray-notes.txt").write_text("not part of the run record", encoding="utf-8")
    (config.home() / "secret.txt").write_text("outside every run folder", encoding="utf-8")
    first = min(store.run(i)["started_at"] for i in ids)
    rows = [HEADER, f"{stamp(first - 3600)},10.0,Yes\n"]
    rows += [f"{stamp(store.run(i)['started_at'] + 0.2)},{50 + n}.0,Yes\n" for n, i in enumerate(ids)]
    rows += [f"{stamp(first + 3600)},11.0,Yes\n"]
    log = tmp_path / "hwinfo1.CSV"
    log.write_bytes("".join(rows).encode("latin-1"))
    store.set_setting("hwinfo_pattern", str(tmp_path / "hwinfo*.CSV"))
    return store, exp_id, ids, log


def files(folder):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


def test_a_two_arm_experiment_bundle_holds_every_file_and_a_row_per_stored_sample(two_arm_experiment):
    store, exp_id, ids, log = two_arm_experiment
    folder = bundle.bundle_experiment(store, exp_id)
    assert folder == config.home() / "bundles" / f"experiment-{exp_id}"
    a, b = ids
    assert files(folder) == sorted([
        "README.md", "experiment.json", "predictions.csv", "hwinfo.csv",
        f"runs/{a}/run.json", f"runs/{a}/server.log", f"runs/{a}/telemetry.csv", f"runs/{a}/idle_reading.json",
        f"runs/{a}/requests.jsonl", f"runs/{a}/samples.csv",
        f"runs/{b}/run.json", f"runs/{b}/server.log", f"runs/{b}/telemetry.csv", f"runs/{b}/idle_reading.json",
        f"runs/{b}/samples.csv", f"runs/{b}/requests.jsonl"])  # the speed runs go through the proxy
    with open(folder / "predictions.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(r["run"], r["arm"], r["suite"], r["test"], r["sample"], r["score"], r["finish_reason"], r["tokens_in"],
             r["tokens_out"], r["seconds"], r["failure_class"]) for r in rows] == [
        (str(i), arm, "speed", "bfcl.simple", s, v, fin, "10", "5", "0.5", "")
        for i, arm in ((a, "ub512"), (b, "ub1024")) for s, v, fin in (("s0", "1.0", "stop"), ("s1", "0.0", "length"))]
    assert json.loads((folder / f"runs/{a}/run.json").read_text(encoding="utf-8"))["run"]["id"] == a
    assert "Does -ub 1024 decode faster?" in (folder / "README.md").read_text(encoding="utf-8")
    assert "ub1024" in (folder / "README.md").read_text(encoding="utf-8")
    assert "hwinfo.csv" in (folder / "README.md").read_text(encoding="utf-8")


def test_the_bundle_holds_only_run_folder_files_the_hwinfo_slice_and_trial_copies(two_arm_experiment):
    store, exp_id, ids, log = two_arm_experiment
    before = log.read_bytes()
    folder = bundle.bundle_experiment(store, exp_id)
    everything = "".join(p.read_text(encoding="utf-8", errors="replace") for p in folder.rglob("*") if p.is_file())
    assert "not part of the run record" not in everything and "outside every run folder" not in everything
    assert not any(p.name.endswith(".db") for p in folder.rglob("*"))
    assert log.read_bytes() == before  # the HWiNFO log is read, never changed
    slice_lines = (folder / "hwinfo.csv").read_bytes().decode("latin-1").splitlines(keepends=True)
    assert slice_lines[0] == HEADER and len(slice_lines) == 3  # the header and one row in each run's first minute
    assert [line.split(",")[2] for line in slice_lines[1:]] == ["50.0", "51.0"]


def test_bundling_again_replaces_the_folder_and_leaves_no_temporary_one(two_arm_experiment):
    store, exp_id, ids, _ = two_arm_experiment
    bundle.bundle_experiment(store, exp_id)
    (config.home() / "bundles" / f"experiment-{exp_id}" / "old.txt").write_text("x", encoding="utf-8")
    folder = bundle.bundle_experiment(store, exp_id)
    assert "old.txt" not in files(folder)
    assert sorted(p.name for p in (config.home() / "bundles").iterdir()) == [f"experiment-{exp_id}"]


def test_a_run_bundle_without_a_hwinfo_log_says_so_in_the_readme(lab):
    store = lab
    run_id = store.new_run("suite", suite="speed", started_at=time.time() - 5)
    store.finish_run(run_id, "done")
    folder = bundle.bundle_run(store, run_id)
    assert "hwinfo.csv" not in files(folder)
    assert "no HWiNFO" in (folder / "README.md").read_text(encoding="utf-8")


def make_trial(store, with_sessions=True):
    run_id = store.new_run("trial", started_at=time.time() - 5)
    store.finish_run(run_id, "done")
    t = config.trial_dir(run_id)
    for name, text in {"brief/brief.toml": "b", "gate.json": "{}", "workflow.toml": "w",
                       "tools/screenshot/tool.toml": "t",
                       "omp-settings.json": "{}", "isolation.json": "{}", "copies.json": "{}", "terminal.log": "term",
                       "workspace/index.html": "<html>", "sessions/s1.jsonl": "session log",
                       "agent/auth.json": "secret"}.items():
        (t / name).parent.mkdir(parents=True, exist_ok=True)
        (t / name).write_text(text, encoding="utf-8")
    return run_id


def test_a_trial_bundle_has_the_copies_and_workspace_but_not_the_session_log_unless_asked(lab):
    store = lab
    run_id = make_trial(store)
    folder = bundle.bundle_run(store, run_id)
    trial = sorted(f for f in files(folder) if f.startswith(f"runs/{run_id}/trial/"))
    root = f"runs/{run_id}/trial/"
    assert trial == sorted(root + n for n in (
        "brief/brief.toml", "gate.json", "workflow.toml", "tools/screenshot/tool.toml", "omp-settings.json",
        "isolation.json", "copies.json", "terminal.log", "workspace/index.html"))
    asked = bundle.bundle_run(store, run_id, sessions=True)
    assert f"runs/{run_id}/trial/sessions/s1.jsonl" in files(asked)
    assert not any("auth.json" in f for f in files(asked))


def test_the_cli_writes_run_and_experiment_bundles(two_arm_experiment, capsys):
    store, exp_id, ids, _ = two_arm_experiment
    main(["bundle", "run", str(ids[0])])
    main(["bundle", "experiment", str(exp_id)])
    out = capsys.readouterr().out
    assert f"run-{ids[0]}" in out and f"experiment-{exp_id}" in out
    assert (config.home() / "bundles" / f"experiment-{exp_id}" / "README.md").is_file()
    assert (config.home() / "bundles" / f"run-{ids[0]}" / "predictions.csv").is_file()


def test_inspect_logs_outside_the_inspect_folder_are_not_copied(lab, tmp_path):
    store = lab
    run_id = store.new_run("suite", suite="speed", started_at=time.time() - 5)
    store.finish_run(run_id, "done")
    (config.home() / "inspect").mkdir()
    (config.home() / "inspect" / "ok.eval").write_text("inspect log", encoding="utf-8")
    (config.home() / "secret.txt").write_text("outside inspect", encoding="utf-8")
    absolute = tmp_path / "absolute.txt"
    absolute.write_text("absolute", encoding="utf-8")
    store.update_run(run_id, result={"logs": ["ok.eval", "../secret.txt", str(absolute)]})
    folder = bundle.bundle_run(store, run_id)
    assert [f for f in files(folder) if "/inspect/" in f] == [f"runs/{run_id}/inspect/ok.eval"]


def test_a_trial_bundle_does_not_follow_links_out_of_the_trial_folder(lab, tmp_path):
    store = lab
    run_id = make_trial(store)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "private.txt").write_text("outside the trial", encoding="utf-8")
    try:
        (config.trial_dir(run_id) / "workspace" / "link").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("this account can't create symlinks")
    folder = bundle.bundle_run(store, run_id)
    assert not any("private.txt" in f for f in files(folder))
    assert f"runs/{run_id}/trial/workspace/index.html" in files(folder)


def test_a_failed_replace_leaves_the_old_bundle_whole(lab, monkeypatch):
    store = lab
    run_id = store.new_run("suite", suite="speed", started_at=time.time() - 5)
    store.finish_run(run_id, "done")
    folder = bundle.bundle_run(store, run_id)
    (folder / "marker.txt").write_text("the old bundle", encoding="utf-8")
    real = bundle.os.replace

    def replace(src, dst):
        if str(dst).endswith(f"run-{run_id}") and ".tmp" in str(src):
            raise OSError("disk says no")
        return real(src, dst)

    monkeypatch.setattr(bundle.os, "replace", replace)
    with pytest.raises(OSError, match="disk says no"):
        bundle.bundle_run(store, run_id)
    assert (folder / "marker.txt").read_text(encoding="utf-8") == "the old bundle"
    assert sorted(p.name for p in folder.parent.iterdir()) == [f"run-{run_id}"]


def test_temporary_folders_left_by_a_killed_run_of_the_same_bundle_are_swept(lab):
    store = lab
    run_id = store.new_run("suite", suite="speed", started_at=time.time() - 5)
    store.finish_run(run_id, "done")
    root = config.home() / "bundles"
    stale, other = root / f".run-{run_id}.99999.tmp", root / f".run-{run_id}0.1.tmp"
    for d in (stale, other):
        d.mkdir(parents=True)
    bundle.bundle_run(store, run_id)
    assert not stale.exists() and other.exists()  # another bundle's temporary folder is not ours


def test_the_hwinfo_slice_comes_from_the_log_attached_to_the_run(lab, tmp_path):
    store = lab
    t0 = time.time() // 60 * 60 + 10
    run_id = store.new_run("suite", suite="speed", started_at=t0)
    store.finish_run(run_id, "done")
    store.update_run(run_id, ended_at=t0 + 20)
    log = tmp_path / "attached.CSV"  # matches no hwinfo_pattern: only the attachment names it
    rows = [HEADER, f"{stamp(t0 - 3600)},1.0,Yes\n", f"{stamp(t0 + 1)},2.0,Yes\n", f"{stamp(t0 + 15)},3.0,Yes\n",
            f"{stamp(t0 + 3600)},4.0,Yes\n"]
    log.write_bytes("".join(rows).encode("latin-1"))
    store.set_hwinfo(run_id, log, [(t0 + 1, {"Fan": "Yes"})])
    folder = bundle.bundle_run(store, run_id)
    lines = (folder / "hwinfo.csv").read_bytes().decode("latin-1").splitlines(keepends=True)
    assert lines[0] == HEADER and [line.split(",")[2] for line in lines[1:]] == ["2.0", "3.0"]


def test_what_a_bundle_lacks_is_listed_in_the_readme(lab):
    store = lab
    done = store.new_run("suite", suite="speed", started_at=time.time() - 5)
    store.finish_run(done, "done")
    running = store.new_run("suite", suite="speed", started_at=time.time() - 5)
    folder = bundle.bundle_runs(store, [done, running], "pair")
    readme = (folder / "README.md").read_text(encoding="utf-8")
    assert f"runs/{done}/idle_reading.json" not in files(folder)
    assert f"Run {done} has no idle reading" in readme
    assert f"Run {running} is still running: its HWiNFO rows are not in the slice" in readme

