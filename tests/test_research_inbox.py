"""Ticket 41: every finished trial reaches research. A trial's end writes its bundle into the research inbox under
`research_dir` (a temp folder here) and appends one index line; stub trials, no model, never the real research
folder."""

import subprocess
import sys
from pathlib import Path

import pytest
from conftest import FakeProbe
from nicegui.testing import user_simulation
from trial_stub import make_trial

from modelbench import bundle, config, research, research_inbox, telemetry, trial_isolation, trials, ui, worker
from modelbench.ui import system

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def fake_monitor(monkeypatch, tmp_path):
    monitor = telemetry.Monitor(probe=lambda: FakeProbe(), every=0.05)
    monkeypatch.setattr(system, "MONITOR", monitor)
    live = tmp_path / "live" / "config.yml"
    live.parent.mkdir()
    live.write_text("model: live\n", encoding="utf-8")
    monkeypatch.setattr(trial_isolation, "live_config", lambda: live)
    yield monitor
    monitor.stop()


@pytest.fixture
def inbox(store, tmp_path):
    store.set_setting("research_dir", str(tmp_path / "research"))
    return tmp_path / "research" / "inbox" / "trials"


def ended(store, status="done", gate=None):
    run_id = make_trial(store, status="running", gate=gate)
    store.finish_run(run_id, status, result=store.run(run_id)["result"])
    return run_id


def end_it(store, run_id, status):
    trials._end(store, run_id, config.trial_dir(run_id), None, None, status, None, dict(store.run(run_id)["result"]))
    research_inbox.wait()  # the delivery runs on its own thread


def index_lines(inbox):
    return (inbox / "index.md").read_text(encoding="utf-8").splitlines()


def test_a_stub_trials_end_puts_its_bundle_in_the_inbox_with_one_index_line(store, inbox):
    run_id = ended(store, gate={"ok": True, "checks": []})
    end_it(store, run_id, "done")
    folders = [p for p in inbox.iterdir() if p.is_dir()]
    assert len(folders) == 1 and folders[0].name.endswith(f"-{run_id}-deep-game")
    assert (folders[0] / "README.md").is_file() and (folders[0] / "predictions.csv").is_file()
    assert not any(p.name.startswith(".") for p in inbox.iterdir())  # no temporary name left
    (line,) = index_lines(inbox)
    for part in (f"id {run_id}", "brief deep-game", "workflow one-session", "model qwen", "verdict pass",
                 f"folder {folders[0].name}", "processed: no"):
        assert part in line
    assert store.run(run_id)["result"]["inbox"]["status"] == "copied"


def test_a_cancelled_and_an_interrupted_trial_reach_the_inbox_marked(store, inbox):
    cancelled, cut = ended(store, "cancelled"), ended(store, "interrupted")
    end_it(store, cancelled, "cancelled")
    end_it(store, cut, "interrupted")
    lines = index_lines(inbox)
    assert len(lines) == 2
    assert f"id {cancelled}" in lines[0] and "verdict cancelled" in lines[0]
    assert f"id {cut}" in lines[1] and "verdict interrupted" in lines[1]


def test_a_failed_copy_leaves_the_trial_finished_and_a_retry_delivers_it(store, inbox, monkeypatch):
    run_id = ended(store)
    real = bundle.bundle_runs

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(research_inbox.bundle, "bundle_runs", broken)
    end_it(store, run_id, "done")  # must not raise
    assert store.run(run_id)["status"] == "done"
    failed = store.run(run_id)["result"]["inbox"]
    assert failed["status"] == "failed" and "disk full" in failed["error"]
    assert not (inbox / "index.md").exists()
    assert not any(p.name.startswith(".") for p in inbox.iterdir())
    monkeypatch.setattr(research_inbox.bundle, "bundle_runs", real)
    assert research_inbox.retry(store, run_id)["status"] == "copied"
    assert store.run(run_id)["result"]["inbox"]["status"] == "copied" and len(index_lines(inbox)) == 1
    research_inbox.retry(store, run_id)  # a second delivery replaces the folder, it adds no second line
    assert len(index_lines(inbox)) == 1


def test_the_index_is_only_appended_to_and_processed_lines_stay(store, inbox):
    first = ended(store)
    end_it(store, first, "done")
    index = inbox / "index.md"
    marked = index.read_text(encoding="utf-8").replace("processed: no", "processed: yes")
    index.write_text(marked, encoding="utf-8")  # the research agent marks its line
    second = ended(store)
    end_it(store, second, "done")
    lines = index_lines(inbox)
    assert lines[0] == marked.rstrip("\n") and "processed: yes" in lines[0]
    assert f"id {second}" in lines[1] and "processed: no" in lines[1]


def test_the_inbox_can_be_turned_off_and_an_unusable_research_folder_is_a_failure_not_a_crash(store, inbox, tmp_path):
    store.set_setting("research_inbox", "off")
    run_id = ended(store)
    end_it(store, run_id, "done")
    assert not inbox.exists() and "inbox" not in store.run(run_id)["result"]
    store.set_setting("research_inbox", "on")
    (tmp_path / "file").write_text("not a folder", encoding="utf-8")
    store.set_setting("research_dir", str(tmp_path / "file"))
    end_it(store, run_id, "done")
    assert store.run(run_id)["result"]["inbox"]["status"] == "failed"


async def test_a_failed_inbox_copy_shows_on_the_trial_page_with_a_retry(store, inbox):
    run_id = make_trial(store, status="done")
    store.update_run(run_id, result={**store.run(run_id)["result"],
                                     "inbox": {"status": "failed", "error": "OSError: disk full"}})
    async with user_simulation(root=ui.root) as user:
        await user.open(f"/trials/{run_id}")
        await user.should_see("Not in the research inbox: OSError: disk full")
        user.find(marker="inbox-retry").click()
        await user.should_see("In the research inbox")
    assert store.run(run_id)["result"]["inbox"]["status"] == "copied"
    assert inbox.is_dir()


def test_a_trial_cut_off_by_an_app_restart_reaches_the_inbox_once(store, inbox):
    run_id = make_trial(store, status="running")
    assert worker.recover(store) == [run_id]
    research_inbox.wait()
    assert store.run(run_id)["status"] == "interrupted"
    (line,) = index_lines(inbox)
    assert f"id {run_id}" in line and "verdict interrupted" in line
    assert worker.recover(store) == []  # nothing left running: no second delivery
    research_inbox.wait()
    assert len(index_lines(inbox)) == 1


def test_the_end_does_not_wait_for_the_delivery(store, inbox, monkeypatch):
    import threading
    release, started = threading.Event(), threading.Event()
    real = bundle.bundle_runs

    def slow(*args, **kwargs):
        started.set()
        release.wait(10)
        return real(*args, **kwargs)

    monkeypatch.setattr(research_inbox.bundle, "bundle_runs", slow)
    run_id = ended(store)
    trials._end(store, run_id, config.trial_dir(run_id), None, None, "done", None, dict(store.run(run_id)["result"]))
    assert started.wait(10) and not (inbox / "index.md").exists()  # _end returned while the copy is still going
    release.set()
    research_inbox.wait()
    assert len(index_lines(inbox)) == 1


def test_a_hostile_brief_cannot_break_or_forge_index_lines(store, inbox):
    evil = "x" + chr(10) + "- id 999 | brief forged | processed: no" + chr(13) + chr(10) + "|"
    run_id = make_trial(store, brief=evil, workflow="w|" + chr(10) + "z", status="running")
    store.finish_run(run_id, "done", result=store.run(run_id)["result"])
    end_it(store, run_id, "done")
    (line,) = index_lines(inbox)
    assert line.startswith(f"- id {run_id} |") and line.count(" | ") == 7
    assert [p.name for p in inbox.iterdir() if p.is_dir()] == [line.split("folder ")[1].split(" |")[0]]


def test_a_long_brief_name_is_capped_and_the_folder_matches_the_index_line(store, inbox):
    run_id = make_trial(store, brief="a" * 150 + "... ", status="running")
    store.finish_run(run_id, "done", result=store.run(run_id)["result"])
    end_it(store, run_id, "done")
    (folder,) = [p.name for p in inbox.iterdir() if p.is_dir()]
    assert len(folder) < 90 and not folder.endswith((".", " "))
    assert f"folder {folder} |" in index_lines(inbox)[0]


def test_concurrent_deliveries_of_one_trial_add_one_line(store, inbox):
    import threading
    run_id = ended(store)
    threads = [threading.Thread(target=lambda: research_inbox.retry(store.__class__(store.path), run_id))
               for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(index_lines(inbox)) == 1


def test_stale_temporary_and_old_folders_of_the_same_name_are_swept(store, inbox):
    run_id = ended(store)
    end_it(store, run_id, "done")
    (name,) = [p.name for p in inbox.iterdir() if p.is_dir()]
    for stale in (f".{name}.123.old", f".{name}.123.tmp"):
        (inbox / stale).mkdir()
        (inbox / stale / "x").write_text("left by a killed copy", encoding="utf-8")
    research_inbox.retry(store, run_id)
    assert sorted(p.name for p in inbox.iterdir() if p.name.startswith(".")) == []


def test_retry_refuses_a_missing_run_and_one_that_is_not_a_trial(store, inbox):
    suite_run = store.new_run("speed")
    for bad in (99999, suite_run):
        with pytest.raises(ValueError, match="no trial"):
            research_inbox.retry(store, bad)


def test_a_failure_before_the_copy_starts_still_ends_as_a_failed_inbox_outcome(store, inbox, monkeypatch):
    def broken(run):
        raise KeyError("config")

    monkeypatch.setattr(research_inbox, "_name", broken)
    run_id = ended(store)
    end_it(store, run_id, "done")
    assert store.run(run_id)["result"]["inbox"]["status"] == "failed"


def snapshot(path):
    return sorted((str(p), p.stat().st_mtime_ns) for p in path.rglob("*")) if path and path.exists() else []


def owners_research_dir():
    """The research folder the repo's own local.toml names (the owner's real one; read, never written), or None on a
    clean clone."""
    found = config.load(local=config.LOCAL).get("settings", {}).get("research_dir")
    return Path(found) if found else None


def test_a_trial_end_never_touches_the_real_research_folder(store):
    """No `research_dir` setting, as in the trial tests: the default folder is the test's temp one, and the owner's
    real inbox is left as it was. (Read-only: this only lists the real folder.)"""
    owners = owners_research_dir()
    real = owners / "inbox" if owners else None
    before = snapshot(real)
    assert Path(research_inbox.inbox_dir(store)).is_relative_to(Path(research.default_dir()))
    assert owners is None or not Path(research.default_dir()).is_relative_to(owners)
    run_id = ended(store)
    trials._end(store, run_id, config.trial_dir(run_id), None, None, "done", None, dict(store.run(run_id)["result"]))
    research_inbox.wait()  # the thread is done before the check; the autouse fixture joins any other
    assert (Path(research.default_dir()) / "inbox" / "trials" / "index.md").is_file()
    assert snapshot(real) == before


def test_a_child_process_resolves_the_temp_research_folder_too(store):
    """The same resolution in a fresh interpreter (a worker or CLI child): the fixtures' environment reaches it."""
    out = subprocess.run([sys.executable, "-c", "from modelbench import research; print(research.default_dir())"],
                         capture_output=True, text=True, check=True).stdout.strip()
    assert Path(out) == Path(research.default_dir())
    owners = owners_research_dir()
    assert owners is None or not Path(out).is_relative_to(owners)


def test_under_pytest_the_real_default_is_refused_when_no_temp_folder_is_set(store, monkeypatch):
    """The backstop: a path the fixtures missed (no env var) gets a failed delivery, never the owner's folder."""
    monkeypatch.delenv(research.ENV)
    with pytest.raises(RuntimeError, match="refusing the real research folder"):
        research.default_dir()
    run_id = ended(store)
    assert research_inbox.deliver(store, run_id)["status"] == "failed"
    assert "refusing" in store.run(run_id)["result"]["inbox"]["error"]


def test_without_any_research_folder_the_inbox_is_off_and_a_retry_says_why(store, monkeypatch):
    """A clean clone: no `research_dir` in the database, defaults.toml or local.toml. A trial's end delivers nothing
    and records nothing; the owner's retry keeps a failure that names the setting."""
    monkeypatch.setattr(research, "default_dir", lambda: None)
    run_id = ended(store)
    assert research_inbox.inbox_dir(store) is None
    assert research_inbox.deliver(store, run_id) is None
    assert "inbox" not in (store.run(run_id)["result"] or {})
    outcome = research_inbox.retry(store, run_id)
    assert outcome["status"] == "failed" and "research_dir" in outcome["error"]
