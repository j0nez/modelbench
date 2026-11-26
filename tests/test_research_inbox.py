"""Ticket 41: every finished trial reaches research. A trial's end writes its bundle into the research inbox under
`research_dir` (a temp folder here) and appends one index line; stub trials, no model, never the real research
folder."""

import pytest
from conftest import FakeProbe
from nicegui.testing import user_simulation
from trial_stub import make_trial

from modelbench import config, research_inbox, telemetry, trial_isolation, trials, ui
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
    monkeypatch.setattr(trial_isolation, "LIVE_CONFIG", live)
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
    real = research_inbox.shutil.copytree

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(research_inbox.shutil, "copytree", broken)
    end_it(store, run_id, "done")  # must not raise
    assert store.run(run_id)["status"] == "done"
    failed = store.run(run_id)["result"]["inbox"]
    assert failed["status"] == "failed" and "disk full" in failed["error"]
    assert not (inbox / "index.md").exists()
    assert not any(p.name.startswith(".") for p in inbox.iterdir())
    monkeypatch.setattr(research_inbox.shutil, "copytree", real)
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
