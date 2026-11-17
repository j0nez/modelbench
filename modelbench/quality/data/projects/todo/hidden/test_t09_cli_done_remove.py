"""T09: main with the commands done and remove, and the error line of every command."""

import pytest
from support import is_error, read_tasks, run, task, write_tasks


def sample():
    return [task(1, "Buy milk"), task(2, "Pay rent", priority="high", due="2026-03-01"), task(5, "Nap")]


def test_done_completes_the_task_and_saves_the_file(tmp_path, capsys):
    path = tmp_path / "tasks.json"
    write_tasks(path, sample())
    assert run(capsys, path, "done", "2") == (0, ["done 2"])
    assert read_tasks(path) == [task(1, "Buy milk"), task(2, "Pay rent", done=True, priority="high", due="2026-03-01"),
                                task(5, "Nap")]


def test_done_on_a_done_task_is_no_error(tmp_path, capsys):
    path = tmp_path / "tasks.json"
    write_tasks(path, [task(1, "Buy milk", done=True)])
    assert run(capsys, path, "done", "1") == (0, ["done 1"])
    assert read_tasks(path) == [task(1, "Buy milk", done=True)]


def test_remove_takes_the_task_out_and_saves_the_file(tmp_path, capsys):
    path = tmp_path / "tasks.json"
    write_tasks(path, sample())
    assert run(capsys, path, "remove", "2") == (0, ["removed 2"])
    assert read_tasks(path) == [task(1, "Buy milk"), task(5, "Nap")]


def test_done_and_remove_show_in_the_list(tmp_path, capsys):
    path = tmp_path / "tasks.json"
    write_tasks(path, sample())
    run(capsys, path, "done", "5")
    run(capsys, path, "remove", "1")
    assert run(capsys, path, "list") == (0, ["[ ] 2: Pay rent !high (due 2026-03-01)", "[x] 5: Nap"])


@pytest.mark.parametrize("command", ["done", "remove"])
def test_an_unknown_id_is_an_error_line_and_return_code_1(tmp_path, capsys, command):
    path = tmp_path / "tasks.json"
    write_tasks(path, sample())
    assert is_error(run(capsys, path, command, "3"))
    assert read_tasks(path) == sample()


@pytest.mark.parametrize("command", ["done", "remove"])
def test_an_id_in_a_missing_file_is_an_error(tmp_path, capsys, command):
    assert is_error(run(capsys, tmp_path / "missing.json", command, "1"))


@pytest.mark.parametrize("arguments", [["   "], ["Tax", "--priority", "urgent"], ["Tax", "--due", "2026-02-30"],
                                       ["Tax", "--due", "tomorrow"]])
def test_add_with_a_value_that_is_not_allowed_is_an_error_and_adds_nothing(tmp_path, capsys, arguments):
    path = tmp_path / "tasks.json"
    write_tasks(path, sample())
    assert is_error(run(capsys, path, "add", *arguments))
    assert read_tasks(path) == sample()


@pytest.mark.parametrize("command", [["list"], ["add", "Tax"], ["done", "1"], ["remove", "1"]])
@pytest.mark.parametrize("content", ["not json", '{"id": 1}'])
def test_a_task_file_that_cannot_be_loaded_is_an_error(tmp_path, capsys, command, content):
    path = tmp_path / "tasks.json"
    path.write_text(content, encoding="utf-8")
    assert is_error(run(capsys, path, *command))
    assert path.read_text(encoding="utf-8") == content


def test_a_command_works_again_after_an_error(tmp_path, capsys):
    path = tmp_path / "tasks.json"
    write_tasks(path, sample())
    assert is_error(run(capsys, path, "done", "9"))
    assert run(capsys, path, "done", "1") == (0, ["done 1"])
