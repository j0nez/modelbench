"""T08: format_task, and main with the commands add and list."""

import pytest
from support import read_tasks, run, task, write_tasks
from todo.tasks import format_task


@pytest.mark.parametrize("shown, line", [
    (task(1, "Buy milk"), "[ ] 1: Buy milk"),
    (task(3, "Nap", priority="low"), "[ ] 3: Nap !low"),
    (task(4, "Call mum", due="2026-03-05"), "[ ] 4: Call mum (due 2026-03-05)"),
    (task(2, "Pay rent", done=True, priority="high", due="2026-03-01"), "[x] 2: Pay rent !high (due 2026-03-01)"),
    (task(12, "Water the plants", done=True), "[x] 12: Water the plants"),
    (task(7, "Tax", priority="high"), "[ ] 7: Tax !high"),
    (task(8, "Dentist", done=True, priority="low", due="2026-11-30"), "[x] 8: Dentist !low (due 2026-11-30)"),
])
def test_format_task_builds_the_line_of_a_task(shown, line):
    assert format_task(shown) == line


def test_add_makes_the_file_with_the_first_task(tmp_path, capsys):
    path = tmp_path / "tasks.json"
    assert run(capsys, path, "add", "Buy milk") == (0, ["added 1"])
    assert read_tasks(path) == [task(1, "Buy milk")]


def test_add_appends_to_the_tasks_the_file_holds(tmp_path, capsys):
    path = tmp_path / "tasks.json"
    write_tasks(path, [task(1, "Buy milk", done=True), task(4, "Nap", priority="low")])
    assert run(capsys, path, "add", "Call mum") == (0, ["added 5"])
    assert read_tasks(path) == [task(1, "Buy milk", done=True), task(4, "Nap", priority="low"), task(5, "Call mum")]


def test_add_twice_counts_the_ids_up(tmp_path, capsys):
    path = tmp_path / "tasks.json"
    assert run(capsys, path, "add", "One") == (0, ["added 1"])
    assert run(capsys, path, "add", "Two") == (0, ["added 2"])
    assert read_tasks(path) == [task(1, "One"), task(2, "Two")]


def test_add_takes_a_priority_and_a_due_date_after_the_title(tmp_path, capsys):
    path = tmp_path / "tasks.json"
    assert run(capsys, path, "add", "Pay rent", "--priority", "high", "--due", "2026-03-01") == (0, ["added 1"])
    assert run(capsys, path, "add", "Nap", "--due", "2026-03-20", "--priority", "low") == (0, ["added 2"])
    assert run(capsys, path, "add", "Tax", "--priority", "high") == (0, ["added 3"])
    assert run(capsys, path, "add", "Read", "--due", "2026-04-01") == (0, ["added 4"])
    assert read_tasks(path) == [task(1, "Pay rent", priority="high", due="2026-03-01"),
                                task(2, "Nap", priority="low", due="2026-03-20"), task(3, "Tax", priority="high"),
                                task(4, "Read", due="2026-04-01")]


def test_list_prints_one_line_per_task_in_the_files_order(tmp_path, capsys):
    path = tmp_path / "tasks.json"
    write_tasks(path, [task(1, "Buy milk"), task(2, "Pay rent", done=True, priority="high", due="2026-03-01"),
                       task(3, "Nap", priority="low"), task(4, "Call mum", due="2026-03-05")])
    assert run(capsys, path, "list") == (0, ["[ ] 1: Buy milk", "[x] 2: Pay rent !high (due 2026-03-01)",
                                             "[ ] 3: Nap !low", "[ ] 4: Call mum (due 2026-03-05)"])


def test_list_without_tasks_prints_no_tasks(tmp_path, capsys):
    assert run(capsys, tmp_path / "missing.json", "list") == (0, ["no tasks"])
    write_tasks(tmp_path / "empty.json", [])
    assert run(capsys, tmp_path / "empty.json", "list") == (0, ["no tasks"])


def test_list_shows_what_add_stored(tmp_path, capsys):
    path = tmp_path / "tasks.json"
    run(capsys, path, "add", "Buy milk")
    run(capsys, path, "add", "Pay rent", "--priority", "high", "--due", "2026-03-01")
    assert run(capsys, path, "list") == (0, ["[ ] 1: Buy milk", "[ ] 2: Pay rent !high (due 2026-03-01)"])
