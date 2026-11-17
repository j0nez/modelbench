"""T10: the options of list, and the command stats."""

import pytest
from support import is_error, read_tasks, run, task, write_tasks

LINES = {
    1: "[ ] 1: Buy milk",
    2: "[x] 2: Pay rent !high (due 2026-03-01)",
    3: "[ ] 3: Call mum !high (due 2026-03-01)",
    4: "[ ] 4: Nap !low (due 2026-03-20)",
    5: "[x] 5: Old chore !low",
    6: "[ ] 6: Read (due 2026-02-10)",
}


def sample():
    """Stored out of id order: 4, 1, 3, 6, 2, 5."""
    return [
        task(4, "Nap", priority="low", due="2026-03-20"),
        task(1, "Buy milk"),
        task(3, "Call mum", priority="high", due="2026-03-01"),
        task(6, "Read", due="2026-02-10"),
        task(2, "Pay rent", done=True, priority="high", due="2026-03-01"),
        task(5, "Old chore", done=True, priority="low"),
    ]


@pytest.fixture
def path(tmp_path):
    file = tmp_path / "tasks.json"
    write_tasks(file, sample())
    return file


def lines(*numbers):
    return [LINES[n] for n in numbers]


def test_list_without_options_keeps_the_files_order(path, capsys):
    assert run(capsys, path, "list") == (0, lines(4, 1, 3, 6, 2, 5))


def test_list_filters_by_status(path, capsys):
    assert run(capsys, path, "list", "--status", "open") == (0, lines(4, 1, 3, 6))
    assert run(capsys, path, "list", "--status", "done") == (0, lines(2, 5))
    assert run(capsys, path, "list", "--status", "all") == (0, lines(4, 1, 3, 6, 2, 5))


def test_list_filters_by_priority(path, capsys):
    assert run(capsys, path, "list", "--priority", "high") == (0, lines(3, 2))
    assert run(capsys, path, "list", "--priority", "normal") == (0, lines(1, 6))


def test_list_filters_by_overdue_on_a_day(path, capsys):
    assert run(capsys, path, "list", "--overdue-on", "2026-03-10") == (0, lines(3, 6))
    assert run(capsys, path, "list", "--overdue-on", "2026-04-01") == (0, lines(4, 3, 6))


def test_list_sorts(path, capsys):
    assert run(capsys, path, "list", "--sort", "id") == (0, lines(1, 2, 3, 4, 5, 6))
    assert run(capsys, path, "list", "--sort", "priority") == (0, lines(2, 3, 1, 6, 4, 5))
    assert run(capsys, path, "list", "--sort", "due") == (0, lines(6, 2, 3, 4, 1, 5))


def test_list_filters_then_sorts(path, capsys):
    assert run(capsys, path, "list", "--status", "open", "--sort", "due") == (0, lines(6, 3, 4, 1))
    assert run(capsys, path, "list", "--sort", "id", "--status", "open", "--priority", "high") == (0, lines(3))
    assert run(capsys, path, "list", "--overdue-on", "2026-04-01", "--sort", "priority", "--status",
               "open") == (0, lines(3, 6, 4))


def test_list_prints_no_tasks_when_nothing_passes_the_filters(path, capsys):
    assert run(capsys, path, "list", "--status", "done", "--overdue-on", "2026-04-01") == (0, ["no tasks"])
    assert run(capsys, path, "list", "--overdue-on", "2026-01-01", "--sort", "due") == (0, ["no tasks"])


@pytest.mark.parametrize("option, value", [("--status", "closed"), ("--priority", "urgent"), ("--sort", "title"),
                                           ("--overdue-on", "soon"), ("--overdue-on", "2026-02-30")])
def test_a_list_option_value_that_is_not_allowed_is_an_error(path, capsys, option, value):
    assert is_error(run(capsys, path, "list", option, value))


def test_stats_prints_five_lines(path, capsys):
    assert run(capsys, path, "stats", "2026-03-10") == (0, ["total: 6", "open: 4", "done: 2", "overdue: 2",
                                                            "next due: 2026-02-10"])
    assert run(capsys, path, "stats", "2026-01-01") == (0, ["total: 6", "open: 4", "done: 2", "overdue: 0",
                                                            "next due: 2026-02-10"])


def test_stats_prints_none_when_no_open_task_has_a_due_date(tmp_path, capsys):
    file = tmp_path / "few.json"
    write_tasks(file, [task(1, "Buy milk"), task(2, "Pay rent", done=True, due="2026-03-01")])
    assert run(capsys, file, "stats", "2026-03-10") == (0, ["total: 2", "open: 1", "done: 1", "overdue: 0",
                                                            "next due: none"])


def test_stats_of_a_missing_file_counts_nothing(tmp_path, capsys):
    assert run(capsys, tmp_path / "missing.json", "stats", "2026-03-10") == (
        0, ["total: 0", "open: 0", "done: 0", "overdue: 0", "next due: none"])


@pytest.mark.parametrize("today", ["today", "2026-02-30"])
def test_stats_with_a_today_that_is_not_a_date_is_an_error(path, capsys, today):
    assert is_error(run(capsys, path, "stats", today))


def test_list_and_stats_leave_the_file_as_it_was(path, capsys):
    run(capsys, path, "list", "--status", "open", "--sort", "due")
    run(capsys, path, "stats", "2026-03-10")
    assert read_tasks(path) == sample()
