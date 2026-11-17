"""T04: check_date, the due date check of add_task, set_due, is_overdue."""

import pytest
from support import task
from todo.errors import InvalidValue, TaskNotFound
from todo.tasks import add_task, check_date, is_overdue, set_due

NOT_DATES = ["2026-3-1", "20260301", "2026-02-30", "tomorrow", "", "2026-13-01", "2025-02-29", "01.03.2026"]


@pytest.mark.parametrize("text", ["2026-03-01", "1999-12-31", "2024-02-29"])
def test_check_date_returns_a_date_unchanged(text):
    assert check_date(text) == text


@pytest.mark.parametrize("text", NOT_DATES)
def test_check_date_raises_for_what_is_not_a_date(text):
    with pytest.raises(InvalidValue):
        check_date(text)


def test_add_task_takes_a_date_or_none_as_due():
    tasks = []
    assert add_task(tasks, "Pay rent", due="2026-03-01")["due"] == "2026-03-01"
    assert add_task(tasks, "Nap", due=None)["due"] is None
    assert add_task(tasks, "Walk")["due"] is None


@pytest.mark.parametrize("due", ["next week", "2026-02-30", "2026-3-1"])
def test_add_task_raises_for_a_bad_due_date_and_adds_nothing(due):
    tasks = [task(1)]
    with pytest.raises(InvalidValue):
        add_task(tasks, "Fine title", due=due)
    assert tasks == [task(1)]


def test_set_due_sets_the_date_and_returns_the_task():
    tasks = [task(1, "One"), task(2, "Two", due="2026-01-01")]
    assert set_due(tasks, 1, "2026-03-05") == task(1, "One", due="2026-03-05")
    assert set_due(tasks, 2, "2026-06-30") == task(2, "Two", due="2026-06-30")
    assert tasks == [task(1, "One", due="2026-03-05"), task(2, "Two", due="2026-06-30")]


def test_set_due_with_none_clears_the_date():
    tasks = [task(1, "One", due="2026-03-05")]
    assert set_due(tasks, 1, None) == task(1, "One")
    assert tasks == [task(1, "One")]


@pytest.mark.parametrize("due", ["soon", "2026-02-30", "20260301"])
def test_set_due_raises_for_a_bad_date_and_changes_nothing(due):
    tasks = [task(1, "One", due="2026-03-05")]
    with pytest.raises(InvalidValue):
        set_due(tasks, 1, due)
    assert tasks == [task(1, "One", due="2026-03-05")]


def test_set_due_raises_task_not_found_for_an_unknown_id():
    tasks = [task(1, "One")]
    with pytest.raises(TaskNotFound):
        set_due(tasks, 2, "2026-03-05")
    assert tasks == [task(1, "One")]


def test_an_open_task_is_overdue_after_its_due_date():
    assert is_overdue(task(1, due="2026-03-01"), "2026-03-02") is True
    assert is_overdue(task(1, due="2025-12-31"), "2026-01-01") is True


def test_a_task_is_not_overdue_on_or_before_its_due_date():
    assert is_overdue(task(1, due="2026-03-01"), "2026-03-01") is False
    assert is_overdue(task(1, due="2026-03-01"), "2026-02-28") is False


def test_a_task_without_a_due_date_is_never_overdue():
    assert is_overdue(task(1), "2026-03-02") is False


def test_a_done_task_is_never_overdue():
    assert is_overdue(task(1, done=True, due="2026-03-01"), "2026-03-02") is False
    assert is_overdue(task(1, done=True), "2026-03-02") is False
