"""T07: stats."""

import copy

import pytest
from support import task
from todo.errors import InvalidValue
from todo.tasks import stats


def sample():
    return [
        task(1, "Buy milk"),
        task(2, "Pay rent", done=True, priority="high", due="2026-02-01"),
        task(3, "Call mum", priority="high", due="2026-03-01"),
        task(4, "Nap", priority="low", due="2026-03-20"),
        task(5, "Read", due="2026-03-10"),
    ]


def test_stats_counts_the_tasks_on_a_day():
    assert stats(sample(), "2026-03-10") == {"total": 5, "open": 4, "done": 1, "overdue": 1,
                                             "next_due": "2026-03-01"}


def test_a_task_due_today_is_not_overdue_and_a_done_task_never_is():
    assert stats(sample(), "2026-03-01")["overdue"] == 0
    assert stats(sample(), "2026-03-11")["overdue"] == 2
    assert stats(sample(), "2027-01-01")["overdue"] == 3


def test_next_due_is_the_earliest_due_date_of_the_open_tasks_whatever_the_day():
    assert stats(sample(), "2026-01-01")["next_due"] == "2026-03-01"
    assert stats(sample(), "2027-01-01")["next_due"] == "2026-03-01"
    tasks = [task(1, due="2026-05-05"), task(2, due="2026-04-04"), task(3, done=True, due="2026-01-01")]
    assert stats(tasks, "2026-03-10")["next_due"] == "2026-04-04"


def test_next_due_is_none_when_no_open_task_has_a_due_date():
    tasks = [task(1), task(2, done=True, due="2026-03-01")]
    assert stats(tasks, "2026-03-10") == {"total": 2, "open": 1, "done": 1, "overdue": 0, "next_due": None}


def test_an_empty_list_has_zero_counts():
    assert stats([], "2026-03-10") == {"total": 0, "open": 0, "done": 0, "overdue": 0, "next_due": None}


def test_all_done_tasks_count_as_done():
    tasks = [task(1, done=True), task(2, done=True, due="2026-03-01")]
    assert stats(tasks, "2026-03-10") == {"total": 2, "open": 0, "done": 2, "overdue": 0, "next_due": None}


def test_the_list_given_is_left_as_it_was():
    tasks = sample()
    before = copy.deepcopy(tasks)
    stats(tasks, "2026-03-10")
    assert tasks == before


@pytest.mark.parametrize("today", ["today", "2026-02-30", "2026-3-1"])
def test_a_today_that_is_not_a_date_raises(today):
    with pytest.raises(InvalidValue):
        stats(sample(), today)
