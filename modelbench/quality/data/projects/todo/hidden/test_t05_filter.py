"""T05: filter_tasks."""

import copy

import pytest
from support import ids, task
from todo.errors import InvalidValue
from todo.tasks import filter_tasks


def sample():
    return [
        task(1, "Buy milk"),
        task(2, "Pay rent", done=True, priority="high", due="2026-03-01"),
        task(3, "Call mum", priority="high", due="2026-03-01"),
        task(4, "Nap", priority="low", due="2026-03-20"),
        task(5, "Old chore", done=True, priority="low"),
    ]


def test_without_filters_every_task_is_kept_in_a_new_list():
    tasks = sample()
    kept = filter_tasks(tasks)
    assert kept == sample()
    assert kept is not tasks


def test_status_keeps_the_open_or_the_done_tasks():
    assert ids(filter_tasks(sample(), status="open")) == [1, 3, 4]
    assert ids(filter_tasks(sample(), status="done")) == [2, 5]
    assert ids(filter_tasks(sample(), status="all")) == [1, 2, 3, 4, 5]
    assert ids(filter_tasks(sample(), "open")) == [1, 3, 4]


def test_priority_keeps_the_tasks_of_that_priority():
    assert ids(filter_tasks(sample(), priority="high")) == [2, 3]
    assert ids(filter_tasks(sample(), priority="normal")) == [1]
    assert ids(filter_tasks(sample(), priority="low")) == [4, 5]


def test_overdue_on_keeps_the_tasks_overdue_on_that_day():
    assert ids(filter_tasks(sample(), overdue_on="2026-03-10")) == [3]
    assert ids(filter_tasks(sample(), overdue_on="2026-04-01")) == [3, 4]
    assert filter_tasks(sample(), overdue_on="2026-03-01") == []


def test_filters_combine():
    assert ids(filter_tasks(sample(), status="open", priority="high")) == [3]
    assert ids(filter_tasks(sample(), status="done", priority="low")) == [5]
    assert ids(filter_tasks(sample(), priority="low", overdue_on="2026-04-01")) == [4]
    assert filter_tasks(sample(), status="done", overdue_on="2026-04-01") == []


def test_the_kept_tasks_are_whole_and_in_their_original_order():
    tasks = [task(3, "c"), task(1, "a", done=True), task(2, "b")]
    assert filter_tasks(tasks, status="open") == [task(3, "c"), task(2, "b")]


def test_the_list_given_is_left_as_it_was():
    tasks = sample()
    before = copy.deepcopy(tasks)
    filter_tasks(tasks, status="open", priority="high", overdue_on="2026-03-10")
    assert tasks == before


def test_an_empty_list_filters_to_an_empty_list():
    assert filter_tasks([]) == []
    assert filter_tasks([], status="open", priority="low", overdue_on="2026-03-10") == []


@pytest.mark.parametrize("filters", [{"status": "closed"}, {"status": ""}, {"priority": "urgent"},
                                     {"overdue_on": "soon"}, {"overdue_on": "2026-02-30"}])
def test_a_filter_value_that_is_not_allowed_raises(filters):
    with pytest.raises(InvalidValue):
        filter_tasks(sample(), **filters)
