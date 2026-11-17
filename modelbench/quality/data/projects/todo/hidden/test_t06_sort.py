"""T06: sort_tasks."""

import copy

import pytest
from support import ids, task
from todo.errors import InvalidValue
from todo.tasks import sort_tasks


def sample():
    return [
        task(4, "Nap", priority="low", due="2026-03-20"),
        task(1, "Buy milk"),
        task(3, "Call mum", priority="high", due="2026-03-01"),
        task(5, "Old chore", done=True, priority="high"),
        task(2, "Pay rent", done=True, due="2026-03-01"),
        task(6, "Read", priority="low", due="2026-02-10"),
    ]


def test_the_default_sorts_by_ascending_id():
    assert ids(sort_tasks(sample())) == [1, 2, 3, 4, 5, 6]
    assert ids(sort_tasks(sample(), by="id")) == [1, 2, 3, 4, 5, 6]
    assert ids(sort_tasks(sample(), "id")) == [1, 2, 3, 4, 5, 6]


def test_by_priority_puts_high_first_then_normal_then_low_ties_by_id():
    assert ids(sort_tasks(sample(), by="priority")) == [3, 5, 1, 2, 4, 6]


def test_by_due_puts_the_earliest_first_and_no_due_date_last_ties_by_id():
    assert ids(sort_tasks(sample(), by="due")) == [6, 2, 3, 4, 1, 5]


def test_the_sorted_list_holds_the_whole_tasks():
    tasks = [task(2, "b", priority="high"), task(1, "a", due="2026-03-01")]
    assert sort_tasks(tasks) == [task(1, "a", due="2026-03-01"), task(2, "b", priority="high")]


@pytest.mark.parametrize("by", ["id", "priority", "due"])
def test_the_list_given_is_left_as_it_was(by):
    tasks = sample()
    before = copy.deepcopy(tasks)
    result = sort_tasks(tasks, by=by)
    assert tasks == before
    assert result is not tasks


def test_an_empty_list_sorts_to_an_empty_list():
    for by in ("id", "priority", "due"):
        assert sort_tasks([], by=by) == []


def test_tasks_without_any_due_date_sort_by_id():
    assert ids(sort_tasks([task(3), task(1), task(2)], by="due")) == [1, 2, 3]


@pytest.mark.parametrize("by", ["title", "", "ID"])
def test_any_other_sort_key_raises(by):
    with pytest.raises(InvalidValue):
        sort_tasks(sample(), by=by)
