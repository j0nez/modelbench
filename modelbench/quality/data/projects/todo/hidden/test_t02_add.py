"""T02: add_task."""

import pytest
from support import task
from todo.errors import InvalidValue
from todo.tasks import add_task


def test_the_first_task_gets_id_1_and_the_defaults():
    tasks = []
    new = add_task(tasks, "Buy milk")
    assert new == task(1, "Buy milk")
    assert tasks == [task(1, "Buy milk")]


def test_the_new_task_is_appended_after_the_others():
    tasks = [task(1, "First")]
    new = add_task(tasks, "Second")
    assert new == task(2, "Second")
    assert tasks == [task(1, "First"), task(2, "Second")]


def test_ids_count_up():
    tasks = []
    assert [add_task(tasks, title)["id"] for title in ("a", "b", "c")] == [1, 2, 3]


@pytest.mark.parametrize("numbers", [[2, 7], [7, 2], [7]])
def test_the_id_is_the_largest_in_the_list_plus_one(numbers):
    tasks = [task(n) for n in numbers]
    assert add_task(tasks, "Next")["id"] == 8


def test_the_title_is_stripped_at_both_ends():
    tasks = []
    assert add_task(tasks, "  Buy  milk \n")["title"] == "Buy  milk"
    assert tasks[0]["title"] == "Buy  milk"


def test_priority_and_due_are_stored():
    tasks = []
    assert add_task(tasks, "Pay rent", priority="high", due="2026-03-01") == task(
        1, "Pay rent", priority="high", due="2026-03-01")
    assert add_task(tasks, "Nap", "low", "2026-04-15") == task(2, "Nap", priority="low", due="2026-04-15")


def test_a_new_task_is_never_done():
    tasks = [task(1, done=True)]
    assert add_task(tasks, "Again")["done"] is False


@pytest.mark.parametrize("title", ["", "   ", "\t\n"])
def test_an_empty_title_raises_and_adds_nothing(title):
    tasks = [task(1)]
    with pytest.raises(InvalidValue):
        add_task(tasks, title)
    assert tasks == [task(1)]


@pytest.mark.parametrize("priority", ["urgent", ""])
def test_an_unknown_priority_raises_and_adds_nothing(priority):
    tasks = [task(1)]
    with pytest.raises(InvalidValue):
        add_task(tasks, "Fine title", priority=priority)
    assert tasks == [task(1)]
