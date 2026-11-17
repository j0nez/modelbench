"""T03: find_task, complete_task, remove_task."""

import pytest
from support import ids, task
from todo.errors import TaskNotFound
from todo.tasks import add_task, complete_task, find_task, remove_task


def sample():
    return [task(1, "One"), task(2, "Two"), task(5, "Five", priority="high")]


def test_find_returns_the_task_with_that_id():
    tasks = sample()
    assert find_task(tasks, 5) == task(5, "Five", priority="high")
    assert find_task(tasks, 1) == task(1, "One")
    assert tasks == sample()


@pytest.mark.parametrize("function", [find_task, complete_task, remove_task])
def test_an_unknown_id_raises_task_not_found_and_changes_nothing(function):
    tasks = sample()
    with pytest.raises(TaskNotFound):
        function(tasks, 3)
    assert tasks == sample()
    with pytest.raises(TaskNotFound):
        function([], 1)


def test_complete_marks_the_task_done_and_returns_it():
    tasks = sample()
    assert complete_task(tasks, 2) == task(2, "Two", done=True)
    assert tasks == [task(1, "One"), task(2, "Two", done=True), task(5, "Five", priority="high")]


def test_completing_a_done_task_is_no_error():
    tasks = [task(1, done=True)]
    assert complete_task(tasks, 1) == task(1, done=True)
    assert tasks == [task(1, done=True)]


def test_remove_takes_the_task_out_and_returns_it():
    tasks = sample()
    assert remove_task(tasks, 2) == task(2, "Two")
    assert tasks == [task(1, "One"), task(5, "Five", priority="high")]


def test_removing_the_only_task_leaves_an_empty_list():
    tasks = [task(4)]
    assert remove_task(tasks, 4) == task(4)
    assert tasks == []


def test_a_removed_task_is_not_found_again():
    tasks = sample()
    remove_task(tasks, 1)
    with pytest.raises(TaskNotFound):
        find_task(tasks, 1)


def test_the_next_id_follows_the_largest_id_left():
    tasks = sample()
    remove_task(tasks, 5)
    assert add_task(tasks, "New")["id"] == 3
    remove_task(tasks, 1)
    assert add_task(tasks, "Newer")["id"] == 4
    assert ids(tasks) == [2, 3, 4]
