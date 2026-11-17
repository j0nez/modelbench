"""Tests of todo.errors. Put your own test files beside this one: pytest, plain functions named test_*."""

import pytest
from todo.errors import InvalidValue, StorageError, TaskNotFound, TodoError


def test_every_error_is_a_todo_error():
    for error in (StorageError, TaskNotFound, InvalidValue):
        assert issubclass(error, TodoError)


def test_an_error_carries_its_message():
    with pytest.raises(TodoError, match="no task with id 7"):
        raise TaskNotFound("no task with id 7")
