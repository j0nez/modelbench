"""The exceptions of todo. This module is complete."""


class TodoError(Exception):
    """The base of every error todo raises on purpose."""


class StorageError(TodoError):
    """The task file cannot be read as a task list."""


class TaskNotFound(TodoError):
    """No task has the id that was asked for."""


class InvalidValue(TodoError):
    """A title, priority, date, status or sort key that is not allowed."""
