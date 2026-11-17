"""Reading and writing the task file: a JSON file that holds one task list."""

import json
from pathlib import Path

from .errors import StorageError


def load_tasks(path):
    """The task list in the file at `path`; an empty list when there is no such file."""
    path = Path(path)
    if not path.exists():
        return []
    try:
        tasks = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:  # not JSON, or not UTF-8
        raise StorageError(f"{path} is not valid JSON: {error}") from error
    if not isinstance(tasks, list):
        raise StorageError(f"{path} does not hold a list of tasks")
    return tasks


def save_tasks(path, tasks):
    """Write the task list to `path` as JSON, creating the file or replacing its content."""
    Path(path).write_text(json.dumps(tasks, indent=2), encoding="utf-8")
