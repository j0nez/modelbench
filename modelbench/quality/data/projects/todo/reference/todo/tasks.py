"""The operations on a task list: a list of task dicts with the keys id, title, done, priority and due."""

import re
from datetime import date

from .errors import InvalidValue, TaskNotFound

PRIORITIES = ("low", "normal", "high")
STATUSES = ("all", "open", "done")
DATE_FORM = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def check_date(text):
    """`text` when it is a date (YYYY-MM-DD, a real calendar day), else InvalidValue."""
    if not isinstance(text, str) or not DATE_FORM.fullmatch(text):
        raise InvalidValue(f"not a date of the form YYYY-MM-DD: {text!r}")
    try:
        date.fromisoformat(text)
    except ValueError:
        raise InvalidValue(f"not a real calendar day: {text!r}") from None
    return text


def _check_priority(priority):
    if priority not in PRIORITIES:
        raise InvalidValue(f"the priority must be one of {', '.join(PRIORITIES)}, not {priority!r}")


def add_task(tasks, title, priority="normal", due=None):
    """Append a new task to `tasks` and return it."""
    title = title.strip()
    if not title:
        raise InvalidValue("a task needs a title")
    _check_priority(priority)
    if due is not None:
        check_date(due)
    task = {"id": max((t["id"] for t in tasks), default=0) + 1, "title": title, "done": False,
            "priority": priority, "due": due}
    tasks.append(task)
    return task


def find_task(tasks, task_id):
    """The task with the id `task_id`, else TaskNotFound."""
    for task in tasks:
        if task["id"] == task_id:
            return task
    raise TaskNotFound(f"no task with id {task_id}")


def complete_task(tasks, task_id):
    """Mark the task done and return it."""
    task = find_task(tasks, task_id)
    task["done"] = True
    return task


def remove_task(tasks, task_id):
    """Take the task out of `tasks` and return it."""
    task = find_task(tasks, task_id)
    tasks.remove(task)
    return task


def set_due(tasks, task_id, due):
    """Set the task's due date (None clears it) and return the task."""
    if due is not None:
        check_date(due)
    task = find_task(tasks, task_id)
    task["due"] = due
    return task


def is_overdue(task, today):
    """Whether the task is open and was due before `today`."""
    return not task["done"] and task["due"] is not None and task["due"] < today


def filter_tasks(tasks, status="all", priority=None, overdue_on=None):
    """A new list of the tasks that pass every filter, in their original order."""
    if status not in STATUSES:
        raise InvalidValue(f"the status must be one of {', '.join(STATUSES)}, not {status!r}")
    if priority is not None:
        _check_priority(priority)
    if overdue_on is not None:
        check_date(overdue_on)
    kept = []
    for task in tasks:
        if status != "all" and task["done"] != (status == "done"):
            continue
        if priority is not None and task["priority"] != priority:
            continue
        if overdue_on is not None and not is_overdue(task, overdue_on):
            continue
        kept.append(task)
    return kept


def _by_id(task):
    return task["id"]


def _by_priority(task):
    return (-PRIORITIES.index(task["priority"]), task["id"])


def _by_due(task):
    return (task["due"] is None, task["due"] or "", task["id"])


SORT_KEYS = {"id": _by_id, "priority": _by_priority, "due": _by_due}


def sort_tasks(tasks, by="id"):
    """A new list of the tasks, sorted by id, priority (high first) or due date (none last)."""
    if by not in SORT_KEYS:
        raise InvalidValue(f"the sort key must be one of {', '.join(SORT_KEYS)}, not {by!r}")
    return sorted(tasks, key=SORT_KEYS[by])


def stats(tasks, today):
    """The counts of a task list on the day `today`, and the next due date of its open tasks."""
    check_date(today)
    open_tasks = [t for t in tasks if not t["done"]]
    return {"total": len(tasks), "open": len(open_tasks), "done": len(tasks) - len(open_tasks),
            "overdue": sum(is_overdue(t, today) for t in tasks),
            "next_due": min((t["due"] for t in open_tasks if t["due"] is not None), default=None)}


def format_task(task):
    """The task as one line: `[x] 2: Pay rent !high (due 2026-03-01)`."""
    line = f"[{'x' if task['done'] else ' '}] {task['id']}: {task['title']}"
    if task["priority"] != "normal":
        line += f" !{task['priority']}"
    if task["due"] is not None:
        line += f" (due {task['due']})"
    return line
