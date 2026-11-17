# todo

A small task-list library with a command-line front end: the Python package `todo`. Python 3.13, standard library
only. No network, no subprocesses and no real clock: the current day is always passed in.

## Files

- `todo/errors.py`: the exceptions. Complete, leave it as it is.
- `todo/storage.py`: reads and writes the task file.
- `todo/tasks.py`: the operations on a task list.
- `todo/cli.py`: the command line, as the function `main(argv)`.
- `tests/`: your own pytest tests.

## Data model

A task is a dict with exactly these five keys:

| key        | value                                                |
|------------|------------------------------------------------------|
| `id`       | int, 1 or more, unique in its list                   |
| `title`    | str, not empty, no whitespace at its ends            |
| `done`     | bool                                                 |
| `priority` | `"low"`, `"normal"` or `"high"`                      |
| `due`      | a date, or `None` when the task has no due date      |

A task list is a Python list of tasks. An open task is one whose `done` is `False`.

A date is a str of the exact form `YYYY-MM-DD` (four digits, two digits, two digits) that names a real calendar day.
`"2026-03-01"` is a date. `"2026-3-1"`, `"20260301"`, `"2026-02-30"`, `"tomorrow"` and `""` are not. Dates compare
correctly as plain strings: `"2026-03-01" < "2026-03-10"`.

The task file is a JSON file (UTF-8) holding one task list: a JSON array of objects with the five keys.

## Errors: `todo/errors.py`

`TodoError` is the base class; `StorageError`, `TaskNotFound` and `InvalidValue` are its subclasses. Raise exactly
the class this document names. The message text is up to you.

## Storage: `todo/storage.py`

`path` is a str or a `pathlib.Path`. Its folder always exists.

- `load_tasks(path) -> list`: the task list in the file at `path`; `[]` when there is no such file. Raises
  `StorageError` when the file is not valid JSON, or is valid JSON whose top-level value is not a list.
- `save_tasks(path, tasks) -> None`: writes the task list to `path` as JSON, creating the file or replacing it.

## Tasks: `todo/tasks.py`

`PRIORITIES = ("low", "normal", "high")` is already there. In every function below `tasks` is a task list and
`task_id` an int. Three rules hold for all of them:

- When no task in `tasks` has the id `task_id`, the function raises `TaskNotFound`.
- Arguments are checked before anything else happens, and a function that raises changes nothing.
- `today` and `overdue_on` must be dates, else `InvalidValue` (only `is_overdue` does not check).

### Changing a task list

- `add_task(tasks, title, priority="normal", due=None) -> dict`: makes a new task, appends it to `tasks` and returns
  it. Its `id` is 1 when `tasks` is empty, otherwise the largest id in `tasks` plus 1. Its `title` is `title` with
  the whitespace at both ends stripped. Its `done` is `False`. Raises `InvalidValue` when the stripped title is
  empty, when `priority` is not in `PRIORITIES`, or when `due` is neither `None` nor a date.
- `find_task(tasks, task_id) -> dict`: the task with that id.
- `complete_task(tasks, task_id) -> dict`: sets the task's `done` to `True` and returns the task. A task that is
  already done stays done; that is no error.
- `remove_task(tasks, task_id) -> dict`: takes the task out of `tasks` and returns it. The other tasks keep their
  order.
- `set_due(tasks, task_id, due) -> dict`: sets the task's `due` to `due` and returns the task. `due` is a date, or
  `None` to clear the due date; anything else raises `InvalidValue`.

### Dates

- `check_date(text) -> str`: returns `text` unchanged when it is a date, else raises `InvalidValue`.
- `is_overdue(task, today) -> bool`: `True` when the task is open, has a due date, and that date is before `today`
  (`due < today`). Otherwise `False`: a task due on `today` is not overdue, a done task never is.

### Views

Both return a new list holding the same task dicts and leave `tasks` as it was.

- `filter_tasks(tasks, status="all", priority=None, overdue_on=None) -> list`: the tasks that pass every filter, in
  their original order. A `status`, `priority` or `overdue_on` other than the values named here raises
  `InvalidValue`.
  - `status`: `"all"` keeps every task, `"open"` the open ones, `"done"` the done ones.
  - `priority`: `None` keeps every task; a value of `PRIORITIES` keeps the tasks with that priority.
  - `overdue_on`: `None` keeps every task; a date keeps the tasks for which `is_overdue(task, overdue_on)` is
    `True`.
- `sort_tasks(tasks, by="id") -> list`: the tasks sorted. Tasks that tie (the same priority, the same due date, or
  no due date) are ordered by ascending id. A `by` other than these three raises `InvalidValue`.
  - `by="id"`: ascending id.
  - `by="priority"`: `"high"` first, then `"normal"`, then `"low"`.
  - `by="due"`: earliest due date first; tasks without a due date come after all the others.

### Reports

- `stats(tasks, today) -> dict`: a dict with exactly these keys:
  - `"total"`: the number of tasks
  - `"open"`: the number of open tasks
  - `"done"`: the number of done tasks
  - `"overdue"`: the number of tasks for which `is_overdue(task, today)` is `True`
  - `"next_due"`: the earliest due date among the open tasks (overdue ones included), or `None` when no open task
    has a due date
- `format_task(task) -> str`: the task as one line, without a newline, built from these parts in this order:
  1. `[x]` for a done task, `[ ]` for an open one, then a space, the id, `: ` and the title
  2. ` !high` or ` !low` when the priority is not `"normal"`
  3. ` (due DATE)` when the task has a due date

  Examples: `[ ] 1: Buy milk`, `[ ] 3: Nap !low`, `[ ] 4: Call mum (due 2026-03-05)`,
  `[x] 2: Pay rent !high (due 2026-03-01)`.

## Command line: `todo/cli.py`

`main(argv) -> int` runs one command. `argv` is a list of str: `argv[0]` is the path of the task file, `argv[1]` the
command, the rest its arguments. Options (`--name VALUE`) come after the command's other arguments, in any order.
`TITLE` is one element of `argv`, spaces included. `main` writes to standard output with `print`, exactly the lines
given here and nothing else, and returns the exit code as an int. It does not call `sys.exit`.

Every command first loads the task file with `load_tasks` (so a missing file is an empty task list). `add`, `done`
and `remove` save it with `save_tasks` afterwards. Each prints what the table says and returns 0.

| `argv` after the file                                               | does                              | prints       |
|---------------------------------------------------------------------|-----------------------------------|--------------|
| `add TITLE [--priority P] [--due DATE]`                             | `add_task`                        | `added ID`   |
| `done ID`                                                           | `complete_task`                   | `done ID`    |
| `remove ID`                                                         | `remove_task`                     | `removed ID` |
| `list [--status S] [--priority P] [--overdue-on DATE] [--sort KEY]` | `filter_tasks`, then `sort_tasks` | the tasks    |
| `stats TODAY`                                                       | `stats`                           | five lines   |

- `ID` is the task's id in decimal, in `argv` and in the output: `main([file, "done", "2"])` prints `done 2`.
- `list` passes the options given to `filter_tasks` (`--status` as `status`, `--priority` as `priority`,
  `--overdue-on` as `overdue_on`). With `--sort KEY` it then sorts with `sort_tasks(..., by=KEY)`; without it the
  tasks stay in the order the file holds them. It prints one `format_task` line per task, or the single line
  `no tasks` when there is no task to print.
- `stats TODAY` prints these five lines, with the numbers of `stats(tasks, TODAY)`; the last line is
  `next due: none` when `next_due` is `None`:

  ```
  total: 4
  open: 3
  done: 1
  overdue: 1
  next due: 2026-03-01
  ```

**Errors.** When a command raises a `TodoError` (an unknown id, an empty title, a bad priority, date, status or sort
key, a task file that cannot be loaded), `main` prints one line that starts with `error: ` (the rest of the line is
up to you), does not save the task file and returns 1. Option values are checked by the functions of
`todo/tasks.py`, not by the argument parser: `--priority urgent` or `--sort title` is such an error, with return
code 1. What `main` does with a malformed command line (an unknown command, a missing argument, an `ID` that is
not a number) is not specified.
