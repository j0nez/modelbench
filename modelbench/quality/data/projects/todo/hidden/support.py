"""What the tests share: task dicts, the task file read and written with plain json, one call of the command line."""

import json


def task(number, title="Task", done=False, priority="normal", due=None):
    """A task dict, as spec.md's data model has it."""
    return {"id": number, "title": title, "done": done, "priority": priority, "due": due}


def ids(tasks):
    return [t["id"] for t in tasks]


def write_tasks(path, tasks):
    path.write_text(json.dumps(tasks), encoding="utf-8")


def read_tasks(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(capsys, *argv):
    """Call main with `argv` (as strings): (its return value, the lines it printed to standard output)."""
    from todo.cli import main

    capsys.readouterr()
    code = main([str(a) for a in argv])
    return code, capsys.readouterr().out.splitlines()


def is_error(result):
    """Whether a `run` result is an error: return code 1 and one line that starts with `error: `."""
    code, lines = result
    return code == 1 and len(lines) == 1 and lines[0].startswith("error: ")
