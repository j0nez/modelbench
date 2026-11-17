"""The command line, as a function: `main(argv)` runs one command, prints its lines and returns the exit code."""

import argparse

from . import tasks as ops
from .errors import TodoError
from .storage import load_tasks, save_tasks


def _parser():
    parser = argparse.ArgumentParser(prog="todo")
    parser.add_argument("file")
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("add")
    add.add_argument("title")
    add.add_argument("--priority", default="normal")
    add.add_argument("--due")
    for name in ("done", "remove"):
        commands.add_parser(name).add_argument("id", type=int)
    listing = commands.add_parser("list")
    listing.add_argument("--status", default="all")
    listing.add_argument("--priority")
    listing.add_argument("--overdue-on")
    listing.add_argument("--sort")
    commands.add_parser("stats").add_argument("today")
    return parser


def _list(tasks, args):
    shown = ops.filter_tasks(tasks, status=args.status, priority=args.priority, overdue_on=args.overdue_on)
    if args.sort is not None:
        shown = ops.sort_tasks(shown, by=args.sort)
    for task in shown:
        print(ops.format_task(task))
    if not shown:
        print("no tasks")


def _stats(tasks, today):
    numbers = ops.stats(tasks, today)
    for key in ("total", "open", "done", "overdue"):
        print(f"{key}: {numbers[key]}")
    print(f"next due: {numbers['next_due'] or 'none'}")


def _run(args):
    tasks = load_tasks(args.file)
    if args.command == "list":
        _list(tasks, args)
    elif args.command == "stats":
        _stats(tasks, args.today)
    else:
        if args.command == "add":
            line = f"added {ops.add_task(tasks, args.title, priority=args.priority, due=args.due)['id']}"
        elif args.command == "done":
            line = f"done {ops.complete_task(tasks, args.id)['id']}"
        else:
            line = f"removed {ops.remove_task(tasks, args.id)['id']}"
        save_tasks(args.file, tasks)
        print(line)


def main(argv):
    """Run the command in `argv` ([file, command, ...]): 0, or 1 after an `error: ` line."""
    args = _parser().parse_args(argv)
    try:
        _run(args)
    except TodoError as error:
        print(f"error: {error}")
        return 1
    return 0
