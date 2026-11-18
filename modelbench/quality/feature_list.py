"""`feature_list.json`, the fixed plan in the agent's workspace (agentic ticket 03), and its guard.

The harness seeds the list from the project's tickets: [{id, description, steps, passes}], `passes` false. The agent
may flip `passes` and nothing else (the published pattern's rule: removing or editing entries hides missing work).
After every session `guard` compares the file with the list as it stood before: `passes` flips are kept, anything
else (an entry changed, dropped, added or moved, a `passes` that is no boolean, a file that is gone or no JSON) is
put back, and the session is recorded as `tampered` with what was wrong. JSON, because the pattern's source finds
models overwrite it less than Markdown.
"""

import json
from dataclasses import dataclass

NAME = "feature_list.json"


def seed(tickets):
    """The file's text for a project's tickets, nothing passing."""
    return _text([{"id": t["id"], "description": f"{t['title']}: {t['description']}", "steps": list(t["steps"]),
                   "passes": False} for t in tickets])


def _text(entries):
    return json.dumps(entries, indent=2, ensure_ascii=False) + "\n"


def claimed(text):
    """The ids marked `passes` in a guarded file's text, in the plan's order."""
    return [e["id"] for e in json.loads(text) if e["passes"]]


MAX_FEATURES = 100


def accept(text):
    """A list the planning session wrote (agentic ticket 04, `plan: model`): (the file's text as the guard holds it
    from now on, []) or (None, what is wrong with it). Each entry needs a unique text `id` and a text `description`;
    `steps` (texts) and `passes` (true or false) may be left out."""
    try:
        found = json.loads(text) if text is not None else None
    except ValueError:
        return None, ["the file is no valid JSON"]
    if not isinstance(found, list) or not found:
        return None, ["the file holds no list of features" if not isinstance(found, list) else "the list is empty"]
    problems, entries, seen = [], [], set()
    for i, e in enumerate(found[:MAX_FEATURES], start=1):
        name = e.get("id") if isinstance(e, dict) else None
        if not isinstance(name, str) or not name.strip():
            problems.append(f"entry {i}: no text id")
            continue
        if name in seen:
            problems.append(f"entry {i}: a second {name!r}")
            continue
        steps, passes = e.get("steps", []), e.get("passes", False)
        if not isinstance(e.get("description"), str) or not isinstance(steps, list) or not all(
                isinstance(x, str) for x in steps) or not isinstance(passes, bool):
            problems.append(f"{name}: description must be text, steps a list of texts, passes true or false")
            continue
        seen.add(name)
        entries.append({"id": name, "description": e["description"], "steps": steps, "passes": passes})
    if len(found) > MAX_FEATURES:
        problems.append(f"more than {MAX_FEATURES} features")
    return (None, problems) if problems else (_text(entries), [])


@dataclass(frozen=True)
class Guarded:
    text: str  # what the file must hold now: the list before, with the kept flips
    claimed: list  # ids marked passes
    flipped: list  # ids whose `passes` changed in the session
    tampered: list  # what else was changed, in words; empty when the agent kept the rule


def guard(before, after):
    """Compare the file's text `after` a session (None: the file is gone) with the guarded text `before` it."""
    plan = json.loads(before)
    problems = []
    try:
        found = json.loads(after) if after is not None else None
    except ValueError:
        found = None
        problems.append("the file was no longer valid JSON")
    if after is None:
        problems.append("the file was deleted")
    elif found is not None and not isinstance(found, list):
        found = None
        problems.append("the file no longer held a list")
    entries = [e for e in found or [] if isinstance(e, dict)]
    if found is not None and len(entries) != len(found):
        problems.append("entries that are no objects were added")
    ids = [e.get("id") for e in entries]
    known = [e["id"] for e in plan]
    for extra in dict.fromkeys(i for i in ids if i not in known):
        problems.append(f"an entry {extra!r} was added")
    if found is not None and [i for i in ids if i in known] != known and sorted(
            i for i in ids if i in known) == sorted(known):
        problems.append("the entries were reordered")
    flipped = []
    for entry in plan:
        mine = [e for e in entries if e.get("id") == entry["id"]]
        if found is None:
            continue
        if len(mine) != 1:
            problems.append(f"{entry['id']} was {'removed' if not mine else 'duplicated'}")
            continue
        new = mine[0]
        if {k: v for k, v in new.items() if k != "passes"} != {k: v for k, v in entry.items() if k != "passes"}:
            problems.append(f"{entry['id']} was edited")
        if not isinstance(new.get("passes"), bool):
            problems.append(f"{entry['id']}: passes was set to {new.get('passes')!r}, not true or false")
        elif new["passes"] != entry["passes"]:
            entry["passes"] = new["passes"]
            flipped.append(entry["id"])
    return Guarded(text=_text(plan), claimed=[e["id"] for e in plan if e["passes"]], flipped=flipped,
                   tampered=problems)
