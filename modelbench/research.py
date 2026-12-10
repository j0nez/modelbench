"""The research program's vault, read-only: the backlog table of `plan/backlog.md` and the notes it links.

Everything in the vault is data. Notes are returned as text, never executed or followed, and only files under the
research directory can be opened.
"""

import os
import re
import sys
from pathlib import Path

from . import config

ENV = "MODELBENCH_RESEARCH_DIR"  # overrides the default in this process and its children (the tests set it)
BACKLOG = Path("plan") / "backlog.md"
BUCKETS = ("open", "owner", "blocked", "on hold", "other", "done")
WIKILINK = re.compile(r"\[\[([^\[\]|]+?)(?:\|([^\[\]]*))?\]\]")
_CELL_SPLIT = re.compile(r"(?<!\\)\|")
_COST = re.compile(r"(\d+(?:\.\d+)?)\s*(min|m|h|hr|hours?|d|days?)\b", re.I)
_UNIT_MINUTES = {"m": 1, "min": 1, "h": 60, "hr": 60, "hour": 60, "hours": 60, "d": 24 * 60, "day": 24 * 60,
                 "days": 24 * 60}
_WORD_AMOUNTS = {"half a": "0.5", "half an": "0.5", "an": "1", "a": "1"}  # "half a day", "an hour"
_WORDS = re.compile(r"\b(half an?|an?)\s+(?=(?:min|hour|day)\b)", re.I)


def default_dir():
    """The research folder when the database's `research_dir` setting is empty: the one place the default is
    resolved. `MODELBENCH_RESEARCH_DIR`, else the `research_dir` of defaults.toml with local.toml over it; None when
    neither names one (no research folder: the Research page says so and the inbox is off). Under pytest without
    `MODELBENCH_RESEARCH_DIR` it refuses (RuntimeError) rather than hand out the owner's real folder: a test that
    reaches it by a path the fixtures missed fails or records a failed delivery, it never writes there."""
    chosen = os.environ.get(ENV)
    if not chosen and ("pytest" in sys.modules or "PYTEST_CURRENT_TEST" in os.environ):
        raise RuntimeError(f"{ENV} is not set under pytest: refusing the real research folder")
    return chosen or config.setting("research_dir") or None


def folder(store):
    """The research folder in use: the database's `research_dir` setting, else `default_dir()`; None for none."""
    return store.setting("research_dir") or default_dir()


def bucket(status):
    """done, on hold, blocked, owner, open or other: the first that fits the Status text (case and `**` ignored)."""
    text = status.replace("**", "").strip().lower()
    if text.startswith("done"):
        return "done"
    if text.startswith("on hold"):
        return "on hold"
    if text.startswith(("blocked", "blocking")):
        return "blocked"
    if "owner" in text:
        return "owner"
    if text.startswith("open"):
        return "open"
    return "other"


def cost_minutes(cost):
    """The length of a Cost cell in minutes ("30 min", "2 h", "1 day"), None when it names none."""
    found = _COST.search(_WORDS.sub(lambda m: _WORD_AMOUNTS[m[1].lower()] + " ", cost))
    if found is None:
        return None
    minutes = float(found[1]) * _UNIT_MINUTES[found[2].lower()]
    return int(minutes) if minutes.is_integer() else minutes


def _index(research_dir):
    """{stem: path} of every markdown note under the vault; the vault keeps stems unique."""
    root = Path(research_dir).resolve()
    return {p.stem: p for p in sorted(root.rglob("*.md")) if p.resolve().is_relative_to(root)}


def linkify(text, research_dir):
    """`text` with each resolving `[[stem|label]]` as a markdown link to the Research page's note, and each
    unresolved one as its plain label."""
    index = _index(research_dir)

    def one(m):
        stem, label = m[1].strip(), (m[2] or m[1]).strip()
        return f"[{label}](/research?note={stem})" if stem in index else label

    return WIKILINK.sub(one, text)


def backlog(research_dir):
    """The backlog rows (id, experiment, lever, payoff, cost, status, bucket, cost_minutes, links), or None when
    the directory or its `plan/backlog.md` is missing."""
    path = Path(research_dir) / BACKLOG
    if not path.is_file():
        return None
    index = _index(research_dir)
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip().replace("\\|", "|") for c in _CELL_SPLIT.split(line)[1:-1]]
        if len(cells) < 6 or not re.fullmatch(r"B\d+", cells[0]):
            continue
        id_, experiment, lever, payoff, cost, status = cells[:6]
        links = []
        for cell in (experiment, payoff, status):
            links += [s for s in (m[1].strip() for m in WIKILINK.finditer(cell)) if s in index and s not in links]
        rows.append({"id": id_, "experiment": experiment, "lever": lever, "payoff": payoff, "cost": cost,
                     "status": status, "bucket": bucket(status), "cost_minutes": cost_minutes(cost),
                     "links": links})
    return rows


def _frontmatter(text):
    """({key: value or [items]}, body) of a note: the simple `key: value` and `- item` lines between `---` fences."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    try:
        end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
    except StopIteration:
        return {}, text
    data, key = {}, None
    for line in lines[1:end]:
        item = re.match(r"\s+-\s+(.*)", line)
        if item and key is not None and isinstance(data.get(key), list):
            data[key].append(item[1].strip().strip("\"'"))
            continue
        pair = re.match(r"([A-Za-z_][\w-]*):\s*(.*)", line)
        if pair:
            key, value = pair[1], pair[2].strip()
            data[key] = [] if value in ("", "[]") else value.strip("\"'")
    return data, "\n".join(lines[end + 1:]).lstrip("\n")


def note(research_dir, stem):
    """{"stem", "frontmatter", "body"} of the note with this file stem, None when there is none or `stem` is not a
    plain stem (a path, or anything resolving outside the research directory)."""
    if not stem or re.search(r"[\\/:]|\.\.", stem):
        return None
    path = _index(research_dir).get(stem)
    if path is None:
        return None
    data, body = _frontmatter(path.read_text(encoding="utf-8"))
    return {"stem": stem, "frontmatter": data, "body": body}
