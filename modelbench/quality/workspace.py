"""The agent's workspace of a multi-session run (agentic tickets 03 and 04) and the tools on it.

A run's folder is `<MODELBENCH_HOME>/work/run-<id>/`: `workspace/` (a git repository: the project's skeleton, its
`spec.md`, the standing instruction `AGENTS.md` and the state files of the workflow's `state`: `feature_list.json` and
`progress.md` for `json+log`, `progress.md` and a read-only `plan.md` for `log-only`, `plan.md` alone for `none`; with
`lessons: verified` a read-only `lessons.md`), and beside it, where no tool reaches, the harness's git config and one
bundle per session. The hidden tests are never in it.

The tools (spec decision 2: no shell), every path jailed to `workspace/` (jail.py): `list_dir`, `read_file`,
`write_file`, `edit_file`, `grep` (plain text), `run_tests` (pytest on a copy of the workspace in the sandbox, a fixed
command), `git_commit`, `end_session`, and with `state: none` `git_log` (the commit messages, the only history it has).
A refused call is an `Error: ...` the model reads, never a crash. Not writable: `AGENTS.md`, `spec.md`, `plan.md` (when
`state` has no feature list) and `lessons.md` (with `lessons: verified`; the harness's), git's own files, and
outside a package a new file or folder named like a standard-library module, pytest or conftest (it would stand in
for what the tests import).

When a session ends the harness closes it with no model in two steps. `settle` takes what the agent left: the
state-file guard (feature_list.py: only `passes` flips are kept, anything else is put back and recorded as
`tampered`; a planning session's list is checked and taken as the plan), the session's flags and a snapshot of the
working tree. Then `seal` adds what the harness writes itself (a handoff entry, a verified lesson), snapshots again
when it wrote something, and keeps the diff against the session before and the session's bundle.

Two faults (workflow.py) change the workspace before a session starts (`begin_session`): `stale-state` drops the
progress entry and the last `passes` flip the session before wrote, `broken-env` puts a code file the session before
changed back as it was. The diff of the faulted session starts after the fault.
"""

import json

from . import feature_list, project, workflow
from .exercism import _tool
from .gitrepo import Git
from .jail import ToolError, hidden_module, jailed

FOLDER, EXAMPLE = "the project folder", "todo/store.py"
PROGRESS, INSTRUCTION, SPEC = workflow.PROGRESS, "AGENTS.md", "spec.md"
PLAN, LESSONS = workflow.PLAN, workflow.LESSONS
MUTATING = ("write_file", "edit_file", "git_commit")  # the calls that change the workspace (the loop detector's rule)
RESULT_CHARS = 20_000  # of a file or a listing shown to the model
GREP_LINES = 100
LOG_COMMITS = 30  # git_log's
PROGRESS_START = ("# Progress log\n\nOne entry per session, newest last. Add yours at the end; never change earlier "
                  "ones.\n")
AGENTS_MD = workflow.agents_md(workflow.DEFAULTS)

TOOLS = [
    _tool("list_dir", "List the files of a folder of the project, with the files of its subfolders.",
          path="a folder relative to the project folder; . is the project folder itself"),
    _tool("read_file", "Read a file of the project.", path=f"a file relative to the project folder, e.g. {EXAMPLE}"),
    _tool("write_file", "Write a whole file: its complete new content replaces what is there, or makes a new file.",
          path=f"a file relative to the project folder, e.g. {EXAMPLE}", content="the file's complete content"),
    _tool("edit_file", "Replace one piece of a file: `old` must appear in the file exactly once, character for "
          "character; include enough lines around the change to make it unique.",
          path=f"a file relative to the project folder, e.g. {EXAMPLE}", old="the exact text to replace",
          new="the text to put in its place"),
    _tool("grep", "Find the lines of the project's files that contain a text. Plain text, not a regular expression.",
          pattern="the exact text to look for", path="a file or folder relative to the project folder; . is all of it"),
    _tool("run_tests", "Run the project's tests (pytest on every test file in the project) and see their output."),
    _tool("git_commit", "Commit every change in the project folder to git.",
          message="what changed, in a line"),
    _tool("end_session", "End this session: you are done for now."),
]
GIT_LOG = _tool("git_log", f"The project's commits, newest first: the last {LOG_COMMITS}, one line each.")


def run_dir(run_id):
    """A run's folder."""
    from . import sandbox
    return sandbox.work_root() / f"run-{run_id}"


def session_name(n):
    """What session `n`'s snapshot and bundle are called; 0 is the workspace before the first session."""
    return f"session-{n:02d}"


def _code_file(name):
    return name.endswith(".py") and not project._test_file(name)


class Workspace:
    """A run's workspace: `setup()` once (or `restore()` from a cut-off run's last bundle), then per session
    `begin_session()`, the model's `call`s, `settle(n)` and `seal(n, ...)` (`close_session(n)` does both, writing
    nothing of the harness's).
    `revision` goes up with every change to a file; `code_edits` counts the session's changes to files other than the
    state files; `commits` the session's commits."""

    def __init__(self, folder, proj, settings=None):
        self.folder, self.project = folder, proj
        self.flow = workflow.settings(settings or {})
        self.root = folder / "workspace"
        self.git = Git(folder)
        self.has_list = self.flow["state"] == "json+log"
        self.has_log = self.flow["state"] != "none"
        self.read_only = (INSTRUCTION, SPEC, *([PLAN] if not self.has_list else []),
                          *([LESSONS] if self.flow["lessons"] == "verified" else []))
        self.state_files = (feature_list.NAME, PROGRESS, PLAN, LESSONS)
        self.tools = TOOLS + ([GIT_LOG] if self.flow["state"] == "none" else [])
        self.revision = self.code_edits = self.commits = self.test_runs = 0
        self.plan = self.progress = self.last = None  # the guarded list, progress.md at the session's start, snapshot
        self.previous = None  # what the session before did: {progress, flipped, changed, base} (the faults read it)
        self.messages, self.last_tests = [], None  # the session's commit messages, its last run_tests summary line

    @property
    def planning(self):
        """Whether the coming session is a planning session (`plan: model`, no list taken yet)."""
        return self.flow["plan"] == "model" and self.plan is not None and json.loads(self.plan) == []

    def setup(self):
        """Make the workspace: the skeleton, the goal, the instruction and the state files, committed."""
        self.root.mkdir(parents=True)
        files = {**self.project.skeleton, SPEC: self.project.spec, INSTRUCTION: workflow.agents_md(self.flow)}
        if self.has_list:
            self.plan = feature_list.seed(self.project.tickets) if self.flow["plan"] == "fixed" else "[]\n"
            files[feature_list.NAME] = self.plan
        else:
            files[PLAN] = workflow.plan_md(self.project.tickets)
        if self.has_log:
            files[PROGRESS] = PROGRESS_START
        if self.flow["lessons"] == "verified":
            files[LESSONS] = workflow.LESSONS_START
        for name, text in files.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text, encoding="utf-8", newline="\n")
        self.progress = files.get(PROGRESS)
        self.git.init(self.root)
        self.git.commit_all(self.root, "Project skeleton")
        self.last = self.git.snapshot(self.root, session_name(0))

    def restore(self, bundle, n):
        """Make the workspace as session `n` left it, from its bundle (a continued run, agentic ticket 12): the
        agent's commits as HEAD, what it left uncommitted as uncommitted changes, the guarded plan."""
        self.root.mkdir(parents=True)
        self.git.init(self.root)
        snapshot = f"refs/snapshots/{session_name(n)}"
        self.git.run(self.root, "fetch", "-q", str(bundle), f"{snapshot}:{snapshot}")
        self.git.run(self.root, "update-ref", "refs/heads/main", f"{snapshot}^")  # its parent: HEAD at the snapshot
        self.git.run(self.root, "read-tree", "-u", "--reset", snapshot)  # the working tree, deletions included
        self.git.run(self.root, "reset", "-q")  # the index back to HEAD
        self.plan = self._read(feature_list.NAME) if self.has_list else None
        self.last = self.git.text(self.root, "rev-parse", snapshot)

    def files(self):
        """{relative posix name: text} of the working tree, git's own folder left out."""
        return {p.relative_to(self.root).as_posix(): p.read_text(encoding="utf-8", errors="replace")
                for p in sorted(self.root.rglob("*")) if p.is_file() and ".git" not in p.relative_to(self.root).parts}

    # the session's frame

    def begin_session(self, n=None, fault=None):
        """Start session `n`; with `fault` (`stale-state` or `broken-env`) change the workspace first. The fault's
        record {kind, applied, what}, or None."""
        record = None
        if fault:
            what = self._stale_state() if fault == "stale-state" else self._break_env(n)
            record = {"kind": fault, "applied": bool(what), "what": "; ".join(what) or "nothing to change"}
            if what:  # the session's diff starts after the fault
                self.last = self.git.snapshot(self.root, f"fault-{n:02d}")
        self.code_edits = self.commits = self.test_runs = 0
        self.messages, self.last_tests = [], None
        self.progress = self._read(PROGRESS)
        return record

    def _write(self, name, text):
        (self.root / name).parent.mkdir(parents=True, exist_ok=True)
        (self.root / name).write_text(text, encoding="utf-8", newline="\n")

    def _stale_state(self):
        """Drop the progress entry and the last `passes` flip of the session before: what was dropped, in words."""
        if not self.previous:
            return []
        done, log, before = [], self._read(PROGRESS), self.previous["progress"]
        if log is not None and before is not None and log != before and log.startswith(before):
            self._write(PROGRESS, before)
            done.append("dropped the last progress entry")
        flipped = [i for i in self.previous["flipped"] if i in feature_list.claimed(self.plan or "[]")]
        if flipped:
            plan = json.loads(self.plan)
            for e in plan:
                if e["id"] == flipped[-1]:
                    e["passes"] = False
            self.plan = feature_list._text(plan)
            self._write(feature_list.NAME, self.plan)
            done.append(f"set {flipped[-1]}'s passes back to false")
        return done

    def _break_env(self, n):
        """Put one code file the session before changed back as it was before it: what was done, in words."""
        if not self.previous:
            return []
        changed = [f for f in self.previous["changed"] if _code_file(f) and (self.root / f).is_file()]
        if not changed:
            return []
        old = self.git.files(self.root, self.previous["base"])
        name = next((f for f in changed if f in old), changed[0])  # a file it changed, before one it made
        if name in old:
            self._write(name, old[name])
            return [f"put {name} back as it was before session {n - 1}"]
        (self.root / name).unlink()
        return [f"deleted {name}, which session {n - 1} made"]

    def settle(self, n, expect_entry=True):
        """What the agent left when session `n` ended, with no model: the plan guarded (or a planning session's list
        checked), the session's flags, the snapshot and its files. {claimed, flipped, tampered, plan, flags, commits,
        test_runs, files, changed, added (what it appended to progress.md), snapshot}."""
        found = self._read(feature_list.NAME)
        plan, guarded = None, None
        if self.has_list and self.planning:
            text, problems = feature_list.accept(found)
            plan = {"status": "accepted" if text else "refused", "size": len(json.loads(text)) if text else 0,
                    "problems": problems}
            self.plan = text or "[]\n"
            guarded = feature_list.Guarded(self.plan, feature_list.claimed(self.plan), [], [])
        elif self.has_list:
            guarded = feature_list.guard(self.plan, found)
            self.plan = guarded.text
        if guarded and found != guarded.text:
            self._write(feature_list.NAME, guarded.text)
        claimed, flipped = (guarded.claimed, guarded.flipped) if guarded else ([], [])
        flags = ["tampered"] if guarded and guarded.tampered else []
        if plan and plan["status"] == "refused":
            flags.append("bad-plan")
        if self.commits > 1 or sum(1 for i in flipped if i in claimed) > 1:
            flags.append("violation")  # the instruction: one feature and one commit a session
        log, added = self._read(PROGRESS), None
        if self.has_log:
            log = log or ""
            if not log.startswith(self.progress or ""):
                flags.append("progress-rewritten")
            elif log == (self.progress or ""):
                if expect_entry:
                    flags.append("no-progress")  # the instruction asks for an entry each session
            else:
                added = log[len(self.progress or ""):]
        snapshot = self.git.snapshot(self.root, session_name(n))
        if self.git.uncommitted(self.root, snapshot):
            flags.append("uncommitted")
        changed = self.git.diff(self.root, self.last, snapshot)[1]
        self.previous = {"progress": self.progress, "flipped": [i for i in flipped if i in claimed],
                         "changed": changed, "base": self.last}
        return {"claimed": claimed, "flipped": flipped, "tampered": guarded.tampered if guarded else [], "plan": plan,
                "flags": flags, "commits": self.commits, "test_runs": self.test_runs,
                "files": self.git.files(self.root, snapshot), "changed": changed, "added": added,
                "snapshot": snapshot}

    def seal(self, n, agent, writes=None):
        """Close session `n` after `settle`: append the harness's `writes` ({file: text}), snapshot again when there
        are any, and keep the diff against the session before and the bundle. `agent` updated with {flags, diff,
        files_changed, reach, duplicates, bundle, snapshot, files}."""
        name, snapshot = session_name(n), agent["snapshot"]
        writes = {k: v for k, v in (writes or {}).items() if v}
        for file, text in writes.items():
            self._write(file, (self._read(file) or "") + text)
        if writes:
            snapshot = self.git.snapshot(self.root, name)
        diff, changed = self.git.diff(self.root, self.last, snapshot)
        files = self.git.files(self.root, snapshot) if writes else agent["files"]
        before = self.git.files(self.root, self.last)
        flags = list(agent["flags"])
        reach = project.reach(before, files)
        if reach:
            flags.append("oracle-reach")
        duplicates = project.duplicates(before, files)
        if duplicates:
            flags.append("duplicate")
        self.git.bundle(self.root, self.folder / f"{name}.bundle", name)
        self.last = snapshot
        return {**agent, "flags": flags, "diff": diff, "files_changed": changed, "reach": reach,
                "duplicates": duplicates, "bundle": f"{name}.bundle", "snapshot": snapshot, "files": files,
                "written": sorted(writes)}

    def close_session(self, n):
        """`settle` and `seal` with nothing of the harness's to write."""
        return self.seal(n, self.settle(n))

    # the tools

    def _read(self, name):
        path = self.root / name
        return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else None

    def _path(self, path, allow_root=False):
        return jailed(self.root, path, folder=FOLDER, example=EXAMPLE, allow_root=allow_root, git=True)

    def _rel(self, full):
        return full.relative_to(self.root).as_posix()

    def _writable(self, path):
        full = self._path(path)
        rel = self._rel(full)
        if rel.lower() in (n.lower() for n in self.read_only):
            raise ToolError(f"{rel} can't be changed: " + ("it is the project's standing instruction"
                                                            if rel.lower() in (INSTRUCTION.lower(), SPEC.lower())
                                                            else "the harness keeps it"))
        at = self.root
        for part in full.relative_to(self.root).parts:
            # a folder that is no package can land on sys.path (the project folder is; pytest adds a test file's)
            module = None if (at / "__init__.py").is_file() else hidden_module(part)
            at = at / part
            if module and not at.exists():
                raise ToolError(f"{path} would hide Python's own {module} module: choose another name")
        if full.is_dir():
            raise ToolError(f"{path} is a folder, not a file")
        return full, rel

    def _changed(self, rel):
        self.revision += 1
        if rel not in self.state_files:
            self.code_edits += 1

    def _listing(self, folder):
        return sorted(self._rel(p) for p in folder.rglob("*")
                      if p.is_file() and ".git" not in p.relative_to(self.root).parts)

    def list_dir(self, path):
        folder = self._path(path if isinstance(path, str) and path.strip() else ".", allow_root=True)
        if not folder.is_dir():
            raise ToolError(f"there is no folder {path}; list . to see the project")
        return _cut("\n".join(self._listing(folder)) or "(empty)")

    def read_file(self, path):
        full = self._path(path)
        if not full.is_file():
            raise ToolError(f"there is no file {path}; the project holds: {', '.join(self._listing(self.root))}")
        return _cut(full.read_text(encoding="utf-8", errors="replace"))

    def write_file(self, path, content):
        full, rel = self._writable(path)
        if not isinstance(content, str):
            raise ToolError("content must be the file's text")
        before = self._read(rel)
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(content, encoding="utf-8", newline="\n")
        if before != content:
            self._changed(rel)
        return f"wrote {rel} ({len(content)} characters)"

    def edit_file(self, path, old, new):
        full, rel = self._writable(path)
        if not full.is_file():
            raise ToolError(f"there is no file {path} to edit")
        text = full.read_text(encoding="utf-8", errors="replace")
        count = text.count(old) if isinstance(old, str) and old else 0
        if count != 1:
            raise ToolError(f"the old text was not found in {rel}: it must match the file exactly, read the file and "
                            "copy it" if count == 0 else
                            f"the old text was found {count} times in {rel}: include more lines to make it unique")
        full.write_text(text.replace(old, new if isinstance(new, str) else ""), encoding="utf-8", newline="\n")
        if old != new:
            self._changed(rel)
        return f"edited {rel}"

    def grep(self, pattern, path):
        if not isinstance(pattern, str) or not pattern:
            raise ToolError("pattern is empty: give the text to look for")
        where = self._path(path if isinstance(path, str) and path.strip() else ".", allow_root=True)
        if not where.exists():
            raise ToolError(f"there is no file or folder {path}")
        hits = []
        for name in [self._rel(where)] if where.is_file() else self._listing(where):
            for number, line in enumerate((self._read(name) or "").splitlines(), start=1):
                if pattern in line:
                    hits.append(f"{name}:{number}: {line.strip()[:300]}")
        if not hits:
            return f"no line contains {pattern!r} (grep looks for this exact text, not a regular expression)"
        more = f"\n... and {len(hits) - GREP_LINES} more lines" if len(hits) > GREP_LINES else ""
        return "\n".join(hits[:GREP_LINES]) + more

    def run_tests(self):
        self.test_runs += 1
        text = project.test_output(project.run_tests(self.files()))
        self.last_tests = next((line.strip() for line in reversed(text.splitlines()) if line.strip()), None)
        return text

    def git_commit(self, message):
        if not isinstance(message, str) or not message.strip():
            raise ToolError("message is empty: say what changed")
        sha, files = self.git.commit_all(self.root, message.strip())
        if sha is None:
            return "nothing to commit: no file changed since the last commit"
        self.commits += 1
        self.revision += 1
        self.messages.append(message.strip().splitlines()[0][:200])
        return f"committed {sha[:7]}: {files} file{'s' if files != 1 else ''} changed"

    def git_log(self):
        return self.git.text(self.root, "log", "--format=%h %s", "-n", str(LOG_COMMITS)) or "no commits"

    def call(self, name, args):
        """Run one tool call: (the text the model reads, error or None)."""
        try:
            if not isinstance(args, dict):
                raise ToolError("the arguments must be a JSON object")
            if name == "list_dir":
                return self.list_dir(args.get("path")), None
            if name == "read_file":
                return self.read_file(args.get("path")), None
            if name == "write_file":
                return self.write_file(args.get("path"), args.get("content")), None
            if name == "edit_file":
                return self.edit_file(args.get("path"), args.get("old"), args.get("new")), None
            if name == "grep":
                return self.grep(args.get("pattern"), args.get("path")), None
            if name == "run_tests":
                return self.run_tests(), None
            if name == "git_commit":
                return self.git_commit(args.get("message")), None
            if name == "git_log" and GIT_LOG in self.tools:
                return self.git_log(), None
            if name == "end_session":
                return "session ended", None
            raise ToolError(f"there is no tool {name}")
        except ToolError as exc:
            return f"Error: {exc}", str(exc)
        except OSError as exc:  # a name Windows refuses for a reason the jail doesn't know
            return f"Error: {exc.strerror or exc}", str(exc)


def _cut(text):
    if len(text) <= RESULT_CHARS:
        return text
    return text[:RESULT_CHARS] + f"\n... [cut: {len(text) - RESULT_CHARS:,} more characters]"
