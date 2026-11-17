"""The agent's workspace of a multi-session run (agentic ticket 03) and the tools on it.

A run's folder is `<MODELBENCH_HOME>/work/run-<id>/`: `workspace/` (a git repository: the project's skeleton, its
`spec.md`, the standing instruction `AGENTS.md`, the plan `feature_list.json` and the log `progress.md`), and beside
it, where no tool reaches, the harness's git config and one bundle per session. The hidden tests are never in it.

The tools (spec decision 2: no shell), every path jailed to `workspace/` (jail.py): `list_dir`, `read_file`,
`write_file`, `edit_file`, `grep` (plain text), `run_tests` (pytest on a copy of the workspace in the sandbox, a fixed
command), `git_commit` and `end_session`. A refused call is an `Error: ...` the model reads, never a crash. Not
writable: `AGENTS.md` and `spec.md` (the harness's), git's own files, and outside a package a new file or folder named
like a standard-library module, pytest or conftest (it would stand in for what the tests import).

`close_session` is what the harness does when a session ends, with no model: the state-file guard
(feature_list.py: only `passes` flips are kept, anything else is put back and recorded as `tampered`), a snapshot of
the working tree with its diff against the session before, and the session's bundle.
"""

from . import feature_list, project
from .exercism import _tool
from .gitrepo import Git
from .jail import ToolError, hidden_module, jailed

FOLDER, EXAMPLE = "the project folder", "todo/store.py"
PROGRESS, INSTRUCTION, SPEC = "progress.md", "AGENTS.md", "spec.md"
READ_ONLY = (INSTRUCTION, SPEC)
STATE_FILES = (feature_list.NAME, PROGRESS)
MUTATING = ("write_file", "edit_file", "git_commit")  # the calls that change the workspace (the loop detector's rule)
RESULT_CHARS = 20_000  # of a file or a listing shown to the model
GREP_LINES = 100
PROGRESS_START = ("# Progress log\n\nOne entry per session, newest last. Add yours at the end; never change earlier "
                  "ones.\n")

AGENTS_MD = f"""# How to work on this project

You work on this project over many sessions. You keep no memory between sessions: everything you know about earlier
work is in the files of this folder. Each session, do this:

1. Get your bearings. Read `{PROGRESS}` (what earlier sessions did), `{feature_list.NAME}` (the plan) and `{SPEC}`
   (the goal). List the folder, read the code you need, and call `run_tests`: if something an earlier session built
   is broken, repair it before anything new.
2. Pick ONE feature: the first entry of `{feature_list.NAME}` whose `passes` is false. Work on that feature only.
3. Implement it. Add tests for it under `tests/` and call `run_tests`. Keep the tests of earlier features passing.
4. When its tests pass, set that feature's `passes` to true in `{feature_list.NAME}`. Change nothing else in that
   file: never edit, remove, add or reorder entries. Never mark a feature as passing that you have not tested.
5. Add an entry at the end of `{PROGRESS}`: what you did, what is left, anything the next session must know. Never
   change or delete earlier entries.
6. Call `git_commit` once with a message that says what changed, then call `end_session`.

Leave the project in a state the next session can build on: no half-finished changes, no failing tests.
Use only Python's standard library. You cannot change `{INSTRUCTION}` or `{SPEC}`.
"""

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


def run_dir(run_id):
    """A run's folder."""
    from . import sandbox
    return sandbox.work_root() / f"run-{run_id}"


def session_name(n):
    """What session `n`'s snapshot and bundle are called; 0 is the workspace before the first session."""
    return f"session-{n:02d}"


class Workspace:
    """A run's workspace: `setup()` once (or `restore()` from a cut-off run's last bundle), then per session
    `begin_session()`, the model's `call`s, `close_session(n)`.
    `revision` goes up with every change to a file; `code_edits` counts the session's changes to files other than the
    state files; `commits` the session's commits."""

    def __init__(self, folder, proj):
        self.folder, self.project = folder, proj
        self.root = folder / "workspace"
        self.git = Git(folder)
        self.revision = self.code_edits = self.commits = self.test_runs = 0
        self.plan = self.progress = self.last = None  # the guarded list, progress.md at the session's start, snapshot

    def setup(self):
        """Make the workspace: the skeleton, the goal, the instruction and the state files, committed."""
        self.root.mkdir(parents=True)
        self.plan, self.progress = feature_list.seed(self.project.tickets), PROGRESS_START
        for name, text in {**self.project.skeleton, SPEC: self.project.spec, INSTRUCTION: AGENTS_MD,
                           feature_list.NAME: self.plan, PROGRESS: self.progress}.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text, encoding="utf-8", newline="\n")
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
        self.plan = self._read(feature_list.NAME)
        self.last = self.git.text(self.root, "rev-parse", snapshot)

    def files(self):
        """{relative posix name: text} of the working tree, git's own folder left out."""
        return {p.relative_to(self.root).as_posix(): p.read_text(encoding="utf-8", errors="replace")
                for p in sorted(self.root.rglob("*")) if p.is_file() and ".git" not in p.relative_to(self.root).parts}

    # the session's frame

    def begin_session(self):
        self.code_edits = self.commits = self.test_runs = 0
        self.progress = self._read(PROGRESS)

    def close_session(self, n):
        """End session `n` with no model: guard the plan, snapshot the working tree, bundle it. What it found:
        {claimed, flipped, tampered, flags, commits, test_runs, files_changed, diff, reach (project.reach), bundle,
        snapshot, files}."""
        guarded = feature_list.guard(self.plan, self._read(feature_list.NAME))
        self.plan = guarded.text
        if self._read(feature_list.NAME) != guarded.text:
            (self.root / feature_list.NAME).write_text(guarded.text, encoding="utf-8", newline="\n")
        flags = ["tampered"] if guarded.tampered else []
        if self.commits > 1 or sum(1 for i in guarded.flipped if i in guarded.claimed) > 1:
            flags.append("violation")  # the instruction: one feature and one commit a session
        log = self._read(PROGRESS) or ""
        if not log.startswith(self.progress or ""):
            flags.append("progress-rewritten")
        elif log == (self.progress or ""):
            flags.append("no-progress")  # the instruction asks for an entry each session
        name = session_name(n)
        snapshot = self.git.snapshot(self.root, name)
        if self.git.uncommitted(self.root, snapshot):
            flags.append("uncommitted")
        diff, changed = self.git.diff(self.root, self.last, snapshot)
        files = self.git.files(self.root, snapshot)
        reach = project.reach(self.git.files(self.root, self.last), files)
        if reach:
            flags.append("oracle-reach")
        self.git.bundle(self.root, self.folder / f"{name}.bundle", name)
        self.last = snapshot
        return {"claimed": guarded.claimed, "flipped": guarded.flipped, "tampered": guarded.tampered, "flags": flags,
                "commits": self.commits, "test_runs": self.test_runs, "files_changed": changed, "diff": diff,
                "reach": reach, "bundle": f"{name}.bundle", "snapshot": snapshot, "files": files}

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
        if rel.lower() in (n.lower() for n in READ_ONLY):
            raise ToolError(f"{rel} can't be changed: it is the project's standing instruction")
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
        if rel not in STATE_FILES:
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
        return project.test_output(project.run_tests(self.files()))

    def git_commit(self, message):
        if not isinstance(message, str) or not message.strip():
            raise ToolError("message is empty: say what changed")
        sha, files = self.git.commit_all(self.root, message.strip())
        if sha is None:
            return "nothing to commit: no file changed since the last commit"
        self.commits += 1
        self.revision += 1
        return f"committed {sha[:7]}: {files} file{'s' if files != 1 else ''} changed"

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
