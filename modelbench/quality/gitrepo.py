"""git for the multi-session harness (agentic ticket 03): the agent's workspace is a repository, `git_commit` is one of
its tools, and after every session the harness keeps the whole working tree as a snapshot commit and a bundle file,
so `rescore` reads a session's files back with no model and no workspace.

git runs with a config of the harness's own (`gitconfig` in the run's folder: the owner's global and system config,
their hooks, aliases and credentials stay out; no CRLF conversion, so a file comes back byte for byte) and a scrubbed
environment. The agent's tools can't write git's own files (jail.py), so nothing in the workspace configures git.

A snapshot is built through a temporary index, so it leaves the agent's own index and HEAD alone: it holds every file
of the working tree that `.gitignore` (the skeleton's) doesn't leave out, committed or not, with HEAD as its parent,
under `refs/snapshots/<name>`.
"""

import io
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
CONFIG = ("[user]\n\tname = modelbench agent\n\temail = agent@modelbench.invalid\n"
          "[core]\n\tautocrlf = false\n\tsafecrlf = false\n\tfsmonitor = false\n\thooksPath = {hooks}\n"
          "\tquotePath = false\n\tlongpaths = true\n"
          "[safe]\n\tdirectory = *\n[init]\n\tdefaultBranch = main\n[commit]\n\tgpgsign = false\n"
          "[gc]\n\tauto = 0\n[advice]\n\tdetachedHead = false\n")
TIMEOUT_S = 120
DIFF_CHARS = 200_000  # of a session's diff kept


class GitError(RuntimeError):
    """git is missing or a git command failed."""


def executable():
    exe = shutil.which("git")
    if not exe:
        raise GitError("git was not found on PATH: the multi-session suite keeps the agent's workspace in git")
    return exe


class Git:
    """git with the harness's own config, kept in `home` (a folder the agent's tools can't reach)."""

    def __init__(self, home):
        self.home = Path(home)
        self.home.mkdir(parents=True, exist_ok=True)
        self.config = self.home / "gitconfig"
        if not self.config.exists():
            # hooks come from a folder of the harness's that stays empty, never from the workspace
            hooks = (self.home / "no-hooks").as_posix()
            self.config.write_text(CONFIG.format(hooks=hooks), encoding="utf-8", newline="\n")
        self.exe = executable()

    def environment(self, **extra):
        root = os.environ.get("SYSTEMROOT", r"C:\Windows")
        return {"SYSTEMROOT": root, "WINDIR": root, "PATH": os.pathsep.join([str(Path(self.exe).parent),
                                                                              str(Path(root) / "System32")]),
                "HOME": str(self.home), "USERPROFILE": str(self.home), "TEMP": str(self.home), "TMP": str(self.home),
                "GIT_CONFIG_GLOBAL": str(self.config), "GIT_CONFIG_NOSYSTEM": "1", "GIT_TERMINAL_PROMPT": "0",
                "GIT_OPTIONAL_LOCKS": "0", "LC_ALL": "C", **extra}

    def run(self, cwd, *args, check=True, env=None):
        """One git command in `cwd`: (exit code, stdout bytes). GitError when it fails and `check` is set."""
        try:
            done = subprocess.run([self.exe, *args], cwd=cwd, env=self.environment(**(env or {})),
                                  capture_output=True, stdin=subprocess.DEVNULL, timeout=TIMEOUT_S,
                                  creationflags=NO_WINDOW)
        except subprocess.TimeoutExpired as exc:
            raise GitError(f"git {args[0]} did not finish in {TIMEOUT_S} s") from exc
        if check and done.returncode != 0:
            raise GitError(f"git {' '.join(args[:2])} failed: "
                           f"{done.stderr.decode('utf-8', 'replace').strip() or done.returncode}")
        return done.returncode, done.stdout

    def text(self, cwd, *args, **kwargs):
        return self.run(cwd, *args, **kwargs)[1].decode("utf-8", "replace").strip()

    def init(self, root):
        self.run(root, "init", "-q", "-b", "main")

    def commit_all(self, root, message):
        """Commit every change of the working tree: (the commit's sha, how many files it changed), or (None, 0) when
        nothing changed since the last commit."""
        self.run(root, "add", "-A")
        if self.run(root, "diff", "--cached", "--quiet", check=False)[0] == 0:
            return None, 0
        names = self.text(root, "diff", "--cached", "--name-only").splitlines()
        self.run(root, "commit", "-q", "--no-verify", "-m", message)
        return self.text(root, "rev-parse", "HEAD"), len(names)

    def snapshot(self, root, name):
        """The working tree as it is, as a commit under refs/snapshots/<name>: its sha."""
        index = self.home / "snapshot.index"
        index.unlink(missing_ok=True)
        env = {"GIT_INDEX_FILE": str(index)}
        try:
            self.run(root, "add", "-A", env=env)
            tree = self.text(root, "write-tree", env=env)
        finally:
            index.unlink(missing_ok=True)
        sha = self.text(root, "commit-tree", tree, "-p", "HEAD", "-m", f"snapshot {name}")
        self.run(root, "update-ref", f"refs/snapshots/{name}", sha)
        return sha

    def uncommitted(self, root, snapshot):
        """Whether the snapshot holds changes the agent's last commit doesn't."""
        return self.run(root, "diff", "--quiet", "HEAD", snapshot, check=False)[0] != 0

    def bundle(self, root, path, name):
        """Write snapshot `name` with all its history to the bundle file `path`."""
        self.run(root, "bundle", "create", "-q", str(path), f"refs/snapshots/{name}")

    def files(self, root, rev):
        """{relative posix name: text} of the tree at `rev`."""
        archive = self.run(root, "archive", "--format=tar", rev)[1]
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            return {m.name: tar.extractfile(m).read().decode("utf-8", "replace") for m in tar.getmembers()
                    if m.isfile()}

    def diff(self, root, a, b):
        """The unified diff from `a` to `b` (its first DIFF_CHARS) and the files it changes."""
        text = self.run(root, "diff", "--no-color", a, b)[1].decode("utf-8", "replace")
        if len(text) > DIFF_CHARS:
            text = text[:DIFF_CHARS] + f"\n... [{len(text) - DIFF_CHARS:,} more characters not kept]\n"
        return text, self.text(root, "diff", "--name-only", a, b).splitlines()

    def bundle_files(self, path, name):
        """{name: text} of snapshot `name` in the bundle file `path`: the session's workspace, with no workspace."""
        with tempfile.TemporaryDirectory(dir=self.home, prefix="unbundle-") as tmp:
            self.run(self.home, "clone", "-q", "--mirror", str(path), tmp)
            return self.files(tmp, f"refs/snapshots/{name}")
