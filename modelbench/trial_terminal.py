"""A trial's terminal (ticket 20): the agent (omp's TUI) runs under a Windows pseudo-terminal owned by this process, not
by a page. A page attaches with `subscribe`, gets `snapshot()` (the current screen, redrawn), then live output; closing
the page only unsubscribes. Everything the process prints goes to `<folder>/terminal.log`; input typed into the page
marks the trial intervened (`<folder>/intervened.jsonl`), resizes and terminal replies do not (Q37, Q46)."""

import json
import re
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import psutil
import pyte
from winpty import PtyProcess

from . import config

HISTORY = 2000

# What a terminal itself sends back to the program: not the owner typing. Paste markers are stripped first (the pasted
# text still counts), then these reports.
_PASTE = re.compile(r"\x1b\[20[01]~")
_REPORTS = re.compile(
    r"\x1b\[[?>]?[\d;]*c"  # device attributes reply (ESC[?1;2c)
    r"|\x1b\[\??\d+(?:;\d+)?R"  # cursor position report
    r"|\x1b\[\??\d*n"  # status report
    r"|\x1b\[[IO]"  # focus in / out
    r"|\x1b\[<[\d;]+[Mm]"  # SGR mouse
    r"|\x1b\[M[\s\S]{3}"  # legacy mouse
    r"|\x1b\[\d+;\d+;\d+M"  # urxvt mouse
)
_COLOURS = {name: i for i, name in enumerate(["black", "red", "green", "brown", "blue", "magenta", "cyan", "white"])}

_terminals: dict[str, "Terminal"] = {}


def typed_text(data):
    """What the owner typed in `data`: the input without terminal reports and paste markers ('' for pure reports)."""
    return _REPORTS.sub("", _PASTE.sub("", data))


def omp_goal_argv(omp_exe, workspace, goal, session_dir, model=None, thinking=None, max_time=None,
                  system_prompt=None):
    """omp started in goal mode on a workspace, working at once: `omp --cwd W --session-dir D --goal "G"`, with a
    brief's system prompt file as `--system-prompt` (ticket 22)."""
    argv = [str(omp_exe), "--cwd", str(workspace), "--session-dir", str(session_dir), "--goal", goal]
    for flag, value in (("--model", model), ("--thinking", thinking), ("--max-time", max_time),
                        ("--system-prompt", system_prompt)):
        if value:
            argv += [flag, str(value)]
    return argv


def omp_session_argv(omp_exe, workspace, prompt, session_dir, model=None, thinking=None, system_prompt=None,
                     tools=None):
    """omp's TUI on a workspace with a first message (no `--goal`; ticket 40 checked this form): `omp --cwd W
    --session-dir D [--model M] [--system-prompt FILE] [--tools a,b] "first message"`."""
    argv = [str(omp_exe), "--cwd", str(workspace), "--session-dir", str(session_dir)]
    for flag, value in (("--model", model), ("--thinking", thinking), ("--system-prompt", system_prompt),
                        ("--tools", ",".join(tools) if tools else None)):
        if value:
            argv += [flag, str(value)]
    return [*argv, "--no-title", prompt]


def intervened(folder):
    """[{time, text}, ...]: every input typed into the trial's terminal after the start; empty when none."""
    path = Path(folder) / "intervened.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sgr(char):
    codes = ["0"]
    if char.bold:
        codes.append("1")
    if char.italics:
        codes.append("3")
    if char.underscore:
        codes.append("4")
    if char.reverse:
        codes.append("7")
    for value, base in ((char.fg, 30), (char.bg, 40)):
        if value == "default":
            continue
        if value in _COLOURS:
            codes.append(str(base + _COLOURS[value]))
        elif re.fullmatch(r"[0-9a-fA-F]{6}", value):
            r, g, b = (int(value[i : i + 2], 16) for i in (0, 2, 4))
            codes.append(f"{base + 8};2;{r};{g};{b}")
    return "\x1b[" + ";".join(codes) + "m"


def _render_line(line, columns):
    """One screen line as text with colour escapes, trailing blanks dropped."""
    chars = [line[x] for x in range(columns)]
    while chars and chars[-1].data == " " and chars[-1].bg == "default":
        chars.pop()
    out, last = [], None
    for c in chars:
        style = (c.fg, c.bg, c.bold, c.italics, c.underscore, c.reverse)
        if style != last:
            out.append(_sgr(c))
            last = style
        out.append(c.data)
    return "".join(out) + "\x1b[0m"


class Terminal:
    def __init__(self, argv, cwd, folder, env=None, cols=120, rows=30, limits=None, log_dir=None):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._listeners = []
        self._screen = pyte.HistoryScreen(cols, rows, history=HISTORY, ratio=0.5)
        self._stream = pyte.Stream(self._screen)
        self.log_dir = Path(log_dir or folder)  # a loop keeps one terminal.log per session (ticket 28)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.log_dir / "terminal.log"
        self._log = open(self.log_path, "ab")
        self._proc = PtyProcess.spawn([str(a) for a in argv], cwd=str(cwd), env=env, dimensions=(rows, cols))
        self._reader = threading.Thread(target=self._pump, daemon=True)
        if limits is not None:  # at once, so what omp starts later is inside the job (ticket 35)
            try:
                limits.add(self._proc.pid)
            except BaseException:  # an omp outside its job must not run on: end it, free the log, say why
                self.stop()
                self._log.close()
                raise
        self._reader.start()

    def _pump(self):
        while True:
            try:
                data = self._proc.read(4096)
            except (EOFError, OSError):
                break
            if not data:
                if not self._proc.isalive():
                    break
                continue
            with self._lock:
                self._log.write(data.encode("utf-8", "replace"))
                self._log.flush()
                self._stream.feed(data)
                listeners = list(self._listeners)
            for fn in listeners:
                try:
                    fn(data)
                except Exception:  # a broken page must not stop the agent's output
                    pass
        with self._lock:
            self._log.close()

    def subscribe(self, fn):
        with self._lock:
            self._listeners.append(fn)

    def unsubscribe(self, fn):
        with self._lock:
            if fn in self._listeners:
                self._listeners.remove(fn)

    def snapshot(self):
        """Escape sequences that redraw the history and the current screen on a fresh terminal: no queries."""
        with self._lock:
            screen = self._screen
            lines = [_render_line(line, screen.columns) for line in screen.history.top]
            lines += [_render_line(screen.buffer[y], screen.columns) for y in range(screen.lines)]
            up = screen.lines - 1 - screen.cursor.y
            tail = (f"\x1b[{up}A" if up else "") + f"\x1b[{screen.cursor.x + 1}G"
            return "\x1b[0m\x1b[2J\x1b[3J\x1b[H" + "\r\n".join(lines) + tail

    def resize(self, cols, rows):
        """The page's size; the pty and the screen follow. Never counts as intervention."""
        with self._lock:
            self._screen.resize(rows, cols)
            if self.alive:
                self._proc.setwinsize(rows, cols)

    def send(self, data, harness=False):
        """Input from the page: goes to the program; anything but terminal reports marks the trial intervened.
        `harness=True` is the loop's own input (`/exit` ends a session, ticket 40): never an intervention."""
        text = "" if harness else typed_text(data)
        if text:
            entry = {"time": datetime.now(UTC).isoformat(timespec="seconds"), "text": text}
            with open(self.folder / "intervened.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        if self.alive:
            self._proc.write(data)

    @property
    def alive(self):
        return self._proc.isalive()

    @property
    def exit_code(self):
        return None if self.alive else self._proc.exitstatus

    def wait_exit(self, timeout=5.0):
        """The exit code once the process is gone (the pty reports it a moment after the process ends), None when
        it still runs or reports none within `timeout` seconds."""
        deadline = time.monotonic() + timeout
        while self.exit_code is None and time.monotonic() < deadline:
            time.sleep(0.05)
        return self.exit_code

    def stop(self):
        """End the process and its children (omp starts tools, shells and servers of its own)."""
        try:
            for child in psutil.Process(self._proc.pid).children(recursive=True):
                child.kill()
        except psutil.Error:
            pass
        try:
            self._proc.terminate(force=True)
        except Exception:
            pass
        if self._reader.is_alive():
            self._reader.join(timeout=3)


def start(trial_id, argv, cwd, env=None, cols=120, rows=30, folder=None, limits=None, log_dir=None):
    """Start a trial's terminal and keep it in the registry; a second live one for the same trial is refused."""
    existing = _terminals.get(str(trial_id))
    if existing and existing.alive:
        raise RuntimeError(f"trial {trial_id} already has a running terminal")
    term = Terminal(argv, cwd, folder or config.trial_dir(trial_id), env=env, cols=cols, rows=rows, limits=limits,
                    log_dir=log_dir)
    _terminals[str(trial_id)] = term
    return term


def get(trial_id):
    return _terminals.get(str(trial_id))


def forget(trial_id):
    _terminals.pop(str(trial_id), None)
