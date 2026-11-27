"""How a session in omp's TUI ends (benchmarking ticket 28, on ticket 40's findings).

omp never exits by itself in the TUI: after its goal is met or its turn is over it waits at its prompt. So the harness
ends every session. The rule of ticket 40:

- The end signal is an entry in omp's session file (`<trial>/sessions/*.jsonl`, appended as omp goes): in goal mode a
  `custom` entry `goal-completed`; for a plain first message the last `message` entry is an assistant message whose
  `stopReason` is `stop` (while it works the last assistant message says `toolUse`). A goal session whose last
  assistant message is a `stop` without `goal-completed` is stalled: it ended, its goal not met.
- Ended is told from thinking a long time by the terminal, not the file: a working omp writes about 10 KB/s (the
  spinner), at its prompt exactly nothing. So ended = an end entry and `terminal.log` unchanged for `SETTLE` seconds.
- The stop action is `/exit` plus Enter, sent as the harness's own input (never an intervention); omp exits at once
  with code 0 and writes `session_exit`. Alive `EXIT_WAIT` seconds later, `Terminal.stop()` kills it.
- Hung = the terminal printed nothing for `HUNG` seconds and the session has no end entry: `/exit`, the trial ends
  "hung". A request of the trial open at the request proxy is activity: a long prefill prints nothing (finding F169,
  89 s to the first token of a 45k prompt), so the clock only runs while the server is idle.
  Ticket 34's time limit stays the outer wall. (Do not run omp with `--motion none`: a thinking omp would look
  silent.)

Also here: the turn budget of a session step (`max_turns` assistant messages) and the interrupts the loop passes in
(the owner's stop, a cancelled run, the memory guard, the time limit).
"""

import json
import time
from pathlib import Path

SETTLE = 5.0  # seconds of a silent terminal after an end entry
HUNG = 120.0  # seconds of a silent terminal with no end entry
EXIT_WAIT = 10.0  # seconds a polite /exit gets before the process is killed
POLL = 0.5

# How a session ends, the strings `loop.json` keeps (one place for them; the loop and the launcher import these).
EXITED, GOAL_COMPLETED, STALLED, STOP, TURNS, HUNG_END = "exited", "goal-completed", "stalled", "stop", "turns", "hung"
# What the loop passes in as an interrupt: the run was cancelled, the memory guard stopped it, the time limit ran out,
# the owner stopped it now.
CANCELLED, ABORTED, TIME, STOPPED = "cancelled", "aborted", "time", "stopped"
EXIT_INPUT = "/exit\r"


class SessionLog:
    """omp's session file for one session, read as it grows: the first `*.jsonl` in `folder` that was not there before
    the session started (`known`)."""

    def __init__(self, folder, known=None):
        self.folder = Path(folder)
        self.known = set(known if known is not None else self.files())
        self.path = None
        self.offset = 0
        self.goal_completed = self.exited = False
        self.assistants = 0
        self.last = None  # (role, stopReason) of the last message entry

    def files(self):
        return {p.name for p in self.folder.glob("*.jsonl")} if self.folder.is_dir() else set()

    def read(self):
        """Take in what omp appended since the last call."""
        if self.path is None:
            new = sorted((self.folder / n for n in self.files() - self.known), key=lambda p: p.stat().st_mtime)
            if not new:
                return self
            self.path = new[0]
        try:
            with open(self.path, "rb") as f:
                f.seek(self.offset)
                data = f.read()
        except OSError:
            return self
        end = data.rfind(b"\n") + 1  # a half-written last line waits for the next call
        self.offset += end
        for line in data[:end].splitlines():
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            self._take(entry)
        return self

    def _take(self, entry):
        if not isinstance(entry, dict):
            return
        kind = entry.get("type")
        if kind == "message" and isinstance(entry.get("message"), dict):
            message = entry["message"]
            if message.get("role") == "assistant":
                self.assistants += 1
            self.last = (message.get("role"), message.get("stopReason"))
        elif kind == "custom":
            if entry.get("customType") == "goal-completed":
                self.goal_completed = True
            elif entry.get("customType") == "session_exit":
                self.exited = True

    def ended(self, goal):
        """The end entry this session has, or None: 'goal-completed', 'stalled' (a goal session that stopped without
        completing it) or 'stop' (a plain session's turn is over)."""
        if self.goal_completed:
            return GOAL_COMPLETED
        if self.last == ("assistant", "stop"):
            return STALLED if goal else STOP
        return None


def wait_end(term, log, goal=False, max_turns=0, interrupt=lambda: None, poll=POLL, clock=time.monotonic,
             busy=lambda: False):
    """Wait until the session in `term` is over: the reason (see the module). `EXITED` omp ended by itself,
    `GOAL_COMPLETED` / `STALLED` / `STOP` the end entry and a settled terminal, `TURNS` the budget is used up
    (an end entry on the last turn counts as that end), `HUNG_END` nothing printed for HUNG seconds; or whatever
    `interrupt()` returns (a reason, or None). `busy()` says the model server is working on a request of this trial:
    a long prefill prints nothing, so it counts as activity (finding F169: 89 s to a first token), not as a hang."""
    size, changed = -1, clock()
    while True:
        if reason := interrupt():  # before the exit: the memory guard stops the terminal, and that is its verdict
            return reason
        if not term.alive:
            return EXITED
        try:
            now = term.log_path.stat().st_size
        except OSError:
            now = size
        if now != size or busy():
            size, changed = now, clock()
        log.read()
        silent = clock() - changed
        end = log.ended(goal)
        if end and silent >= SETTLE:
            return end
        if max_turns and log.assistants >= max_turns and not end:
            return TURNS
        if silent >= HUNG and not end:
            return HUNG_END
        time.sleep(poll)


def close(term, log):
    """Close the session: `/exit` (the harness's own input), `Terminal.stop()` when omp is still there EXIT_WAIT
    seconds later. {exit_code, clean}: clean is a normal exit (code 0 and omp's `session_exit` entry)."""
    if term.alive:
        term.send(EXIT_INPUT, harness=True)
        deadline = time.monotonic() + EXIT_WAIT
        while term.alive and time.monotonic() < deadline:
            time.sleep(0.05)
    if term.alive:
        term.stop()
    code = term.wait_exit()
    log.read()
    return {"exit_code": code, "clean": code == 0 and log.exited}
