"""A run's log: every line a child process writes to stdout or stderr, stamped when it is read, parsed, and stored.

One reader thread per pipe stamps each line (unix time and seconds since the run started) and queues it; one writer
thread parses and stores the queue in batches through its own database connection, so a live tail sees lines while the
process still runs. The raw text is kept as read (line ending stripped, invalid UTF-8 replaced, never dropped).
"""

import queue
import threading
import time

from .parse import parse_line
from .store import Store

APP = "modelbench"


class LogCapture:
    def __init__(self, db_path, run_id, family, flush_every=0.2):
        self.db_path, self.run_id, self.family, self.flush_every = db_path, run_id, family, flush_every
        self.t0 = time.monotonic()
        self._seq = 0
        self._lock = threading.Lock()
        self._queue = queue.Queue()
        self._readers = []
        self._kinds = {}  # kind -> (how many lines of it so far, the latest one's fields)
        self._writer = threading.Thread(target=self._write, name=f"log-writer-{run_id}", daemon=True)
        self._writer.start()

    def attach(self, proc, source):
        """Read `proc`'s stdout and stderr (pipes in binary mode) into this log until they close."""
        for pipe, stream in ((proc.stdout, "stdout"), (proc.stderr, "stderr")):
            if pipe is not None:
                reader = threading.Thread(target=self._read, args=(pipe, source, stream), daemon=True,
                                          name=f"log-{source}-{stream}")
                reader.start()
                self._readers.append(reader)

    def add(self, source, stream, text):
        """One line, stamped now."""
        now, rel = time.time(), time.monotonic() - self.t0
        with self._lock:  # the sequence is the order lines arrived in
            seq = self._seq
            self._seq += 1
            self._queue.put((seq, now, rel, source, stream, text))

    def event(self, text):
        """A line of the app's own (start, ready, stop), so the log reads as one timeline."""
        self.add(APP, "app", text)

    def wait_for(self, condition, timeout, every=0.05):
        """Whether `condition()` turns true within `timeout` seconds."""
        deadline = time.monotonic() + timeout
        while not condition():
            if time.monotonic() >= deadline:
                return False
            time.sleep(every)
        return True

    def seen(self, kind):
        """(how many lines of `kind` were stored so far, the latest one's fields or None)."""
        with self._lock:
            return self._kinds.get(kind, (0, None))

    def close(self, timeout=5):
        """Wait for the pipes to close (the process has ended or was stopped) and store what is left."""
        for reader in self._readers:
            reader.join(timeout)
        self._queue.put(None)
        self._writer.join()

    def _read(self, pipe, source, stream):
        try:
            for raw in iter(pipe.readline, b""):
                self.add(source, stream, raw.rstrip(b"\r\n").decode("utf-8", errors="replace"))
        except (OSError, ValueError):  # the pipe was closed under us by a stop
            pass

    def _write(self):
        with Store(self.db_path) as store:
            done = False
            while not done:
                batch = []
                try:
                    item = self._queue.get(timeout=self.flush_every)
                    while True:
                        if item is None:
                            done = True
                            break
                        batch.append(item)
                        item = self._queue.get_nowait()
                except queue.Empty:
                    pass
                if batch:
                    rows = [(*line, *self._parse(line[-1])) for line in batch]
                    store.add_lines(self.run_id, rows)
                    with self._lock:
                        for *_line, kind, fields in rows:
                            if kind:
                                self._kinds[kind] = (self._kinds.get(kind, (0, None))[0] + 1, fields)

    def _parse(self, text):
        parsed = parse_line(text, self.family) if self.family else None
        return parsed if parsed else (None, None)
