"""The request proxy (benchmarking ticket 04): a pass-through between every client of a run (modelbench's own requests,
omp, a trial's agent) and the server, started with the run on a free local port. Clients reach it through the
adapter's `base_url`; readiness, `/props` and `/tokenize` still go to the server itself.

Per run it applies the arm's request rules (`check_rules`) to each JSON request body: `set` adds a field the client
left out, `force` replaces whatever the client sent, `drop` removes a field. A field no rule names reaches the server
as the client sent it. Answers pass back byte for byte as they arrive, so a stream keeps its chunks and their order.

Each request is a line of `requests.jsonl` in the run's folder (`log_path`): UTC time, method, path, the body
received and the body forwarded, response status, prompt and output tokens (from the answer's `usage`), the bytes of
the tool definitions (B113: what the tool list costs per request), and the milliseconds it took. `as_text` shows it.
"""

import json
import threading
import time
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx

from . import config

FILE = "requests.jsonl"
RULES = ("set", "force", "drop")
# hop-by-hop or recomputed headers: never passed on (the proxy answers HTTP/1.0, its body ends when the line closes)
SKIP_HEADERS = {"host", "content-length", "transfer-encoding", "connection", "keep-alive", "accept-encoding"}


def log_path(run_id):
    return config.run_dir(run_id) / FILE


def check_rules(rules):
    """ValueError naming the first bad request rule: {set: {field: value}, force: {...}, drop: [field, ...]}."""
    if not isinstance(rules, dict):
        raise ValueError("request: a table of set, force and drop")
    if unknown := set(rules) - set(RULES):
        raise ValueError(f"request: unknown rule {sorted(unknown)[0]!r}; the rules are set, force and drop")
    for key in ("set", "force"):
        if not isinstance(rules.get(key, {}), dict):
            raise ValueError(f"request {key}: a table of field = value")
    drop = rules.get("drop", [])
    if not isinstance(drop, list) or not all(isinstance(f, str) and f for f in drop):
        raise ValueError("request drop: a list of field names")
    named = [*rules.get("set", {}), *rules.get("force", {}), *drop]
    if twice := sorted({f for f in named if named.count(f) > 1}):
        raise ValueError(f"request: {twice[0]!r} is in both of set, force and drop; give it one rule")


def apply(body, rules):
    """The body the server gets for `body` under `rules`."""
    out = {**{k: v for k, v in (rules.get("set") or {}).items() if k not in body}, **body}
    out.update(rules.get("force") or {})
    for field in rules.get("drop") or ():
        out.pop(field, None)
    return out


def tool_bytes(body):
    """The bytes of a request's tool definitions as compact JSON; 0 without tools."""
    tools = body.get("tools") if isinstance(body, dict) else None
    return len(json.dumps(tools, separators=(",", ":"), ensure_ascii=False).encode()) if tools else 0


def _usage(data, streamed):
    """The last `usage` of an answer: a JSON body's, or the last SSE chunk that carries one."""
    if not streamed:
        try:
            return json.loads(data).get("usage")
        except (ValueError, AttributeError):
            return None
    usage = None
    for line in data.split(b"\n"):
        line = line.strip()
        if line.startswith(b"data:") and b'"usage"' in line:
            try:
                usage = json.loads(line[5:]).get("usage") or usage
            except (ValueError, AttributeError):
                pass
    return usage


class RequestProxy:
    """The proxy in front of the server at `upstream` (its root URL), logging to `log_file`."""

    def __init__(self, upstream, rules, log_file, host="127.0.0.1"):
        check_rules(rules)
        self.upstream, self.rules, self.log_file = upstream.rstrip("/"), rules, log_file
        self.client = httpx.Client(trust_env=False, timeout=httpx.Timeout(10.0, read=None))
        self.lock = threading.Lock()
        self._open = 0  # requests being served now
        self._open_lock = threading.Lock()
        self.server = ThreadingHTTPServer((host, 0), self._handler())
        self.server.daemon_threads = True
        self.thread = None

    @property
    def root(self):
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}"

    def start(self):
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.log_file.touch()
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        self.thread.start()
        return self

    def stop(self):
        self.server.shutdown()
        self.server.server_close()
        self.client.close()

    def _log(self, row):
        _append(self.lock, self.log_file, row)

    @property
    def in_flight(self):
        """How many requests are open right now (sent on, answer not finished): the model is working on them."""
        with self._open_lock:
            return self._open

    def _count(self, change):
        with self._open_lock:
            self._open += change

    def _handler(self):
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _pass(self):
                proxy._count(1)
                try:
                    self._serve()
                finally:
                    proxy._count(-1)

            def _serve(self):
                t0, started = time.perf_counter(), datetime.now(UTC)
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                received = forwarded = None
                if raw and "json" in (self.headers.get("Content-Type") or "json"):
                    try:
                        received = json.loads(raw)
                    except ValueError:
                        received = None
                if isinstance(received, dict):
                    forwarded = apply(received, proxy.rules)
                    raw = json.dumps(forwarded, ensure_ascii=False).encode()
                headers = {k: v for k, v in self.headers.items() if k.lower() not in SKIP_HEADERS}
                status, tail, streamed = None, b"", False
                try:
                    with proxy.client.stream(self.command, proxy.upstream + self.path, content=raw or None,
                                             headers=headers) as response:
                        status = response.status_code
                        streamed = "event-stream" in response.headers.get("content-type", "")
                        self.send_response(status)
                        for k, v in response.headers.items():
                            if k.lower() not in SKIP_HEADERS and k.lower() != "content-encoding":
                                self.send_header(k, v)
                        self.end_headers()
                        for piece in response.iter_raw():
                            self.wfile.write(piece)
                            self.wfile.flush()
                            tail = (tail + piece)[-65536:]  # the usage is in the last chunks
                except httpx.HTTPError as exc:
                    if status is None:
                        status = 502
                        self.send_error(502, f"the server did not answer: {exc}")
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass  # the client went away; the server's answer is cut off with it
                if received is None and forwarded is None and self.command == "GET":
                    return  # a GET (/v1/models): nothing to record
                usage = _usage(tail, streamed) or {}
                proxy._log({"utc": started.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
                            "method": self.command, "path": self.path, "received": received,
                            "forwarded": forwarded, "status": status, "streamed": streamed,
                            "prompt_tokens": usage.get("prompt_tokens"),
                            "completion_tokens": usage.get("completion_tokens"),
                            "tool_bytes": tool_bytes(received), "ms": round((time.perf_counter() - t0) * 1000)})

            do_GET = do_POST = do_PUT = do_DELETE = _pass

        return Handler


def _append(lock, path, row):
    """One line of a proxy's JSON-lines log."""
    with lock, open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_log(path):
    """The proxy log's rows, oldest first; [] when the run has none."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def changed_fields(received, forwarded):
    """What the proxy changed in one body, as words: `field value (replaced)`, `field value (added)`,
    `field dropped`."""
    if not isinstance(received, dict) or not isinstance(forwarded, dict):
        return []
    out = []
    for key, value in forwarded.items():
        if key not in received:
            out.append(f"{key} {json.dumps(value)} (added)")
        elif received[key] != value:
            out.append(f"{key} {json.dumps(value)} (replaced)")
    out += [f"{key} dropped" for key in received if key not in forwarded]
    return out


def as_text(rows, bodies=False):
    """The proxy log as lines: per request its time, path, status, tokens, tool bytes and what the proxy changed;
    with `bodies` both bodies follow."""
    lines = []
    for i, r in enumerate(rows, start=1):
        changed = changed_fields(r["received"], r["forwarded"])
        lines.append(f"{i:>4} {r['utc']} {r['method']} {r['path']} {r['status']} "
                     f"prompt {r['prompt_tokens']} out {r['completion_tokens']} tools {r['tool_bytes']} B "
                     f"{r['ms']} ms" + (f"; {', '.join(changed)}" if changed else ""))
        if bodies:
            lines.append("     received:  " + json.dumps(r["received"], ensure_ascii=False))
            lines.append("     forwarded: " + json.dumps(r["forwarded"], ensure_ascii=False))
    return "\n".join(lines)


# Network soft-off (ticket 34, Q41): a trial's agent and its children get this proxy as HTTP(S)_PROXY / ALL_PROXY and
# the request proxy as the one NO_PROXY exception, so a client that honours the variables reaches the request proxy
# only. Everything else, the brain's servers and freellmapi on localhost included, lands here: refused (403) and
# logged. A process that ignores the variables is not stopped: this is soft-off, not a firewall.
NETWORK_FILE = "network.jsonl"


def network_mark(on):
    """How a trial's network is shown: "on", or "soft-off" (ticket 34). It is stored as a bool."""
    return "on" if on else "soft-off"


class DenyProxy:
    """Refuses every request or CONNECT that reaches it and logs it as a line of `log_file`: UTC time, method, target
    (the URL, or host:port of a CONNECT)."""

    def __init__(self, log_file, host="127.0.0.1"):
        self.log_file = log_file
        self.lock = threading.Lock()
        self.server = ThreadingHTTPServer((host, 0), self._handler())
        self.server.daemon_threads = True
        self.thread = None

    @property
    def root(self):
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}"

    def start(self):
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.log_file.touch()
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        self.thread.start()
        return self

    def stop(self):
        if self.thread:  # shutdown() waits for serve_forever, which never ran when start() did not
            self.server.shutdown()
        self.server.server_close()

    def _log(self, row):
        _append(self.lock, self.log_file, row)

    def _handler(self):
        deny = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _refuse(self):
                try:
                    self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 65536))
                except (OSError, ValueError):
                    pass
                self.close_connection = True  # whatever of a larger body is left is not read
                deny._log({"utc": datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
                           "method": self.command, "target": self.path})
                self.send_error(403, "network is soft-off for this trial")

            do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = do_HEAD = do_OPTIONS = do_CONNECT = _refuse

        return Handler
