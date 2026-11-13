"""Server adapters: start a model server as the app's own child process, wait until its weights are resident, warm it
up, and stop it, with every line it writes captured into the run's log.

The contract (research area 5): ensure_loaded → wait_ready → warmup → measure. llama.cpp and bmoe serve one model per
process, so ensure_loaded starts the process; servers that load models on request (Ollama, LM Studio; ticket 07) do
it with an API call instead. "Ready" means weights resident, never "port open". Load time is start to ready, reported
apart from any request's TTFT. `measure` is `speed.measure`, through `base_url`, `request_extra` and `tokenize`.
"""

import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from . import procs

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
READY_EVERY = 0.25  # seconds between two readiness probes


class ServerExited(RuntimeError):
    """The server process ended before it was ready."""

    def __init__(self, code):
        super().__init__(f"the server exited with code {code} before it was ready; its log has the reason")
        self.code = code


class NotReady(RuntimeError):
    """The server didn't report ready in time."""


@dataclass
class Launch:
    """What one start asks for: the model, its context, where to listen, and flags (the server's defaults, then the
    run's own; a later flag wins on servers that read the last occurrence)."""
    model: Path
    ctx: int
    host: str = "127.0.0.1"
    port: int | None = None
    flags: list[str] = field(default_factory=list)


def argv_of(exe):
    """The command that runs `exe`: a Python script (such as the test's fake server) runs on this Python."""
    return [sys.executable, "-u", str(exe)] if str(exe).endswith(".py") else [str(exe)]


def _popen(command):
    return subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            creationflags=NO_WINDOW)


class ManagedServer:
    kind = ""
    family = ""
    source = ""

    def __init__(self, exe, launch, capture):
        self.exe, self.launch, self.capture = list(exe), launch, capture
        self.proc = None
        self.started = None
        self.client = httpx.Client(trust_env=False, timeout=httpx.Timeout(10.0, read=600.0))

    @property
    def pid(self):
        return self.proc.pid if self.proc else None

    @property
    def root(self):
        return f"http://{self.launch.host}:{self.launch.port}"

    @property
    def base_url(self):
        """The OpenAI-compatible API root."""
        return self.root + "/v1"

    def command(self):
        raise NotImplementedError

    def ready(self):
        """One readiness probe: whether the model is loaded and the server serves."""
        raise NotImplementedError

    def info(self):
        """What the server says about itself and its model, for the run's provenance."""
        raise NotImplementedError

    def warmup_extra(self):
        return {}

    # The server's own numbers for a request: in its final stream chunk (llama.cpp `timings`), or in the log line of
    # this kind it writes after each request (bmoe-server's `bmoe: answer:`).
    timings_kind = None

    def request_extra(self):
        """Fields a measured request adds: no prompt cache, a fixed output length, the server's own timings."""
        return {}

    def tokenize(self, text):
        """How many tokens `text` is to this server's model, or None when the server can't say."""
        return None

    def kill(self):
        """Stop the process tree now, from any thread (the memory guard); `stop` still closes up afterwards."""
        if self.proc is not None:
            self.capture.event("killed")
            procs.stop_tree(self.proc, timeout=5)

    def ensure_loaded(self):
        """Start the server with the model, its output captured; Busy when another model server runs or the port
        is taken."""
        procs.refuse_if_busy(self.launch.host, self.launch.port)
        command = self.command()
        self.capture.event("start: " + subprocess.list2cmdline(command))
        self.started = time.monotonic()
        self.proc = _popen(command)
        self.capture.attach(self.proc, self.source)

    def wait_ready(self, timeout):
        """Seconds from start to ready. ServerExited when the process ends first, NotReady after `timeout`."""
        deadline = self.started + timeout
        while True:
            code = self.proc.poll()
            if code is not None:
                self.capture.event(f"exited with code {code} while loading")
                raise ServerExited(code)
            try:
                if self.ready():
                    load = time.monotonic() - self.started
                    self.capture.event(f"ready after {load:.2f} s")
                    return load
            except (httpx.HTTPError, ValueError):
                pass  # not listening yet, or a half-started server's answer
            if time.monotonic() >= deadline:
                self.capture.event(f"not ready after {timeout} s")
                raise NotReady(f"the server was not ready after {timeout} s")
            time.sleep(READY_EVERY)

    def warmup(self, messages, max_tokens=8):
        """One chat request with the run's prompt shape, whose numbers are discarded: it pays for template prefill,
        KV allocation and graph capture so the first measured request doesn't."""
        self.capture.event("warmup")
        body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0, "seed": 0, "stream": False,
                **self.warmup_extra()}
        response = self.client.post(self.base_url + "/chat/completions", json=body)
        response.raise_for_status()
        return response.json()

    def stop(self):
        """Stop the server and everything it started; its exit code."""
        if self.proc is None:
            return None
        self.capture.event("stop")
        code = procs.stop_tree(self.proc)
        self.client.close()
        return code


class LlamaServer(ManagedServer):
    kind = "llamacpp"
    family = "llamacpp"
    source = "llama-server"
    # One slot (a context split across slots measures slot sharing), Prometheus counters, no web UI, no colour codes in
    # the log. -lv 4: since about build 12000 the loader's device and buffer lines (backend detection) are below the
    # default verbosity 3.
    FIXED = ["--parallel", "1", "--metrics", "--no-webui", "--log-colors", "off", "-lv", "4"]

    def command(self):
        launch = self.launch
        return [*self.exe, "-m", str(launch.model), "-c", str(launch.ctx), "--host", launch.host,
                "--port", str(launch.port), *self.FIXED, *launch.flags]

    def ready(self):
        return self.client.get(self.root + "/health", timeout=2).status_code == 200  # 503 while loading

    def info(self):
        return self.client.get(self.root + "/props", timeout=5).json()

    def warmup_extra(self):
        return {"cache_prompt": False}

    def request_extra(self):
        return {"cache_prompt": False, "ignore_eos": True, "stream_options": {"include_usage": True}}

    def tokenize(self, text):
        response = self.client.post(self.root + "/tokenize", json={"content": text, "add_special": False}, timeout=60)
        response.raise_for_status()
        return len(response.json()["tokens"])


class BmoeServer(ManagedServer):
    kind = "bmoe-server"
    family = "bmoe"
    source = "bmoe-server"
    timings_kind = "answer"

    def __init__(self, exe, launch, capture, data_dir):
        super().__init__(exe, launch, capture)
        self.data_dir = Path(data_dir)

    def command(self):
        launch = self.launch
        # --chat-only: no agent tools; --parent-pid: it ends with the app; --data-dir: the app's own settings folder,
        # so the owner's saved bmoe settings neither steer a run nor get changed by one.
        return [*self.exe, "--host", launch.host, "--port", str(launch.port), "--chat-only",
                "--parent-pid", str(os.getpid()), "--data-dir", str(self.data_dir),
                "-m", str(launch.model), "--ctx-size", str(launch.ctx), *launch.flags]

    def ready(self):
        info = self.info()
        return info.get("state") == "ready" and info.get("model") is not None and not info.get("calibrating")

    def info(self):
        return self.client.get(self.root + "/api/info", timeout=2).json()


def run_bmoe_cli(exe, launch, prompt, n_predict, capture):
    """Run bmoe-cli once on `prompt`, its output captured; its exit code. Busy when another model server runs."""
    procs.refuse_if_busy()
    command = [*exe, "-m", str(launch.model), "--ctx-size", str(launch.ctx), "-n", str(n_predict), "-p", prompt,
               *launch.flags]
    capture.event("start: " + subprocess.list2cmdline(command))
    proc = _popen(command)
    capture.attach(proc, "bmoe-cli")
    try:
        code = proc.wait()
    except BaseException:  # Ctrl+C: don't leave the model loaded
        capture.event("stop: interrupted")
        procs.stop_tree(proc)
        raise
    capture.event(f"exited with code {code}")
    return code
