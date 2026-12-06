"""Server adapters: get a model loaded on a server, wait until its weights are resident, warm it up, measure through
it, and put things back, with every line the server writes captured into the run's log.

The contract (research area 5): ensure_loaded → wait_ready → warmup → measure → stop. "Ready" means weights resident,
never "port open"; load time is start to ready, reported apart from any request's TTFT. `measure` is `speed.measure`,
through `stream`, `server_numbers`, `request_extra`, `model_fields` and `tokenize`.

Two ways in. llama.cpp, bmoe and Lemonade run as the app's own child process (`ManagedServer`): ensure_loaded starts
it, stop ends it and everything under it. Ollama and LM Studio are the owner's running apps (`OwnerServer`): used only
when the owner chooses them, a model loaded by an API call or `lms load`, their logs tailed for the run, and at stop
only a model the app loaded itself is unloaded; the server process is never touched.
"""

import json
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from . import procs
from .capture import LogTail
from .chat import openai_from_ollama, stream_chat, stream_ollama

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
READY_EVERY = 0.25  # seconds between two readiness probes


class ServerExited(RuntimeError):
    """The server process ended before it was ready."""

    def __init__(self, code):
        super().__init__(f"the server exited with code {code} before it was ready; its log has the reason")
        self.code = code


class NotReady(RuntimeError):
    """The server didn't report ready in time."""


class LoadFailed(NotReady):
    """The server is up but refused or failed to load the model."""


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


def _popen(command, env=None):
    return subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            creationflags=NO_WINDOW, env=env)


class ManagedServer:
    kind = ""
    family = ""
    source = ""

    def __init__(self, exe, launch, capture):
        self.exe, self.launch, self.capture = list(exe), launch, capture
        self.proc = None
        self.started = None
        self.client = httpx.Client(trust_env=False, timeout=httpx.Timeout(10.0, read=600.0))
        self.proxy_root = None  # a suite run's request proxy (`proxy.RequestProxy`): clients go through it

    @property
    def pid(self):
        return self.proc.pid if self.proc else None

    @property
    def root(self):
        return f"http://{self.launch.host}:{self.launch.port}"

    @property
    def base_url(self):
        """The OpenAI-compatible API root every client uses: the run's request proxy when it has one, else the
        server's own."""
        return (self.proxy_root or self.root) + "/v1"

    def command(self):
        raise NotImplementedError

    def environment(self):
        """The environment the server starts with: None for the app's own."""
        return None

    def ready(self):
        """One readiness probe: whether the model is loaded and the server serves."""
        raise NotImplementedError

    def info(self):
        """What the server says about itself and its model, for the run's provenance."""
        raise NotImplementedError

    # Servers that serve many models (Ollama, LM Studio, Lemonade) take the name they know the model by as their last
    # constructor argument (`served`) and send it as every request's `model`. None for a one-model process.
    serves_many = False
    served = None
    # A one-model server that reports a name for its model (PolyStrata): the model's `served_as` entry names it too.
    names_model = False
    # What the server can do beyond the common surface, recorded in the run's provenance.
    features = ()

    def model_fields(self):
        """The `model` field a request carries on servers that serve many models."""
        return {"model": self.served} if self.served else {}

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

    def stream(self, body, on_chunk=None):
        """One streamed chat request (an OpenAI body): what came back and when (`chat.stream_chat`'s shape);
        `on_chunk(reasoning, content)` sees each chunk as it arrives."""
        return stream_chat(self.client, self.base_url + "/chat/completions", body, on_chunk)

    def chat(self, body):
        """One whole chat request (an OpenAI body): the OpenAI-shaped reply."""
        response = self.client.post(self.base_url + "/chat/completions", json=body)
        response.raise_for_status()
        return response.json()

    def server_numbers(self, streamed, logged):
        """The server's own view of a request, as {prompt_tokens, prefill_tps, output_tokens, decode_tps, cache_n}:
        from llama.cpp's `timings`, else from a summary line in its log (bmoe-server's `bmoe: answer:`)."""
        timings = streamed["timings"]
        if timings:
            return {"prompt_tokens": timings.get("prompt_n"), "prefill_tps": timings.get("prompt_per_second"),
                    "output_tokens": timings.get("predicted_n"), "decode_tps": timings.get("predicted_per_second"),
                    "cache_n": timings.get("cache_n")}
        if logged:
            prefill = logged["prompt_tokens"] / logged["prefill_s"] if logged.get("prefill_s") else logged.get(
                "prefill_tps")
            return {"prompt_tokens": logged.get("prompt_tokens"), "prefill_tps": prefill,
                    "output_tokens": logged.get("tokens"), "decode_tps": logged.get("tps"), "cache_n": None}
        return None

    def alive(self):
        """Whether the server still serves the run (loading or ready)."""
        return self.proc is not None and self.proc.poll() is None

    def check_alive(self):
        """Raise ServerExited when the process has ended."""
        code = self.proc.poll()
        if code is not None:
            self.capture.event(f"exited with code {code} while loading")
            raise ServerExited(code)

    def kill(self):
        """Stop the process tree now, from any thread (the memory guard); `stop` still closes up afterwards."""
        if self.proc is not None:
            self.capture.event("killed")
            procs.stop_tree(self.proc, timeout=5)

    def refuse_if_busy(self):
        """Busy when another model server runs or the port is taken."""
        procs.refuse_if_busy(self.launch.host, self.launch.port)

    def ensure_loaded(self):
        """Start the server with the model, its output captured; Busy when another model server runs or the port
        is taken."""
        self.refuse_if_busy()
        command = self.command()
        self.capture.event("start: " + subprocess.list2cmdline(command))
        self.started = time.monotonic()
        self.proc = _popen(command, self.environment())
        self.capture.attach(self.proc, self.source)

    def wait_ready(self, timeout):
        """Seconds from start to ready. ServerExited when the process ends first, NotReady after `timeout`."""
        deadline = self.started + timeout
        while True:
            self.check_alive()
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
        return self.chat({"messages": messages, "max_tokens": max_tokens, "temperature": 0, "seed": 0,
                          "stream": False, **self.model_fields(), **self.warmup_extra()})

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


class PolyStrataServer(LlamaServer):
    """PolyStrata (`strata-poly` behind its own OpenAI server, `serve/server.py`) as the app's child process. The server
    row's exe is PolyStrata's `terminal` folder: the server runs on that folder's venv Python, the engine is
    `engine-poly/strata-poly.exe`, its version is `engine-poly/BUILD.json`'s. A start writes PolyStrata's run config
    (`config-<port>.json` in `work_dir`, the app's `<MODELBENCH_HOME>/polystrata`) and tails the engine's own log
    (`engine-<port>.log` there) into the run's log beside the server's output.

    What belongs to one model is found from the model file: the tokenizer and chat template, extracted from the GGUF
    the first time by PolyStrata's `tools/strata_tokenizer.py` into `work_dir/tokenizers/<stem>-<size>/` (a
    `tokenizer/` folder beside the model wins), and the name the server reports, `name` (the model's `served_as` entry
    for polystrata, else its own name). Readiness is llama.cpp's `/health`; it has no `/tokenize`, so prompts are sized
    by calibration.

    The run's flags go to strata-poly unchanged, except llama-server's own (`--parallel`, `--metrics`, `--no-webui`,
    `--log-colors`, `-lv`), which are dropped, and: `--reasoning-effort X` and `--reasoning-budget N` become the
    config's `reasoning_effort` and `reasoning_budget_tokens`; the app's own `--poly-tokenizer DIR`,
    `--poly-chat-template FILE` (replaces the template in the tokenizer folder), `--poly-name NAME`, `--poly-gpu N`
    (default 0), `--poly-vision` (the picture reader: strata-vision on the CPU with the `mmproj*.gguf` beside the
    model) and `--poly-mtp` (the `mtp*.gguf` beside the model as `--draft-model`)."""
    kind = "polystrata"
    source = "polystrata"
    names_model = True
    ENGINE_SOURCE = "strata-poly"
    WITH_VALUE = {"--reasoning-effort", "--reasoning-budget", "--poly-tokenizer", "--poly-chat-template", "--poly-name",
                  "--poly-gpu"}
    ALONE = {"--poly-vision", "--poly-mtp"}
    # llama-server's own flags (LlamaServer.FIXED and the like), dropped: strata-poly does not take them
    LLAMA_WITH_VALUE = {"--parallel", "--log-colors", "-lv"}
    LLAMA_ALONE = {"--metrics", "--no-webui"}
    VISION = {"gpu": False, "max_tokens": 300, "threads": 8}

    def __init__(self, exe, launch, capture, work_dir, name):
        super().__init__(exe, launch, capture)
        self.terminal, self.work_dir, self.name = Path(self.exe[0]), Path(work_dir), name
        self.tail = None

    @staticmethod
    def version(terminal):
        """`PolyStrata <version> (<source>)` from the engine's BUILD.json, or None."""
        try:
            build = json.loads((Path(terminal) / "engine-poly" / "BUILD.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return f"PolyStrata {build.get('version')} ({build.get('source')})"

    @property
    def python(self):
        return self.terminal / ".venv" / "Scripts" / "python.exe"

    @property
    def config_path(self):
        return self.work_dir / f"config-{self.launch.port}.json"

    def command(self):
        server = self.terminal / "serve" / "server.py"
        if not server.is_file():
            raise ValueError(f"no PolyStrata terminal at {self.terminal}: the server's exe is PolyStrata's terminal "
                             "folder (it holds serve/server.py)")
        return [str(self.python), str(server), "--engine", "strata", "--config", str(self.config_path),
                "--host", self.launch.host, "--port", str(self.launch.port)]

    def _split(self):
        """(engine flags, the app's own flags {flag: value, or True for one that takes none})."""
        engine, own, flags, i = [], {}, self.launch.flags, 0
        while i < len(flags):
            flag = flags[i]
            if flag in self.WITH_VALUE:
                if i + 1 >= len(flags):
                    raise ValueError(f"{flag} needs a value")
                own[flag], i = flags[i + 1], i + 2
            elif flag in self.ALONE:
                own[flag], i = True, i + 1
            elif flag in self.LLAMA_WITH_VALUE or flag in self.LLAMA_ALONE:
                i += 2 if flag in self.LLAMA_WITH_VALUE else 1
            elif flag.startswith("--poly-"):
                raise ValueError(f"{flag} is not one of the app's PolyStrata flags: "
                                 f"{', '.join(sorted(self.WITH_VALUE | self.ALONE))}")
            else:
                engine.append(flag)
                i += 1
        return engine, own

    def _beside(self, pattern, flag):
        found = sorted(self.launch.model.parent.glob(pattern))
        if not found:
            raise ValueError(f"{flag}: no {pattern} beside {self.launch.model}")
        return found[0]

    def _tokenizer(self, given):
        """The folder the server reads the tokenizer and chat template from: extracted once per model file."""
        if given:
            return Path(given)
        model = self.launch.model
        beside = model.parent / "tokenizer"
        if (beside / "vocab.json").exists():
            return beside
        cache = self.work_dir / "tokenizers" / f"{model.stem}-{model.stat().st_size}"
        if not (cache / "tokenizer" / "vocab.json").exists():  # written last: a part-made folder is made again
            self.capture.event(f"extracting the tokenizer from {model.name} into {cache}")
            done = subprocess.run([str(self.python), str(self.terminal / "tools" / "strata_tokenizer.py"),
                                   "--gguf", str(model), "--out", str(cache)], capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
            if done.returncode != 0:
                raise ValueError(f"PolyStrata's tokenizer tool failed on {model.name}: "
                                 f"{(done.stderr or done.stdout).strip()[-500:]}")
        return cache / "tokenizer"

    def run_config(self):
        """PolyStrata's run config for this start (`serve/server.py --config`); extracts the tokenizer if needed."""
        engine, own = self._split()
        model = self.launch.model
        tokenizer = self._tokenizer(own.get("--poly-tokenizer"))
        if "--poly-chat-template" in own:
            (tokenizer / "chat_template.jinja").write_bytes(Path(own["--poly-chat-template"]).read_bytes())
        if "--poly-mtp" in own:
            engine += ["--draft-model", str(self._beside("mtp*.gguf", "--poly-mtp"))]
        name = own.get("--poly-name") or self.name
        cu = self.terminal / ".venv" / "Lib" / "site-packages" / "nvidia" / "cu13" / "bin" / "x86_64"
        args = ["--model", str(model), "--max-context", str(self.launch.ctx), *engine]
        cfg = {"exe": str(self.terminal / "engine-poly" / "strata-poly.exe"), "cwd": str(self.terminal),
               "tokenizer": str(tokenizer), "model_name": name, "display_name": f"{name} (PolyStrata)",
               "log": str(self.work_dir / f"engine-{self.launch.port}.log"),
               "lib_dirs": [str(cu)] if cu.is_dir() else [], "port": self.launch.port,
               "gpu": int(own.get("--poly-gpu", 0)), "gpus_asked": True, "parallel": 1,
               "args": args, "args_written": args}
        if "--poly-vision" in own:
            cfg["vision"] = {"exe": str(self.terminal / "engine-poly" / "strata-vision.exe"),
                             "mmproj": str(self._beside("mmproj*.gguf", "--poly-vision")), "model": str(model),
                             **self.VISION}
        if "--reasoning-effort" in own:
            cfg["reasoning_effort"] = own["--reasoning-effort"]
        if "--reasoning-budget" in own:
            cfg["reasoning_budget_tokens"] = int(own["--reasoning-budget"])
        return cfg

    def ensure_loaded(self):
        self.refuse_if_busy()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        cfg = self.run_config()
        self.config_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        self.capture.event("config: " + json.dumps(cfg))
        log = Path(cfg["log"])
        log.touch()
        self.tail = LogTail(log, self.capture, self.ENGINE_SOURCE)
        super().ensure_loaded()

    def info(self):
        props = self.client.get(self.root + "/props", timeout=5)
        if props.status_code == 200:
            return props.json()
        return {"models": self.client.get(self.root + "/v1/models", timeout=5).json()}

    def tokenize(self, text):
        return None  # no /tokenize: the prompt is sized by calibration

    def stop(self):
        code = super().stop()
        if self.tail:
            self.tail.stop()
            self.tail = None
        return code


def _halves(flags):
    """A flag list split at its first `--`: (before, after)."""
    flags = list(flags)
    if "--" not in flags:
        return flags, []
    cut = flags.index("--")
    return flags[:cut], flags[cut + 1:]


class ProStrataServer(LlamaServer):
    """Pro-Strata (`unbiased-strata.exe`, the server row's exe) as the app's child process: a llama-server front end
    that reads the vocabulary and chat template from the GGUF and starts a strata engine for the weights (it picks
    `strata.exe` itself for Qwen4-35B-A3B). Readiness, `/props`, `/tokenize` and the `timings` are llama-server's.

    Its command line has two halves: front-end (llama-server) options, then `--` and the engine's. A run's flags may
    have both: the server row's and the profile's are merged by `merge` into one list with a single `--`. The adapter
    writes `-m`, `--host`, `--port` and `--no-webui` before the front end's half, `--engine strata-poly` when the flags
    name no engine, and `--model` and `--max-context` (the run's context) at the start of the engine's half.

    Pro-Strata keeps its packs, expert profiles and saved conversations under `%LOCALAPPDATA%/pro-strata`, so the
    server starts with LOCALAPPDATA set to a folder of the app's: the app's own `--ps-data DIR` front-end flag (taken
    out of the command), else `data_dir` (`<MODELBENCH_HOME>/prostrata`). Packs are made once per model and are large:
    point every server row at the same folder. Stopping ends the process tree, which skips the save of what the engine
    learned about the model that Ctrl+C would do."""
    kind = "prostrata"
    source = "unbiased-strata"
    FIXED = ["--no-webui"]
    DATA_FLAG = "--ps-data"
    VERSION = re.compile(r"Pro-Strata-v(\d+(?:\.\d+)+)")

    def __init__(self, exe, launch, capture, data_dir):
        super().__init__(exe, launch, capture)
        self.default_data = Path(data_dir)

    @staticmethod
    def merge(*sources):
        """Flag lists (the server row's, the profile's), each perhaps with its own `--`, as one: every front-end half,
        then `--` and every engine half, each in the order given."""
        front, engine = [], []
        for flags in sources:
            before, after = _halves(flags)
            front += before
            engine += after
        return [*front, "--", *engine] if engine else front

    @classmethod
    def version(cls, exe):
        """`Pro-Strata <version>` from the release folder the exe sits in, or None."""
        found = cls.VERSION.search(Path(exe).resolve().as_posix())
        return f"Pro-Strata {found.group(1)}" if found else None

    def _parts(self):
        """(front-end flags without the app's own, engine flags, the data folder)."""
        before, engine = _halves(self.launch.flags)
        front, data = [], self.default_data
        it = iter(before)
        for flag in it:
            if flag == self.DATA_FLAG:
                data = Path(next(it, ""))
            else:
                front.append(flag)
        if "--engine" not in front:
            front = ["--engine", "strata-poly", *front]
        return front, engine, data

    def command(self):
        launch = self.launch
        front, engine, _ = self._parts()
        return [*self.exe, "-m", str(launch.model), "--host", launch.host, "--port", str(launch.port), *self.FIXED,
                *front, "--", "--model", str(launch.model), "--max-context", str(launch.ctx), *engine]

    @property
    def data_dir(self):
        return self._parts()[2]

    def environment(self):
        return {**os.environ, "LOCALAPPDATA": str(self.data_dir)}

    def ensure_loaded(self):
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.capture.event(f"LOCALAPPDATA={self.data_dir}")
        super().ensure_loaded()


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


def _background(target):
    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread


def _answer_error(response):
    """The error text of a failed HTTP answer: its JSON `error` when it has one."""
    try:
        detail = response.json().get("error")
    except ValueError:
        detail = None
    return f"{response.status_code}: {detail or response.text[:300]}"


class LemonadeServer(ManagedServer):
    """Lemonade (`lemond`) as the app's child process: started on its own port, the model loaded with `POST /v1/load`
    at the run's context, ready when `/v1/health` lists it in `all_models_loaded`. `/v1/stats` gives the
    backend-measured TTFT of the last request, the only server that reports one; it is stored beside the client's."""
    kind = "lemonade"
    family = "llamacpp"  # it serves a GGUF through its bundled llama-server, whose lines land in its log
    source = "lemond"
    features = ("logprobs",)
    serves_many = True

    def __init__(self, exe, launch, capture, served):
        super().__init__(exe, launch, capture)
        self.served = served
        self.load_error = None
        self._loading = None

    def command(self):
        launch = self.launch
        return [*self.exe, "--host", launch.host, "--port", str(launch.port), *launch.flags]

    def health(self):
        return self.client.get(self.root + "/v1/health", timeout=2).json()

    def check_alive(self):
        super().check_alive()
        if self.load_error:
            self.capture.event(f"load failed: {self.load_error}")
            raise LoadFailed(f"Lemonade did not load {self.served}: {self.load_error}")

    def ready(self):
        loaded = self.health().get("all_models_loaded") or []
        if self._loading is None:  # the server answers: ask for the model
            self._loading = _background(self._load)
        return any(m.get("model_name") == self.served for m in loaded)

    def _load(self):
        self.capture.event(f"load {self.served} with ctx_size {self.launch.ctx}")
        try:
            response = self.client.post(self.root + "/v1/load", json={"model_name": self.served,
                                                                      "ctx_size": self.launch.ctx},
                                        timeout=httpx.Timeout(10.0, read=None))
            if response.status_code >= 400:
                self.load_error = _answer_error(response)
        except httpx.HTTPError as exc:
            self.load_error = str(exc) or type(exc).__name__

    def info(self):
        return {"health": self.health(), "features": list(self.features)}

    def request_extra(self):
        return {"stream_options": {"include_usage": True}}

    def server_numbers(self, streamed, logged):
        """Lemonade's `/v1/stats` for the last request: TTFT and decode tok/s measured by the backend, prompt tokens
        with the cached ones (`cache_tokens`) and those it processed (`input_tokens`)."""
        try:
            stats = self.client.get(self.root + "/v1/stats", timeout=5).json()
        except (httpx.HTTPError, ValueError):
            return super().server_numbers(streamed, logged)
        ttft, processed = stats.get("time_to_first_token"), stats.get("input_tokens")
        return {"prompt_tokens": stats.get("prompt_tokens"),
                "prefill_tps": processed / ttft if processed and ttft else None,
                "output_tokens": stats.get("output_tokens"), "decode_tps": stats.get("tokens_per_second"),
                "cache_n": stats.get("cache_tokens"), "ttft_ms": ttft * 1000 if ttft is not None else None}


class OwnerServer(ManagedServer):
    """A server the owner runs and the app only uses (Ollama, LM Studio). ensure_loaded refuses while another model
    server process runs, finds the server (NotReady when it isn't up: the app never starts it), starts tailing its
    log, and loads the model unless it is already loaded; `stop` unloads only a model the app loaded and leaves the
    server running. `pid` is the process listening on its port, for telemetry; it is never stopped."""
    LOAD_TTL_S = 900  # a model the app loads unloads itself this long after its last request, should the app die
    serves_many = True

    def __init__(self, exe, launch, capture, served):
        super().__init__(exe, launch, capture)
        self.served = served
        self.loaded_by_app = False
        self.load_error = None
        self._pid = None
        self._done = self._unloaded = False

    @property
    def pid(self):
        return self._pid

    def command(self):
        return None  # the owner started it

    def loaded(self):
        """Whether the model is resident on the server."""
        raise NotImplementedError

    def load(self):
        """Start loading the model without waiting for it; a failure lands in `load_error`."""
        raise NotImplementedError

    def unload(self):
        raise NotImplementedError

    def start_logs(self):
        pass

    def stop_logs(self):
        pass

    def ready(self):
        return self.loaded()

    def alive(self):
        return self.started is not None and not self._done

    def check_alive(self):
        if self.load_error:
            self.capture.event(f"load failed: {self.load_error}")
            raise LoadFailed(f"{self.kind} did not load {self.served}: {self.load_error}")

    def refuse_if_busy(self):
        procs.refuse_if_busy()  # its own port is taken by design: only other model servers are in the way

    def ensure_loaded(self):
        self.refuse_if_busy()
        self.started = time.monotonic()
        try:
            already = self.loaded()
        except (httpx.HTTPError, ValueError) as exc:
            self.capture.event(f"{self.kind} does not answer at {self.root}")
            raise NotReady(f"{self.kind} is not running at {self.root}: start it yourself first; the app never "
                           "starts or stops it") from exc
        self._pid = procs.listening_pid(self.launch.host, self.launch.port)
        self.start_logs()
        if already:
            self.capture.event(f"{self.served} is already loaded: the app uses it and leaves it loaded")
        else:
            self.loaded_by_app = True
            self.capture.event(f"load {self.served} with context {self.launch.ctx}")
            self.load()

    def _unload_once(self):
        if self.loaded_by_app and not self._unloaded:
            self._unloaded = True
            self.capture.event(f"unload {self.served}")
            try:
                self.unload()
            except (httpx.HTTPError, ValueError, OSError, subprocess.SubprocessError) as exc:
                self.capture.event(f"unload failed: {exc}")

    def kill(self):
        """The memory guard: unload the model if the app loaded it (the server itself is the owner's)."""
        if self.started is not None:
            self.capture.event("killed")
            self._unload_once()

    def stop(self):
        if self.started is None or self._done:
            return None
        self._done = True
        self.capture.event("stop")
        self._unload_once()
        self.stop_logs()
        self.client.close()
        return None


OLLAMA_OPTIONS = {"max_tokens": "num_predict", "temperature": "temperature", "top_p": "top_p", "top_k": "top_k",
                  "min_p": "min_p", "seed": "seed",
                  "repeat_penalty": "repeat_penalty", "frequency_penalty": "frequency_penalty",
                  "presence_penalty": "presence_penalty"}


def ollama_log():
    return Path(os.environ.get("LOCALAPPDATA", "")) / "Ollama" / "server.log"


class OllamaServer(OwnerServer):
    """Ollama, driven on its native `/api/chat` (its `/v1` drops `keep_alive`, `options` and the timings): the
    context pinned with `options.num_ctx` on every request, loaded and kept with `keep_alive`, ready when `/api/ps`
    lists the model, the server's own numbers from the final stream object in nanoseconds. Its `server.log` (under
    %LOCALAPPDATA%/Ollama) is tailed for the run."""
    kind = "ollama"
    family = "llamacpp"  # its runner is llama.cpp's engine and logs as one
    source = "ollama"
    KEEP_ALIVE = f"{OwnerServer.LOAD_TTL_S}s"

    def __init__(self, exe, launch, capture, served, log_path=None):
        super().__init__(exe, launch, capture, served)
        self.log_path = Path(log_path) if log_path else ollama_log()
        self.tail = None

    def _is_ours(self, name):
        def full(n):
            return n if ":" in n else f"{n}:latest"
        return bool(name) and full(name) == full(self.served)

    def _ps(self):
        return self.client.get(self.root + "/api/ps", timeout=5).json().get("models") or []

    def _ours(self):
        return next((m for m in self._ps() if self._is_ours(m.get("name")) or self._is_ours(m.get("model"))), None)

    def loaded(self):
        return self._ours() is not None

    def _generate(self, keep_alive, timeout):
        return self.client.post(self.root + "/api/generate", timeout=timeout, json={
            "model": self.served, "keep_alive": keep_alive, "options": {"num_ctx": self.launch.ctx}})

    def load(self):
        def run():
            try:
                response = self._generate(self.KEEP_ALIVE, httpx.Timeout(10.0, read=None))
                if response.status_code >= 400:
                    self.load_error = _answer_error(response)
            except httpx.HTTPError as exc:
                self.load_error = str(exc) or type(exc).__name__
        _background(run)

    def unload(self):
        self._generate(0, 60).raise_for_status()

    def start_logs(self):
        if self.log_path.is_file():
            self.tail = LogTail(self.log_path, self.capture, self.source)
        else:
            self.capture.event(f"no Ollama log at {self.log_path}: the run has the app's lines only")

    def stop_logs(self):
        if self.tail:
            self.tail.stop()

    def info(self):
        return {"version": self.client.get(self.root + "/api/version", timeout=5).json().get("version"),
                "ps": self._ours()}

    def native(self, body):
        """An OpenAI chat body as Ollama's native one: sampler and length into `options`, beside `num_ctx`;
        `chat_template_kwargs.enable_thinking` as `think`."""
        options = {"num_ctx": self.launch.ctx}
        options.update({OLLAMA_OPTIONS[k]: v for k, v in body.items() if k in OLLAMA_OPTIONS})
        out = {"model": self.served, "messages": body["messages"], "stream": bool(body.get("stream")),
               "keep_alive": self.KEEP_ALIVE, "options": options}
        thinking = (body.get("chat_template_kwargs") or {}).get("enable_thinking")
        if thinking is not None:  # llama.cpp's template switch is Ollama's `think`
            out["think"] = bool(thinking)
        if body.get("tools"):
            out["tools"] = body["tools"]
        return out

    def stream(self, body, on_chunk=None):
        return stream_ollama(self.client, self.root + "/api/chat", self.native(body), on_chunk)

    def chat(self, body):
        response = self.client.post(self.root + "/api/chat", json=self.native({**body, "stream": False}))
        response.raise_for_status()
        return openai_from_ollama(response.json())

    def server_numbers(self, streamed, logged):
        """Ollama's final object: `prompt_eval_count` counts only the prompt tokens it evaluated (a cached prefix is
        already subtracted), so prefill tok/s is over those; durations are nanoseconds; `load_duration` is a load
        inside this request (about 0 once the model is resident)."""
        t = streamed["timings"]
        if not t:
            return None

        def rate(count, ns):
            return count / (ns / 1e9) if count and ns else None
        return {"prompt_tokens": t.get("prompt_eval_count"),
                "prefill_tps": rate(t.get("prompt_eval_count"), t.get("prompt_eval_duration")),
                "output_tokens": t.get("eval_count"), "decode_tps": rate(t.get("eval_count"), t.get("eval_duration")),
                "cache_n": None, "load_ms": (t.get("load_duration") or 0) / 1e6}


class LmStudioServer(OwnerServer):
    """LM Studio through its `lms` CLI (the server row's executable) and its API: `/api/v0/models` `state` for
    loaded, `lms load --ttl --context-length` to load (the server row's flags added), `lms unload` afterwards,
    `lms log stream` captured for the run. Its reasoning lands inline in `<think>` unless the owner's split toggle is
    on; both read the same client-side."""
    kind = "lmstudio"
    family = "llamacpp"  # its llama.cpp engine's lines reach `lms log stream`
    source = "lms"

    def __init__(self, exe, launch, capture, served):
        super().__init__(exe, launch, capture, served)
        self.loader = self.logs = None

    def _entry(self):
        models = self.client.get(self.root + "/api/v0/models", timeout=5).json().get("data") or []
        return next((m for m in models if m.get("id") == self.served), None)

    def loaded(self):
        return (self._entry() or {}).get("state") == "loaded"

    def load(self):
        command = [*self.exe, "load", self.served, "--context-length", str(self.launch.ctx), "--ttl",
                   str(self.LOAD_TTL_S), *self.launch.flags]
        self.capture.event("start: " + subprocess.list2cmdline(command))
        self.loader = _popen(command)
        self.capture.attach(self.loader, "lms load")

    def check_alive(self):
        code = self.loader.poll() if self.loader else None
        if code and not self.load_error:
            self.load_error = f"lms load exited with code {code}"
        super().check_alive()

    def unload(self):
        proc = _popen([*self.exe, "unload", self.served])
        self.capture.attach(proc, "lms unload")
        proc.wait(60)

    def start_logs(self):
        self.logs = _popen([*self.exe, "log", "stream"])
        self.capture.attach(self.logs, "lms log")

    def stop_logs(self):
        for proc in (self.logs, self.loader):
            if proc is not None and proc.poll() is None:
                procs.stop_tree(proc, timeout=5)

    def info(self):
        return self._entry()

    def request_extra(self):
        return {"stream_options": {"include_usage": True}}


def run_cli(command, source, capture, started=None):
    """Run a command-line runner once (bmoe-cli, llama-bench), its output captured; its exit code. Busy when another
    model server runs. `started(proc)` hears of the process once it runs (the memory guard's target)."""
    procs.refuse_if_busy()
    capture.event("start: " + subprocess.list2cmdline(command))
    proc = _popen(command)
    capture.attach(proc, source)
    if started:
        started(proc)
    try:
        code = proc.wait()
    except BaseException:  # Ctrl+C: don't leave the model loaded
        capture.event("stop: interrupted")
        procs.stop_tree(proc)
        raise
    capture.event(f"exited with code {code}")
    return code


def bmoe_cli_command(exe, launch, prompt, n_predict):
    return [*exe, "-m", str(launch.model), "--ctx-size", str(launch.ctx), "-n", str(n_predict), "-p", prompt,
            *launch.flags]


def llama_bench_command(exe, model, flags):
    """llama-bench on `model` with the run's flags (`-p`, `-n`, `-ngl`, `-fa`, `-ub`, `-r`, ...), JSON on stdout."""
    return [*exe, "-m", str(model), *flags, "-o", "json"]
