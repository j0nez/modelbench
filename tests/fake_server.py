"""A stand-in for the servers in tests: same readiness endpoints, a chat endpoint, and log lines.

    python fake_server.py --mode llamacpp|bmoe|ollama|lmstudio|lemonade|lms|llama-bench [--load-seconds S]
                          [--die-while-loading] [--log FILE] [--ttft-ms MS] [--itl-ms MS] [--cache-n N]
                          [--reasoning N] [--empty-answer] [--models A,B] [--preloaded A] [--server-log FILE]
                          [--tool-request] [--record FILE] [--script FILE] <server args>

It takes the real servers' arguments (--port, --host; the rest are ignored) and prints FILE's lines to stderr while
"loading", then serves: llama.cpp's /health (503, then 200), /props and /tokenize (one token per word), or bmoe's
/api/info (state loading, then ready). A chat request answers whole, or streamed when it asks: a role-only chunk at
once, the first token after --ttft-ms, every further one --itl-ms later, `max_tokens` of them (the first --reasoning
as reasoning_content); llama mode ends with a `timings` block, bmoe mode logs a `bmoe: answer:` line. Prompt tokens are
the words of the messages. A whole answer to a request with `tools` calls the first tool with `{}` (arguments as a
JSON string, as llama.cpp sends them), and answers in text once the last message is a tool result; without tools it
answers a RULER needle's number when the last message holds one, else "ok". --version prints a version line and exits.
--record appends JSON lines to FILE: {"argv": [...], "localappdata": ...} at the start, then {"path": ..., "body": ...}
per POST.
--script FILE plays a scripted agent: FILE is JSON {marker: [reply, ...]}; a whole answer to a conversation whose
first user message holds `marker` is the reply at the index of the assistant messages so far, either
{"calls": [[name, arguments], ...]} or {"content": text} ("done" past the end), with an optional "finish_reason"
(`length`: a reply cut at its limit). An agent over several sessions is {marker: {"sessions": [[reply, ...], ...]}}:
the server counts the conversations it has seen start for the marker (a request with no assistant message yet), and
the k-th plays the k-th list; past the last list every conversation answers "done" at once. A reply
{"when": text, "then": reply, "else": reply} is `then` when the last message holds `text` (an agent that obeys the
harness's warning). A streamed request a script covers gets the scripted reply streamed (content word by word, tool
calls one delta each) with its finish reason and usage, as omp reads it. Message content may be a list of parts.

The servers that serve many models know --models (comma-separated; --preloaded is loaded from the start) and load one
in --load-seconds:
- ollama: /api/version, /api/ps, /api/generate (load; `keep_alive: 0` unloads), /api/chat (NDJSON when streamed, its
  final object with nanosecond timings; tool-call arguments as an object); each chat appends a line to --server-log.
- lmstudio: /api/v0/models with `state`, the OpenAI chat; /fake/load and /fake/unload for the fake `lms`. With
  --tool-request a whole answer to a request with tools is LM Studio's unparsed `[TOOL_REQUEST]` fallback in content.
- lemonade: /v1/health with `all_models_loaded`, /v1/load, /v1/stats (the last request's numbers, TTFT in seconds),
  the OpenAI chat, with `logprobs` when asked.
- lms: the `lms` CLI against a fake lmstudio on --port: `load KEY ...`, `unload KEY`, `log stream`, `version`.
- llama-bench: prints llama-bench's `-o json` records for -p/-n/-ngl/-fa/-ub to stdout and exits.
- polystrata: PolyStrata's `serve/server.py --engine strata --config FILE`: the model and engine flags come from the
  config, recorded as {"config": ...} with --record; serves as llamacpp does but has no /tokenize, and appends one
  engine line per chat request to the config's `log`.
"""

import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODES = ["llamacpp", "bmoe", "ollama", "lmstudio", "lemonade", "lms", "llama-bench", "polystrata"]


def log(text):
    sys.stderr.write(text + "\n")
    sys.stderr.flush()


def text_of(content):
    """A message's text, whether its content is a string or a list of parts (as omp sends it)."""
    if isinstance(content, list):
        return " ".join(part.get("text") or "" for part in content if isinstance(part, dict))
    return content or ""


def scripted_reply(script_file, messages, started=None):
    """(message, finish_reason) of the --script reply for this conversation, or None when no script covers it.
    `started` counts, per marker, the conversations seen start (a scripted agent over several sessions)."""
    if not script_file:
        return None
    with open(script_file, encoding="utf-8") as f:
        script = json.load(f)
    first = next((text_of(m.get("content")) for m in messages if m["role"] == "user"), "")
    marker, replies = next(((k, v) for k, v in script.items() if k in first), (None, None))
    if replies is None:
        return None
    turn = sum(1 for m in messages if m["role"] == "assistant")
    if isinstance(replies, dict):  # {"sessions": [[reply, ...], ...]}: the k-th conversation plays the k-th list
        started = {} if started is None else started
        if turn == 0:
            started[marker] = started.get(marker, 0) + 1
        k = started.get(marker, 1) - 1
        replies = replies["sessions"][k] if k < len(replies["sessions"]) else []
    reply = replies[turn] if turn < len(replies) else {"content": "done"}
    if "when" in reply:  # {"when": text, "then": reply, "else": reply}: on what the last message says
        reply = reply["then"] if reply["when"] in text_of(messages[-1].get("content")) else reply["else"]
    finish = reply.get("finish_reason")
    if "calls" not in reply:
        return {"role": "assistant", "content": reply["content"]}, finish or "stop"
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": f"call_{turn}_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
        for i, (name, arguments) in enumerate(reply["calls"])]}, finish or "tool_calls"


def words_of(messages):
    return sum(len(text_of(m.get("content")).split()) for m in messages)


def lms(args, rest):
    """The fake `lms` CLI: tells the fake LM Studio on --port what to load."""
    def post(path, body):
        request = urllib.request.Request(f"http://127.0.0.1:{args.port}{path}", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request) as response:
                return response.status
        except urllib.error.HTTPError as exc:
            return exc.code

    if rest[:1] == ["version"]:
        print("lms - LM Studio CLI - v0.0.47 (fake)", flush=True)
    elif rest[:1] == ["load"]:
        print(f"Loading model {rest[1]}...", flush=True)
        if post("/fake/load", {"id": rest[1]}) != 200:
            print(f"Error: no model {rest[1]}", file=sys.stderr, flush=True)
            sys.exit(1)
        print("Model loaded successfully", flush=True)
    elif rest[:1] == ["unload"]:
        post("/fake/unload", {"id": rest[1]})
        print(f"Model {rest[1]} unloaded", flush=True)
    elif rest[:2] == ["log", "stream"]:
        print("Streaming logs from LM Studio", flush=True)
        while True:
            time.sleep(1)


def llama_bench(rest):
    """llama-bench's `-o json`: one record per -p (a pp test) and -n (a tg test) value."""
    def values(flag, default):
        return rest[rest.index(flag) + 1].split(",") if flag in rest else [default]
    log("ggml_cuda_init: found 1 CUDA devices:")
    if "--bench-fail" in rest:
        log("error: failed to load model")
        sys.exit(1)
    model = values("-m", "m.gguf")[0]
    records = []
    for ngl in values("-ngl", "99"):
        for fa in values("-fa", "auto"):
            for ub in values("-ub", "512"):
                tests = [(int(p), 0) for p in values("-p", "512") if int(p)] + \
                    [(0, int(n)) for n in values("-n", "128") if int(n)]
                for n_prompt, n_gen in tests:
                    ts = 1500.0 if n_prompt else 40.0
                    records.append({"build_commit": "3837bf0bc", "build_number": 12248, "backends": "CUDA",
                                    "gpu_info": "NVIDIA GeForce RTX 2080", "model_filename": model,
                                    "model_type": "qwen35 9B Q4_K - Medium", "n_ubatch": int(ub),
                                    "n_gpu_layers": int(ngl), "flash_attn": {"on": 1, "off": 0}.get(fa, -1),
                                    "n_prompt": n_prompt, "n_gen": n_gen, "avg_ns": 1000, "stddev_ns": 10,
                                    "avg_ts": ts, "stddev_ts": ts / 100, "samples_ts": [ts, ts]})
    print(json.dumps(records, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=MODES, default="llamacpp")
    parser.add_argument("--load-seconds", type=float, default=0.3)
    parser.add_argument("--die-while-loading", action="store_true")
    parser.add_argument("--log")
    parser.add_argument("--port", type=int)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--version", action="store_true")
    parser.add_argument("-m", "--model")
    parser.add_argument("--ttft-ms", type=float, default=40)
    parser.add_argument("--itl-ms", type=float, default=10)
    parser.add_argument("--delay-ms", type=float, default=0,
                        help="hold every chat completion this long before it is answered (a long prefill)")
    parser.add_argument("--cache-n", type=int, default=0)
    parser.add_argument("--reasoning", type=int, default=0)
    parser.add_argument("--empty-answer", action="store_true", help="stream only reasoning, then finish with stop")
    parser.add_argument("--models", default="brain-9b")
    parser.add_argument("--preloaded")
    parser.add_argument("--server-log")
    parser.add_argument("--tool-request", action="store_true")
    parser.add_argument("--record")
    parser.add_argument("--script")
    if "--mode" in sys.argv and sys.argv[sys.argv.index("--mode") + 1] == "llama-bench":
        return llama_bench(sys.argv[1:])
    args, rest = parser.parse_known_args()
    if args.mode == "lms":
        return lms(args, rest)
    if args.version:
        print("version: 12248 (3837bf0bc)" if args.mode == "llamacpp" else "0.42.0", flush=True)
        return
    loaded = threading.Event()
    requests = []

    def record(entry):
        if args.record:
            with open(args.record, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
    strata = None  # polystrata mode: its run config, whose engine args (--model, --record, ...) the fake also reads
    if args.mode == "polystrata":
        with open(rest[rest.index("--config") + 1], encoding="utf-8") as f:
            strata = json.load(f)
        args, rest = parser.parse_known_args([*sys.argv[1:], *strata["args"]])
        args.mode = "llamacpp"
    record({"argv": sys.argv[1:], "localappdata": os.environ.get("LOCALAPPDATA")})
    if strata is not None:
        record({"config": strata})
    known = args.models.split(",")
    resident = {args.preloaded} if args.preloaded else set()  # models loaded, on the servers that serve many
    last = {}  # lemonade's /v1/stats: the last request's numbers
    started = {}  # --script: the conversations seen start, per marker

    def load(name):
        if name not in known:
            return False
        time.sleep(args.load_seconds)
        resident.add(name)
        return True

    def server_log(text):
        if args.server_log:
            with open(args.server_log, "a", encoding="utf-8") as f:
                f.write(text + "\n")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, status, body):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self.reply(200, {"status": "ok"}) if loaded.is_set() else self.reply(503, {"message": "Loading model"})
            elif self.path == "/props":
                self.reply(200, {"model_path": args.model, "total_slots": 1, "build_info": "b12248-3837bf0bc",
                                 "chat_template_caps": {"supports_tools": True, "supports_tool_calls": True}})
            elif self.path == "/api/info":
                self.reply(200, {"state": "ready" if loaded.is_set() else "loading", "calibrating": False,
                                 "model": {"path": args.model} if loaded.is_set() else None})
            elif self.path == "/api/version" and args.mode == "ollama":
                self.reply(200, {"version": "0.13.0"})
            elif self.path == "/api/ps" and args.mode == "ollama":
                self.reply(200, {"models": [{"name": f"{m}:latest", "model": f"{m}:latest", "size": 6 << 30,
                                             "size_vram": 5 << 30, "context_length": 4096} for m in sorted(resident)]})
            elif self.path == "/api/v0/models" and args.mode == "lmstudio":
                self.reply(200, {"data": [{"id": m, "state": "loaded" if m in resident else "not-loaded",
                                           "quantization": "Q4_K_M", "max_context_length": 32768} for m in known]})
            elif self.path == "/v1/health" and args.mode == "lemonade":
                self.reply(200, {"status": "ok", "all_models_loaded": [
                    {"model_name": m, "pid": 4242, "device": "gpu", "backend_url": "http://127.0.0.1:8002/v1",
                     "launch_command": "llama-server.exe -m x.gguf"} for m in sorted(resident)]})
            elif self.path == "/v1/stats" and args.mode == "lemonade":
                self.reply(200, last)
            else:
                self.reply(404, {"error": "not found"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            record({"path": self.path, "body": body})
            if args.delay_ms and "chat/completions" in self.path:
                time.sleep(args.delay_ms / 1000)
            mode = args.mode
            if self.path == "/tokenize" and mode == "llamacpp" and strata is None:
                self.reply(200, {"tokens": list(range(len(body["content"].split())))})
            elif self.path == "/api/generate" and mode == "ollama":
                if body.get("keep_alive") == 0:
                    resident.discard(body["model"].split(":")[0])
                    self.reply(200, {"model": body["model"], "done": True, "done_reason": "unload"})
                elif load(body["model"].split(":")[0]):
                    self.reply(200, {"model": body["model"], "done": True, "done_reason": "load"})
                else:
                    self.reply(404, {"error": f"model '{body['model']}' not found"})
            elif self.path == "/api/chat" and mode == "ollama":
                server_log(f"[GIN] 200 | POST \"/api/chat\" {body['model']} num_ctx={body['options'].get('num_ctx')}")
                self.ollama_chat(body)
            elif self.path in ("/fake/load", "/fake/unload") and mode == "lmstudio":
                if self.path == "/fake/unload":
                    resident.discard(body["id"])
                    self.reply(200, {})
                else:
                    self.reply(200, {}) if load(body["id"]) else self.reply(404, {"error": "no such model"})
            elif self.path == "/v1/load" and mode == "lemonade":
                if load(body["model_name"]):
                    self.reply(200, {"status": "success", "model_name": body["model_name"], "recipe": "llamacpp"})
                else:
                    self.reply(422, {"error": f"model {body['model_name']} is not registered"})
            elif self.path != "/v1/chat/completions":
                self.reply(404, {"error": "not found"})
            elif mode in ("lmstudio", "lemonade") and body.get("model") not in resident:
                self.reply(404, {"error": f"model {body.get('model')} is not loaded"})
            elif body.get("stream"):
                self.stream(body)
            else:
                self.whole(body)
            if strata is not None and self.path == "/v1/chat/completions":
                with open(strata["log"], "a", encoding="utf-8") as f:
                    f.write("prompt 5 tokens = 0 reused + 5 read in 10 ms (500.0 tok/s), "
                            "2 generated in 20 ms (100.0 tok/s)\n")

        def whole(self, body):
            log("prompt eval time =      10.00 ms /     5 tokens (    2.00 ms per token,   500.00 tokens per second)")
            log("       eval time =      20.00 ms /     2 tokens (   10.00 ms per token,   100.00 tokens per second)")
            content = (body["messages"][-1].get("content") or "") if body["messages"] else ""
            needle = re.search(r"special magic numbers? for [\w-]+ is: (\d+)", content)
            message = {"role": "assistant", "content": needle.group(1) if needle else "ok"}
            if "self-contained Python script" in content:  # a code test: right for add, wrong for third
                message["content"] = ("Here is the solution:\n```python\ndef add(a, b):\n    return a + b\n\n"
                                      "def third(x):\n    return 0.0\n```")
            finish = "stop"
            words = words_of(body["messages"])
            scripted = scripted_reply(args.script, body["messages"], started)
            if scripted is not None:
                message, finish = scripted
            elif body.get("tools") and body["messages"][-1]["role"] != "tool":
                name = body["tools"][0]["function"]["name"]
                if args.tool_request:
                    message["content"] = (f'[TOOL_REQUEST]{{"name": "{name}", "arguments": {{"x": }}'
                                          '[END_TOOL_REQUEST]')
                else:
                    message = {"role": "assistant", "content": None, "tool_calls": [
                        {"id": f"call_{len(requests)}", "type": "function",
                         "function": {"name": name, "arguments": "{}"}}]}
                    finish = "tool_calls"
            if args.reasoning:  # a template that thinks whatever chat_template_kwargs says
                message["reasoning_content"] = "let me think"
            choice = {"index": 0, "message": message, "finish_reason": finish}
            if body.get("logprobs") and args.mode == "lemonade":
                choice["logprobs"] = {"content": [{"token": "ok", "logprob": -0.1, "top_logprobs": [
                    {"token": "ok", "logprob": -0.1}, {"token": "no", "logprob": -2.4}]}]}
            self.reply(200, {"id": f"chatcmpl-{len(requests)}", "object": "chat.completion",
                             "created": int(time.time()), "model": "fake", "choices": [choice],
                             "usage": {"prompt_tokens": words, "completion_tokens": 2, "total_tokens": words + 2},
                             "echo": body})

        def send(self, chunk):
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            self.wfile.flush()

        def pace(self, n):
            """Yield token i at its scripted time."""
            first = time.perf_counter() + args.ttft_ms / 1000
            for i in range(n):
                while time.perf_counter() < first + i * args.itl_ms / 1000:
                    time.sleep(0.0005)
                yield i

        def stream_scripted(self, body, message, finish):
            """A --script reply streamed as an agent's client reads it: content word by word, or each tool call's
            name and arguments in one delta, then the finish reason and the usage."""
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.send({"choices": [{"index": 0, "delta": {"role": "assistant"}}]})
            words = (message.get("content") or "").split(" ")
            for i in self.pace(len(words) if message.get("content") else 0):
                self.send({"choices": [{"index": 0, "delta": {"content": words[i] + (" " if i < len(words) - 1
                                                                                     else "")}}]})
            for i, call in enumerate(message.get("tool_calls") or []):
                self.send({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": i, **call}]}}]})
            prompt = words_of(body["messages"])
            self.send({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                       "usage": {"prompt_tokens": prompt, "completion_tokens": max(len(words), 1),
                                 "total_tokens": prompt + max(len(words), 1)}})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            self.close_connection = True

        def stream(self, body):
            scripted = scripted_reply(args.script, body["messages"], started)
            if scripted is not None:
                return self.stream_scripted(body, *scripted)
            prompt = words_of(body["messages"])
            n = body.get("max_tokens") or 16
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.send({"choices": [{"index": 0, "delta": {"role": "assistant"}}]})
            for i in self.pace(n):
                field = "reasoning_content" if i < args.reasoning or args.empty_answer else "content"
                self.send({"choices": [{"index": 0, "delta": {field: f"w{i} "}}]})
            gen_ms = (n - 1) * args.itl_ms
            final = {"choices": [{"index": 0, "delta": {},
                                  "finish_reason": "stop" if args.empty_answer else "length"}]}
            if args.mode == "llamacpp":
                final["timings"] = {"prompt_n": prompt - args.cache_n, "prompt_ms": args.ttft_ms,
                                    "prompt_per_second": prompt / args.ttft_ms * 1000, "predicted_n": n,
                                    "predicted_ms": gen_ms, "cache_n": args.cache_n,
                                    "predicted_per_second": (n - 1) / gen_ms * 1000 if gen_ms else None}
            if args.mode != "bmoe" and (body.get("stream_options") or {}).get("include_usage"):
                final["usage"] = {"prompt_tokens": prompt, "completion_tokens": n}
            self.send(final)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            if args.mode == "bmoe":
                log(f"bmoe: answer: {n} tokens at {(n - 1) / gen_ms * 1000 if gen_ms else 0:.1f} tok/s, prompt "
                    f"{prompt} tokens prefilled in {args.ttft_ms / 1000:.3f} s ({prompt / args.ttft_ms * 1000:.0f} "
                    f"tok/s, 10 MiB read), context {prompt + n} tokens, experts 5 MiB read, cache hit 50%")
            if args.mode == "lemonade":  # the backend's own view: a TTFT of half the client's
                last.update(time_to_first_token=args.ttft_ms / 2000, tokens_per_second=(n - 1) / gen_ms * 1000,
                            input_tokens=prompt - args.cache_n, output_tokens=n, prompt_tokens=prompt,
                            cache_tokens=args.cache_n)
            self.close_connection = True

        def ollama_chat(self, body):
            """Ollama's native chat: NDJSON when streamed, nanosecond timings in the final object."""
            name = body["model"].split(":")[0]
            if name not in resident and not load(name):
                return self.reply(404, {"error": f"model '{body['model']}' not found"})
            prompt = words_of(body["messages"]) - args.cache_n
            n = body["options"].get("num_predict") or 16
            timings = {"total_duration": 1, "load_duration": 1000, "prompt_eval_count": prompt,
                       "prompt_eval_duration": int(args.ttft_ms * 1e6), "eval_count": n,
                       "eval_duration": int((n - 1) * args.itl_ms * 1e6)}
            if not body.get("stream"):
                message = {"role": "assistant", "content": "ok"}
                if body.get("tools") and body["messages"][-1]["role"] != "tool":
                    message = {"role": "assistant", "content": "", "tool_calls": [{"function": {
                        "name": body["tools"][0]["function"]["name"], "arguments": {"x": 1}}}]}
                if args.reasoning:
                    message["thinking"] = "let me think"
                return self.reply(200, {"model": body["model"], "message": message, "done": True,
                                        "done_reason": "stop", **timings, "echo": body})
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            for i in self.pace(n):
                field = "thinking" if i < args.reasoning else "content"
                self.wfile.write(json.dumps({"model": body["model"], "message": {"role": "assistant", field: f"w{i} "},
                                             "done": False}).encode() + b"\n")
                self.wfile.flush()
            self.wfile.write(json.dumps({"model": body["model"], "message": {"role": "assistant", "content": ""},
                                         "done": True, "done_reason": "length", **timings}).encode() + b"\n")
            self.wfile.flush()
            self.close_connection = True

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    if args.log:
        with open(args.log, encoding="utf-8") as f:
            for line in f:
                log(line.rstrip("\n"))
    if args.mode in ("llamacpp", "bmoe"):
        time.sleep(args.load_seconds)
    if args.die_while_loading:
        log("terminate called after throwing an instance of 'std::bad_alloc'")
        sys.exit(3)
    loaded.set()
    log("main: model loaded")
    print("fake server ready", flush=True)
    while True:
        time.sleep(1)


if __name__ == "__main__":
    main()
