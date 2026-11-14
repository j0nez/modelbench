"""A stand-in for llama-server and bmoe-server in tests: same readiness endpoints, a chat endpoint, and log lines.

    python fake_server.py --mode llamacpp|bmoe [--load-seconds S] [--die-while-loading] [--log FILE]
                          [--ttft-ms MS] [--itl-ms MS] [--cache-n N] [--reasoning N] [--empty-answer] <server args>

It takes the real servers' arguments (--port, --host; the rest are ignored) and prints FILE's lines to stderr while
"loading", then serves: llama.cpp's /health (503, then 200), /props and /tokenize (one token per word), or bmoe's
/api/info (state loading, then ready). A chat request answers whole, or streamed when it asks: a role-only chunk at
once, the first token after --ttft-ms, every further one --itl-ms later, `max_tokens` of them (the first --reasoning
as reasoning_content); llama mode ends with a `timings` block, bmoe mode logs a `bmoe: answer:` line. Prompt tokens are
the words of the messages. A whole answer to a request with `tools` calls the first tool with `{}` (arguments as a
JSON string, as llama.cpp sends them), and answers in text once the last message is a tool result; without tools it
answers a RULER needle's number when the last message holds one, else "ok". --version prints a
version line and exits.
"""

import argparse
import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def log(text):
    sys.stderr.write(text + "\n")
    sys.stderr.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["llamacpp", "bmoe"], default="llamacpp")
    parser.add_argument("--load-seconds", type=float, default=0.3)
    parser.add_argument("--die-while-loading", action="store_true")
    parser.add_argument("--log")
    parser.add_argument("--port", type=int)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--version", action="store_true")
    parser.add_argument("-m", "--model")
    parser.add_argument("--ttft-ms", type=float, default=40)
    parser.add_argument("--itl-ms", type=float, default=10)
    parser.add_argument("--cache-n", type=int, default=0)
    parser.add_argument("--reasoning", type=int, default=0)
    parser.add_argument("--empty-answer", action="store_true", help="stream only reasoning, then finish with stop")
    args, _rest = parser.parse_known_args()
    if args.version:
        print("version: 12248 (3837bf0bc)" if args.mode == "llamacpp" else "0.42.0", flush=True)
        return
    loaded = threading.Event()
    requests = []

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
            else:
                self.reply(404, {"error": "not found"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            if self.path == "/tokenize" and args.mode == "llamacpp":
                self.reply(200, {"tokens": list(range(len(body["content"].split())))})
            elif self.path != "/v1/chat/completions":
                self.reply(404, {"error": "not found"})
            elif body.get("stream"):
                self.stream(body)
            else:
                log("prompt eval time =      10.00 ms /     5 tokens (    2.00 ms per token,   500.00 tokens per "
                    "second)")
                log("       eval time =      20.00 ms /     2 tokens (   10.00 ms per token,   100.00 tokens per "
                    "second)")
                content = (body["messages"][-1].get("content") or "") if body["messages"] else ""
                needle = re.search(r"special magic numbers? for [\w-]+ is: (\d+)", content)
                message = {"role": "assistant", "content": needle.group(1) if needle else "ok"}
                finish = "stop"
                words = sum(len((m.get("content") or "").split()) for m in body["messages"])
                if body.get("tools") and body["messages"][-1]["role"] != "tool":
                    name = body["tools"][0]["function"]["name"]
                    message = {"role": "assistant", "content": None, "tool_calls": [
                        {"id": f"call_{len(requests)}", "type": "function",
                         "function": {"name": name, "arguments": "{}"}}]}
                    finish = "tool_calls"
                if args.reasoning:  # a template that thinks whatever chat_template_kwargs says
                    message["reasoning_content"] = "let me think"
                self.reply(200, {"id": f"chatcmpl-{len(requests)}", "object": "chat.completion",
                                 "created": int(time.time()), "model": "fake",
                                 "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                                 "usage": {"prompt_tokens": words, "completion_tokens": 2, "total_tokens": words + 2},
                                 "echo": body})

        def send(self, chunk):
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            self.wfile.flush()

        def stream(self, body):
            prompt = sum(len(m["content"].split()) for m in body["messages"])
            n = body.get("max_tokens") or 16
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            start = time.perf_counter()
            self.send({"choices": [{"index": 0, "delta": {"role": "assistant"}}]})
            first = start + args.ttft_ms / 1000
            for i in range(n):
                while time.perf_counter() < first + i * args.itl_ms / 1000:
                    time.sleep(0.0005)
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
                if (body.get("stream_options") or {}).get("include_usage"):
                    final["usage"] = {"prompt_tokens": prompt, "completion_tokens": n}
            self.send(final)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            if args.mode == "bmoe":
                log(f"bmoe: answer: {n} tokens at {(n - 1) / gen_ms * 1000 if gen_ms else 0:.1f} tok/s, prompt "
                    f"{prompt} tokens prefilled in {args.ttft_ms / 1000:.3f} s ({prompt / args.ttft_ms * 1000:.0f} "
                    f"tok/s, 10 MiB read), context {prompt + n} tokens, experts 5 MiB read, cache hit 50%")
            self.close_connection = True

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    if args.log:
        with open(args.log, encoding="utf-8") as f:
            for line in f:
                log(line.rstrip("\n"))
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
