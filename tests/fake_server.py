"""A stand-in for llama-server and bmoe-server in tests: same readiness endpoints, a chat endpoint, and log lines.

    python fake_server.py --mode llamacpp|bmoe [--load-seconds S] [--die-while-loading] [--log FILE] <server args>

It takes the real servers' arguments (--port, --host; the rest are ignored) and prints FILE's lines to stderr while
"loading", then serves: llama.cpp's /health (503, then 200) and /props, or bmoe's /api/info (state loading, then
ready). Each chat request prints llama.cpp-style timing lines. --version prints a version line and exits.
"""

import argparse
import json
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
                self.reply(200, {"model_path": args.model, "total_slots": 1, "build_info": "b12248-3837bf0bc"})
            elif self.path == "/api/info":
                self.reply(200, {"state": "ready" if loaded.is_set() else "loading", "calibrating": False,
                                 "model": {"path": args.model} if loaded.is_set() else None})
            else:
                self.reply(404, {"error": "not found"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            log("prompt eval time =      10.00 ms /     5 tokens (    2.00 ms per token,   500.00 tokens per second)")
            log("       eval time =      20.00 ms /     2 tokens (   10.00 ms per token,   100.00 tokens per second)")
            self.reply(200, {"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                             "usage": {"prompt_tokens": 5, "completion_tokens": 2}, "echo": body})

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
