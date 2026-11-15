"""The client side of one chat request, the same for every server: an OpenAI-style SSE stream timed per chunk, Ollama's
native NDJSON stream read into the same shape, and one normalisation of what came back, so reasoning, answer and tool
calls mean the same thing whichever server sent them.

Shapes that differ by server: reasoning arrives as `reasoning_content`, `reasoning` or `thinking` (Ollama native), or
inline in `<think>` (LM Studio by default, llama.cpp with `--reasoning-format none`); tool-call arguments are a JSON
string (OpenAI, llama.cpp, LM Studio) or an object (Ollama native); LM Studio's fallback for models without a native
tool format writes a malformed call into `content` between `[TOOL_REQUEST]` markers, with no error.
"""

import json
import re
import time

import httpx

REQUEST_TIMEOUT = httpx.Timeout(30.0, read=1800.0)  # a 12k prefill on a streamed MoE can take many minutes
REASONING_FIELDS = ("reasoning_content", "reasoning", "thinking")
TOOL_REQUEST = "[TOOL_REQUEST]"


def _raise_for_status(response, url):
    if response.status_code >= 400:
        response.read()
        raise httpx.HTTPStatusError(f"{response.status_code} from {url}: {response.text[:300]}",
                                    request=response.request, response=response)


class _Collector:
    """Every chunk's arrival time (perf_counter seconds) and what it carried; `on_chunk(reasoning, content)` sees each
    one as it arrives (the Chat page shows the answer as it grows)."""

    def __init__(self, on_chunk=None):
        self.on_chunk = on_chunk
        self.t0 = time.perf_counter()
        self.times, self.reasoning, self.answer = [], [], []
        self.reasoning_chunks, self.in_think = 0, False

    def add(self, now, think, content):
        if not (think or content):
            return
        self.times.append(now)
        if self.on_chunk:
            self.on_chunk(think, content)
        if think:
            self.reasoning.append(think)
        if content:
            self.answer.append(content)
        # a model that writes <think> inline: its tags arrive as content
        if "<think>" in content:
            self.in_think = True
        if think or self.in_think:
            self.reasoning_chunks += 1
        if "</think>" in content:
            self.in_think = False

    def result(self, finish, usage, timings):
        return {"t0": self.t0, "end": time.perf_counter(), "times": self.times, "reasoning": "".join(self.reasoning),
                "answer": "".join(self.answer), "reasoning_chunks": self.reasoning_chunks, "finish_reason": finish,
                "usage": usage, "timings": timings}


def stream_chat(client, url, body, on_chunk=None):
    """POST a streamed OpenAI-style chat request (SSE); what it carried and when (see _Collector.result)."""
    c = _Collector(on_chunk)
    finish = usage = timings = None
    with client.stream("POST", url, json=body, timeout=REQUEST_TIMEOUT) as response:
        _raise_for_status(response, url)
        for line in response.iter_lines():
            now = time.perf_counter()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            usage = chunk.get("usage") or usage
            timings = chunk.get("timings") or timings
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                c.add(now, next((delta[f] for f in REASONING_FIELDS if delta.get(f)), ""), delta.get("content") or "")
                finish = choice.get("finish_reason") or finish
    return c.result(finish, usage, timings)


def stream_ollama(client, url, body, on_chunk=None):
    """POST a streamed Ollama `/api/chat` request (NDJSON): the same shape as stream_chat, its final `done` object as
    `timings` (nanosecond durations) and `usage` from its counts."""
    c = _Collector(on_chunk)
    final = {}
    with client.stream("POST", url, json=body, timeout=REQUEST_TIMEOUT) as response:
        _raise_for_status(response, url)
        for line in response.iter_lines():
            now = time.perf_counter()
            if not line.strip():
                continue
            chunk = json.loads(line)
            if chunk.get("error"):
                raise httpx.HTTPStatusError(f"error from {url}: {chunk['error']}", request=response.request,
                                            response=response)
            message = chunk.get("message") or {}
            c.add(now, message.get("thinking") or "", message.get("content") or "")
            if chunk.get("done"):
                final = chunk
                break
    usage = {"prompt_tokens": final.get("prompt_eval_count"), "completion_tokens": final.get("eval_count")}
    return c.result(final.get("done_reason"), usage, final or None)


def openai_from_ollama(reply):
    """An Ollama native `/api/chat` reply as an OpenAI chat completion: `thinking` as `reasoning_content`, each tool
    call's object arguments as a JSON string, the counts as `usage`."""
    native = reply.get("message") or {}
    message = {"role": "assistant", "content": native.get("content") or ""}
    if native.get("thinking"):
        message["reasoning_content"] = native["thinking"]
    calls = native.get("tool_calls") or []
    if calls:
        message["tool_calls"] = [
            {"id": f"call_{i}", "type": "function",
             "function": {"name": call["function"]["name"], "arguments": _arguments_text(call["function"].get(
                 "arguments"))}}
            for i, call in enumerate(calls)]
    finish = "tool_calls" if calls else reply.get("done_reason")
    prompt, output = reply.get("prompt_eval_count"), reply.get("eval_count")
    return {"object": "chat.completion", "model": reply.get("model"),
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": output,
                      "total_tokens": (prompt or 0) + (output or 0)}}


def _arguments_text(arguments):
    if arguments is None:
        return "{}"
    return arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)


def split_inline_reasoning(reasoning, answer):
    """Move a `<think>...</think>` block written inline in the answer into the reasoning."""
    match = re.search(r"<think>(.*?)(?:</think>|$)", answer, re.DOTALL)
    if not match:
        return reasoning, answer
    return (reasoning + match.group(1)).strip(), (answer[:match.start()] + answer[match.end():]).strip()


def tool_request_in(text):
    """The error to record when an answer holds LM Studio's `[TOOL_REQUEST]` fallback (a tool call the server could not
    parse, returned as text with no error), else None."""
    if text and TOOL_REQUEST in text:
        return f"malformed tool call: the answer holds a {TOOL_REQUEST} block the server did not parse"
    return None
