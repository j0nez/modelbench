"""Server log lines to fields: one rule table per log family, a run summary folded from the parsed lines, and which
backend (CUDA, Vulkan, CPU) actually ran.

A family is the log dialect: "llamacpp" for llama-server and llama-bench, "bmoe" for bmoe-server and bmoe-cli (llama.cpp
underneath, so its rules plus bmoe's own). Rules match anywhere in a line, because a model's answer can run straight
into the next log line on a shared console. The raw line is always kept by the caller; parsing only adds fields.
"""

import re
import shlex

Event = tuple[str, dict, str]  # (kind, fields, raw line)

_NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")


def _value(text):
    """A number when `text` is one (int without a point, float with one), else the text stripped."""
    text = text.strip()
    if _NUM.fullmatch(text):
        return float(text) if "." in text else int(text)
    return text


def _fields(match):
    return {k: _value(v) for k, v in match.groupdict().items() if v is not None}


def _key_value(match):
    return {match["key"].strip(): _value(match["value"])}


def _bmoe_memory(match):
    fields = {"phase": match["phase"]}
    for pair in match["rest"].split():
        key, _, value = pair.partition("=")
        fields[key] = float(value) if value else value
    return fields


def _ubatch(match):
    """bmoe's two expert-cache paths: decode-sized graphs ("<=8") and prompt-sized ones (">8")."""
    fields = _fields(match)
    fields["path"] = match["path"] + "8"
    return fields


def _plan_command(match):
    """The plan's reproduce command: its arguments, and the device and memory choices a backend is read from."""
    lexer = shlex.shlex(match["args"], posix=False)
    lexer.whitespace_split = True
    lexer.commenters = "#"
    args = [a[1:-1] if len(a) > 1 and a[0] == a[-1] and a[0] in "\"'" else a for a in lexer]
    fields = {"args": args}
    for flag, key in (("--device-list", "device_list"), ("--devices", "devices"), ("--ubatch", "ubatch"),
                      ("--cache-mb", "cache_mb"), ("--gpu-layers", "gpu_layers"), ("--ctx-size", "ctx_size"),
                      ("-c", "ctx_size")):
        if flag in args[:-1]:
            value = args[args.index(flag) + 1]
            fields[key] = value.split(",") if key == "device_list" else _value(value)
    return fields


def _device(backend):
    return lambda match: {"backend": backend, **_fields(match)}


ERROR = re.compile(r"bad_alloc|bad allocation|out of memory|CUDA error|cudaMalloc failed|failed to (?:open|load|alloc"
                   r"ate)|error loading model|GGML_ASSERT|got exception|^bmoe: open .* failed", re.IGNORECASE)

LLAMACPP_RULES = [
    ("error", ERROR, lambda m: {"message": m.string.strip()}),
    ("build", re.compile(r"Version: (?P<version>\S+) \(build (?P<build>\d+), commit (?P<commit>\w+)\)"), _fields),
    ("build", re.compile(r"^build: (?P<build>\d+) \((?P<commit>\w+)\)"), _fields),
    ("devices", re.compile(r"ggml_cuda_init: found (?P<count>\d+) CUDA devices"), _device("CUDA")),
    ("devices", re.compile(r"ggml_vulkan: Found (?P<count>\d+) Vulkan devices"), _device("Vulkan")),
    ("device", re.compile(r"^\s*Device (?P<index>\d+): (?P<name>[^,]+), compute capability (?P<compute_capability>"
                          r"[\d.]+)"), _device("CUDA")),
    ("device", re.compile(r"ggml_vulkan: (?P<index>\d+) = (?P<name>.+?) \|"), _device("Vulkan")),
    ("device", re.compile(r"^\s*(?P<device>(?:CUDA|Vulkan)\d+): (?P<name>.+?) \((?P<total_mib>\d+) MiB, "
                          r"(?P<free_mib>\d+) MiB free\)"), _fields),
    ("backend_loaded", re.compile(r"load_backend: loaded (?P<backend>\w+) backend from (?P<path>.+)$"), _fields),
    ("device_used", re.compile(r"using device (?P<device>\w+) \((?P<name>[^)]+)\).*?(?P<free_mib>\d+) MiB free"),
     _fields),
    ("offload", re.compile(r"offloaded (?P<layers>\d+)/(?P<total>\d+) layers to GPU"), _fields),
    ("buffer", re.compile(r"(?P<device>\S+)\s+(?P<what>model|KV|compute|output|RS) buffer size =\s*(?P<mib>[\d.]+) "
                          r"MiB"), _fields),
    ("kv_cache", re.compile(r"llama_kv_cache\w*: size =\s*(?P<mib>[\d.]+) MiB \(\s*(?P<cells>\d+) cells,\s*"
                            r"(?P<layers>\d+) layers.*?K \((?P<k_type>\w+)\):\s*(?P<k_mib>[\d.]+) MiB, "
                            r"V \((?P<v_type>\w+)\):\s*(?P<v_mib>[\d.]+) MiB"), _fields),
    ("context", re.compile(r"llama_context: (?P<key>n_ctx|n_ctx_seq|n_batch|n_ubatch|n_seq_max|flash_attn)\s*=\s*"
                           r"(?P<value>\S+)"), _key_value),
    ("model_info", re.compile(r"print_info: (?P<key>file type|file size|model type|n_layer|n_expert|n_expert_used|"
                              r"n_ctx_train|general\.name)\s*=\s*(?P<value>.+)$"), _key_value),
    ("system_info", re.compile(r"^system_info: n_threads = (?P<threads>\d+) \(n_threads_batch = "
                               r"(?P<threads_batch>\d+)\)"), _fields),
    ("prompt_timing", re.compile(r"prompt eval time =\s*(?P<ms>[\d.]+) ms /\s*(?P<tokens>\d+) tokens.*?"
                                 r"(?P<tps>[\d.]+) tokens per second"), _fields),
    ("eval_timing", re.compile(r"(?:^|\|)\s*eval time =\s*(?P<ms>[\d.]+) ms /\s*(?P<tokens>\d+) tokens.*?"
                               r"(?P<tps>[\d.]+) tokens per second"), _fields),
    ("listening", re.compile(r"server is listening on (?P<url>\S+)"), _fields),
    ("model_loaded", re.compile(r"^main: model loaded"), lambda m: {}),
]

BMOE_RULES = [
    # bmoe-server, once per request
    ("answer", re.compile(r"^bmoe: answer: (?P<tokens>\d+) tokens at (?P<tps>[\d.]+) tok/s, prompt "
                          r"(?P<prompt_tokens>\d+) tokens prefilled in (?P<prefill_s>[\d.]+) s "
                          r"\((?P<prefill_tps>[\d.]+) tok/s"
                          r"(?:, (?P<read_mib>[\d.]+) MiB read)?\)(?:, context (?P<context_tokens>\d+) tokens)?"
                          r"(?:, experts (?P<experts_read_mib>[\d.]+) MiB read)?"
                          r"(?:, cache hit (?P<cache_hit_pct>[\d.]+)%)?"),
     _fields),
    ("ubatch_cache", re.compile(r"llama_moe_cache: ubatch\s*(?P<path><=|>)\s*8: hits = (?P<hits>\d+), misses = "
                                r"(?P<misses>\d+), hit rate = (?P<hit_pct>[\d.]+)%, uploaded = "
                                r"(?P<uploaded_mib>[\d.]+) MiB"), _ubatch),
    ("bmoe_memory", re.compile(r"^bmoe: memory: phase=(?P<phase>\S+)(?P<rest>.*)$"), _bmoe_memory),
    ("generation", re.compile(r"^generation: (?P<tokens>\d+) tokens, (?P<s_per_token>[\d.]+) s/token \("
                              r"(?P<tps>[\d.]+) tok/s\)"), _fields),
    ("plan_check", re.compile(r"^plan: predicted (?P<predicted_s_per_token>[\d.]+) s/token, measured "
                              r"(?P<measured_s_per_token>[\d.]+) \((?P<error_pct>[+-]?\d+)%\); cache hits credited "
                              r"(?P<credited_hit_pct>[\d.]+)%, measured (?P<decode_hit_pct>[\d.]+)% in decode \("
                              r"(?P<with_prompt_hit_pct>[\d.]+)% with the prompt\)"), _fields),
    ("plan_machine", re.compile(r"^plan: machine (?P<cores>\d+) cores, (?P<available_mib>\d+) MiB available of "
                                r"(?P<total_mib>\d+) MiB"), _fields),
    ("plan_device", re.compile(r"^plan: device (?P<device>\S+?)(?: \(host\))?: one token (?P<one_token_gib_s>[\d.]+) "
                               r"GiB/s.*?(?P<wide_tokens>\d+) tokens wide (?P<wide_gib_s>[\d.]+) GiB/s"), _fields),
    ("plan", re.compile(r"^plan: (?P<text>.+)$"), _fields),
    ("plan_command", re.compile(r"^\s*bmoe-cli (?P<args>.+)$"), _plan_command),
    ("compute", re.compile(r"^compute: (?P<cpu_occupancy_pct>[\d.]+)% CPU occupancy \((?P<cpu_s_per_token>[\d.]+) "
                           r"cpu-s/token over (?P<threads>\d+) threads\)"), _fields),
    ("prefill", re.compile(r"^prefill: (?P<tokens>\d+) tokens, (?P<s>[\d.]+) s \((?P<tps>[\d.]+) tok/s\) \| model "
                           r"load (?P<model_load_s>[\d.]+) s \| TTFT (?P<ttft_s>[\d.]+) s"), _fields),
    ("mode", re.compile(r"^mode: (?P<mode>[^,]+), cache (?P<cache_mib>\d+) MiB, dense (?P<dense>\S+)"), _fields),
    ("moe_stream", re.compile(r"^moe-stream: read (?P<read_mib>[\d.]+) MiB \((?P<mib_per_token>[\d.]+) MiB/token\), "
                              r"decode (?P<decode_s_per_token>[\d.]+) s/token \(compute (?P<compute_s>[\d.]+) \+ "
                              r"cache mgmt (?P<cache_mgmt_s>[\d.]+) \+ flash I/O (?P<flash_io_s>[\d.]+) s/token, "
                              r"(?P<flash_mib_s>[\d.]+) MiB/s\)"), _fields),
    ("moe_cache", re.compile(r"^moe-cache: (?P<hit_pct>[\d.]+)% hit, resident (?P<resident_mib>[\d.]+) MiB"),
     _fields),
    ("moe_cache", re.compile(r"^moe-cache: (?P<evictions>\d+) evictions, (?P<rereads>\d+) re-reads \("
                             r"(?P<rereads_per_token>[\d.]+)/token\)"), _fields),
]

FAMILIES = {"llamacpp": LLAMACPP_RULES, "bmoe": BMOE_RULES + LLAMACPP_RULES}

# Kinds that occur many times in one log and are kept as lists in a summary; every other kind merges its fields.
# kv_cache is one of them: a sliding-window model (LFM, Gemma) logs a full cache and a small window cache.
LIST_KINDS = {"error", "devices", "device", "backend_loaded", "buffer", "kv_cache", "bmoe_memory", "plan",
              "plan_device", "ubatch_cache"}


# llama-server since about build 12000 starts each line with its uptime and a level: "0.07.977.541 I slot ...".
_PREFIX = re.compile(r"^\d+\.\d{2}\.\d{3}\.\d{3} [A-Z] ")


def parse_line(text, family):
    """(kind, fields) for one log line of `family`, or None when no rule knows it."""
    try:
        rules = FAMILIES[family]
    except KeyError:
        raise ValueError(f"unknown log family {family!r}; known: {', '.join(FAMILIES)}") from None
    text = _PREFIX.sub("", text)
    for kind, pattern, fields in rules:
        match = pattern.search(text)
        if match:
            return kind, fields(match)
    return None


def parse_lines(lines, family):
    """The parsed lines of `lines` as (kind, fields, text) events, unparsed lines left out."""
    events = []
    for text in lines:
        parsed = parse_line(text, family)
        if parsed:
            events.append((*parsed, text))
    return events


def summarize(events):
    """One run's parsed lines folded per kind: a list for LIST_KINDS, merged fields (later lines win) otherwise."""
    summary = {}
    for kind, fields, _text in events:
        if kind in LIST_KINDS:
            summary.setdefault(kind, []).append(fields)
        else:
            summary.setdefault(kind, {}).update(fields)
    return summary


def _backend_of(device):
    """CUDA0 and CUDA_Host are CUDA, Vulkan0 Vulkan, CPU and CPU_Mapped CPU."""
    for backend in ("CUDA", "Vulkan", "CPU"):
        if device.startswith(backend):
            return backend
    return None


def detect_backend(events):
    """(backend, evidence): which backend ran, from the lines that prove it, and those lines.

    Proof is a buffer of nonzero size allocated on a device (model, KV, compute), or the device the bmoe plan chose
    (`--device-list`, `--devices cpu`). A backend that was merely loaded or a device merely found proves nothing:
    bmoe loads every backend beside its exe. Two GPU backends is "mixed"; only CPU buffers is "CPU"; no proof at all is
    None, with the weak lines (loaded backends, devices found) as the evidence, so the run can be flagged."""
    proof = {}
    for kind, fields, text in events:
        found = []
        if kind == "buffer" and fields["mib"] > 0:
            found = [_backend_of(fields["device"])]
        elif kind == "plan_command":
            found = [_backend_of(d) for d in fields.get("device_list", [])]
            if fields.get("devices") == "cpu":
                found.append("CPU")
        for backend in found:
            if backend:
                proof.setdefault(backend, []).append(text)
    gpus = sorted(b for b in proof if b != "CPU")
    if len(gpus) > 1:
        return "mixed", [line for b in gpus for line in proof[b]]
    if gpus:
        return gpus[0], proof[gpus[0]]
    if "CPU" in proof:
        return "CPU", proof["CPU"]
    return None, [text for kind, _fields, text in events if kind in ("backend_loaded", "devices", "device")]
