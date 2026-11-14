"""A GGUF file's header (metadata and tensor table, never the weights) and the `--n-cpu-moe` sizing it allows.

Research area 6: a MoE's experts that don't fit the card go to the CPU per layer, `--n-cpu-moe N` for the first N
layers. Size N from the file instead of by trial and OOM: the card, minus a reserve (~1 GB: CUDA context, compute
buffers), minus the KV cache, minus everything that isn't an expert (embeddings, attention, shared experts) leaves room
for so many layers' experts; the rest go to the CPU. The `load_tensors:` buffer lines of the run then show what
llama.cpp actually placed.
"""

import math
import re
import struct
from pathlib import Path

MIB = 1 << 20
EXPERTS = re.compile(r"^blk\.(\d+)\.ffn_(up|down|gate|gate_up)_(ch|)exps\b")  # llama.cpp's --cpu-moe pattern

# value type -> struct format for the fixed-size ones; 8 is a string, 9 an array
_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class _Reader:
    def __init__(self, f):
        self.f = f

    def take(self, fmt):
        size = struct.calcsize("<" + fmt)
        data = self.f.read(size)
        if len(data) < size:
            raise ValueError("not a GGUF file: the header ends early")
        return struct.unpack("<" + fmt, data)[0]

    def string(self):
        return self.f.read(self.take("Q")).decode("utf-8", errors="replace")

    def value(self, kind):
        if kind == 8:
            return self.string()
        if kind == 9:
            item, count = self.take("I"), self.take("Q")
            return [self.value(item) for _ in range(count)]
        if kind not in _SCALARS:
            raise ValueError(f"not a GGUF file: unknown value type {kind}")
        return self.take(_SCALARS[kind])


def read_header(path):
    """{"version", "kv": {key: value}, "tensors": [{"name", "shape", "type", "offset", "bytes"}]}: a tensor's bytes
    from its offset to the next one's (alignment padding included)."""
    path = Path(path)
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path.name} is not a GGUF file")
        r = _Reader(f)
        version, tensor_count, kv_count = r.take("I"), r.take("Q"), r.take("Q")
        kv = {}
        for _ in range(kv_count):
            key = r.string()
            kv[key] = r.value(r.take("I"))
        tensors = []
        for _ in range(tensor_count):
            name = r.string()
            shape = [r.take("Q") for _ in range(r.take("I"))]
            tensors.append({"name": name, "shape": shape, "type": r.take("I"), "offset": r.take("Q")})
        alignment = kv.get("general.alignment", 32)
        data_start = math.ceil(f.tell() / alignment) * alignment
    ends = sorted({t["offset"] for t in tensors}) + [path.stat().st_size - data_start]
    following = dict(zip(ends, ends[1:], strict=False))
    for t in tensors:
        t["bytes"] = following[t["offset"]] - t["offset"]
    return {"version": version, "kv": kv, "tensors": tensors}


def moe_offload(path, vram_mib, reserve_mib=1024, kv_mib=0):
    """How many layers' experts to leave on the CPU (`--n-cpu-moe`) for the card to hold the rest, with the
    arithmetic behind it (MiB)."""
    tensors = read_header(path)["tensors"]
    per_layer = {}
    for t in tensors:
        if match := EXPERTS.match(t["name"]):
            per_layer[int(match.group(1))] = per_layer.get(int(match.group(1)), 0) + t["bytes"]
    if not per_layer:
        raise ValueError(f"{Path(path).name} has no expert tensors: not a MoE")
    experts = sum(per_layer.values())
    other = sum(t["bytes"] for t in tensors) - experts
    layer = max(per_layer.values())  # the largest layer, so every layer counted on the GPU fits
    room = vram_mib * MIB - reserve_mib * MIB - kv_mib * MIB - other
    fit = min(len(per_layer), max(0, room // layer))
    return {"layers": len(per_layer), "expert_mib_per_layer": round(layer / MIB, 1),
            "expert_mib": round(experts / MIB, 1), "other_mib": round(other / MIB, 1), "vram_mib": vram_mib,
            "reserve_mib": reserve_mib, "kv_mib": kv_mib,
            "room_mib": round(room / MIB, 1), "gpu_expert_layers": fit, "n_cpu_moe": len(per_layer) - fit,
            "gpu_mib": round((other + fit * layer) / MIB, 1), "cpu_mib": round((len(per_layer) - fit) * layer / MIB, 1)}


def trained_ctx(path):
    """The context the model was trained for (`<arch>.context_length`), or None when the file can't say."""
    try:
        kv = read_header(path)["kv"]
    except (OSError, ValueError):
        return None
    value = kv.get(f"{kv.get('general.architecture')}.context_length")
    return value if isinstance(value, int) and value > 0 else None
