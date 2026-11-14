import struct

import pytest

from modelbench import gguf

MIB = 1 << 20


def _str(text):
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def write_gguf(path, tensors, kvs, alignment=32):
    """A GGUF v3 file: `kvs` {key: (type, value)} with types 4 (uint32) or 8 (string), `tensors` [(name, bytes)] laid
    out one after another in the data section."""
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for key, (kind, value) in kvs.items():
        out += _str(key) + struct.pack("<I", kind) + (struct.pack("<I", value) if kind == 4 else _str(value))
    offset = 0
    for name, size in tensors:
        out += _str(name) + struct.pack("<I", 1) + struct.pack("<Q", size) + struct.pack("<IQ", 0, offset)
        offset += size
    out += b"\0" * (-len(out) % alignment)
    with open(path, "wb") as f:
        f.write(out)
        f.truncate(len(out) + offset)


@pytest.fixture
def moe(tmp_path):
    """4 layers, each 0.25 MiB of attention and 2 MiB of experts (up, down, gate), plus 1 MiB of embeddings."""
    tensors = [("token_embd.weight", MIB)]
    for i in range(4):
        tensors += [(f"blk.{i}.attn_q.weight", MIB // 4)]
        tensors += [(f"blk.{i}.ffn_{part}_exps.weight", 2 * MIB // 3) for part in ("up", "down")]
        tensors += [(f"blk.{i}.ffn_gate_exps.weight", 2 * MIB - 2 * (2 * MIB // 3))]
    path = tmp_path / "Tiny-MoE-Q4_K_M.gguf"
    write_gguf(path, tensors, {"general.architecture": (8, "qwen3moe"), "qwen3moe.block_count": (4, 4)})
    return path


def test_reads_the_header(moe):
    header = gguf.read_header(moe)
    assert header["kv"]["general.architecture"] == "qwen3moe" and header["kv"]["qwen3moe.block_count"] == 4
    sizes = {t["name"]: t["bytes"] for t in header["tensors"]}
    assert sizes["token_embd.weight"] == MIB and sizes["blk.3.ffn_gate_exps.weight"] == 2 * MIB - 2 * (2 * MIB // 3)


def test_n_cpu_moe_from_per_layer_arithmetic(moe):
    # 6 MiB card - 1 MiB reserve - 2 MiB everything but experts (embeddings, attention) = 3 MiB: one layer's experts
    plan = gguf.moe_offload(moe, vram_mib=6, reserve_mib=1)
    assert plan["layers"] == 4 and plan["expert_mib_per_layer"] == 2.0 and plan["other_mib"] == 2.0
    assert plan["gpu_expert_layers"] == 1 and plan["n_cpu_moe"] == 3
    assert gguf.moe_offload(moe, vram_mib=100, reserve_mib=1)["n_cpu_moe"] == 0
    assert gguf.moe_offload(moe, vram_mib=2, reserve_mib=1)["n_cpu_moe"] == 4
    assert gguf.moe_offload(moe, vram_mib=8, reserve_mib=1, kv_mib=2)["n_cpu_moe"] == 3


def test_not_a_gguf(tmp_path):
    (tmp_path / "x.gguf").write_bytes(b"nope")
    with pytest.raises(ValueError, match="GGUF"):
        gguf.read_header(tmp_path / "x.gguf")


def test_trained_context_from_the_header(tmp_path):
    path = tmp_path / "m.gguf"
    write_gguf(path, [("token_embd.weight", 64)], {"general.architecture": (8, "qwen35"),
                                                   "qwen35.context_length": (4, 262144)})
    assert gguf.trained_ctx(path) == 262144
    assert gguf.trained_ctx(tmp_path / "missing.gguf") is None
