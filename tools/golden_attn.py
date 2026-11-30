#!/usr/bin/env python3
"""Records reference values of the Inkling2 attention sublayer.

Runs inside the reference container on the reference's own op functions
(vllm.models.inkling2.nvidia.ops), one layer at a time:

    docker exec -i inkling-2-mini python3 - LAYER OUT_FILE < tools/golden_attn.py

The inputs xq / xk / xv are synthetic bf16 rows produced by an integer hash
of (seed, stream, position, column), which src/attn_test.zig reproduces bit
for bit, so no inputs are stored.

The KV cache and the conv state of all HISTORY positions are filled by the
reference projection (the sm12x tensor-core GEMV, rows <= 16) and the
reference attention prologue. Each recorded call then runs the complete
sublayer for `t` consecutive positions starting at `pos`, with the cache
truncated to pos + t through the sequence length, exactly as a decode or
verify step at that position would see it:

    decode calls (t <= 21)  GEMV projections, prologue, split-KV
                            `rel_decode_attention` + combine, GEMV wo
    prefill calls (t > 21)  cuBLAS projections, prologue, `rel_attention`
                            with fp32 output + `gate_sink`, cuBLAS wo

Some decode calls additionally store "y_alt": the gated output of the
prefill attention kernels on the same inputs, which shows how far the
reference's own two attention paths are apart.

File format: "INKG", u32 count, then per entry: u8 name length, name,
u32 dtype (0 = 16-bit, 1 = fp32, 2 = u32), u32 rank, u32 dims[4], raw data.
"""
import struct
import sys

import numpy as np
import torch
from safetensors import safe_open

from vllm.models.inkling2.nvidia.ops.attention import (
    compute_log_scaling_tau,
    gate_sink,
    plan_decode_attention,
    rel_decode_attention,
)
from vllm.models.inkling2.nvidia.ops.attention_sm90 import MODE_OUT_LSE, rel_attention
from vllm.models.inkling2.nvidia.ops.linear import linear
from vllm.models.inkling2.nvidia.ops.sconv import attention_prologue, shift_rel_proj

MODEL = "/models/Inkling-2-Mini/model-00001-of-00001.safetensors"
DEV = "cuda"
HIDDEN, HEADS, KV_HEADS, HEAD_DIM, D_REL, EXTENT = 2304, 24, 8, 128, 16, 1024
QK_CLIP, REL_CLIP, EPS = 22.627416997969522, 8.0, 1e-6
N_FLOOR, ALPHA = 8192, 0.1
PAGE = 16
SEED = 20261128

# flags of a call
F_PROJ = 1  # store the raw projections
F_REL = 2  # store the relative logits of the first token
F_PREFILL = 4  # the reference ran its prefill path (cuBLAS, unsplit attention)
F_ALT = 8  # also store the gated output of the unsplit attention kernel ("y_alt")

# (pos, t, flags) per layer kind. History covers every position.
LOCAL_HISTORY = 2400
LOCAL_CALLS = [
    (0, 8, F_PROJ | F_REL),
    (5, 1, 0),
    (130, 3, 0),
    (1020, 8, F_REL),
    (1300, 1, F_PROJ | F_ALT),
    (1301, 5, F_ALT),
    (2100, 1, 0),
    (2390, 8, F_ALT),
    (600, 32, F_PREFILL),
]
GLOBAL_HISTORY = 8400
GLOBAL_CALLS = [
    (0, 8, F_PROJ | F_REL),
    (7, 1, 0),
    (700, 8, 0),
    (1500, 1, 0),
    (8185, 8, F_REL),
    (8390, 1, F_PROJ | F_ALT),
    (8391, 8, F_ALT),
    (4000, 32, F_PREFILL),
]


def gen(stream: int, pos0: int, n: int) -> torch.Tensor:
    """Synthetic bf16 rows [n, HIDDEN]: sign and 7 mantissa bits from a hash,
    exponent in 2^-3 .. 2^0 (RMS about 0.9)."""
    m = np.uint64(0xFFFFFFFF)
    pos = np.arange(pos0, pos0 + n, dtype=np.uint64)[:, None]
    col = np.arange(HIDDEN, dtype=np.uint64)[None, :]
    x = (
        np.uint64(SEED)
        + np.uint64(stream) * np.uint64(0x9E3779B9)
        + pos * np.uint64(0x85EBCA6B)
        + col * np.uint64(0xC2B2AE35)
    ) & m
    x ^= x >> np.uint64(16)
    x = (x * np.uint64(0x85EBCA6B)) & m
    x ^= x >> np.uint64(13)
    x = (x * np.uint64(0xC2B2AE35)) & m
    x ^= x >> np.uint64(16)
    bits = (
        ((x >> np.uint64(31)) << np.uint64(15))
        | ((np.uint64(124) + ((x >> np.uint64(7)) & np.uint64(3))) << np.uint64(7))
        | (x & np.uint64(0x7F))
    )
    t = torch.from_numpy(bits.astype(np.uint16).view(np.int16).copy())
    return t.view(torch.bfloat16).to(DEV)


class Writer:
    def __init__(self) -> None:
        self.entries: list[bytes] = []

    def add(self, name: str, t) -> None:
        if isinstance(t, torch.Tensor):
            t = t.detach().contiguous().cpu()
            if t.dtype == torch.bfloat16:
                a, dtype = t.view(torch.int16).numpy().view(np.uint16), 0
            elif t.dtype == torch.float32:
                a, dtype = t.numpy(), 1
            else:
                raise TypeError(t.dtype)
        else:
            a, dtype = np.asarray(t, dtype=np.uint32), 2
        dims = list(a.shape) + [1] * (4 - a.ndim)
        nb = name.encode()
        self.entries.append(
            struct.pack("<B", len(nb)) + nb + struct.pack("<II4I", dtype, a.ndim, *dims) + a.tobytes()
        )

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            f.write(b"INKG" + struct.pack("<I", len(self.entries)))
            for e in self.entries:
                f.write(e)


class Layer:
    def __init__(self, layer: int, history: int) -> None:
        p = f"model.llm.layers.{layer}.attn."
        with safe_open(MODEL, framework="pt", device="cpu") as f:
            names = [k for k in f.keys() if k.startswith(p)]
            w = {k[len(p) :]: f.get_tensor(k).to(DEV) for k in names}
        self.is_local = "k_sconv.weight" in w
        # The loader's merged projection: q, r, gate, sink, k, v.
        self.splits = [HEADS * HEAD_DIM, HEADS * D_REL, HEADS * HEAD_DIM, HEADS, KV_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM]
        self.qkvr = torch.cat(
            [w[n] for n in ("wq_du.weight", "wr_du.weight", "gate_attn.weight", "attn_sink_proj.weight", "wk_dv.weight", "wv_dv.weight")]
        ).contiguous()
        self.wo = w["wo_ud.weight"].contiguous()
        self.q_scale = w["q_l2_clip.scale"].contiguous()
        self.r_scale = w["rel_l2_clip.scale"].contiguous()
        self.rel_proj = shift_rel_proj(w["rel_logits_proj.proj"], self.is_local)
        if self.is_local:
            self.k_weight = w["k_sconv.weight"].squeeze(1).contiguous()
            self.v_weight = w["v_sconv.weight"].squeeze(1).contiguous()
        else:
            self.k_weight = w["k_sconv.static_w"].contiguous()
            self.v_weight = w["v_sconv.static_w"].contiguous()
            self.k_proj = w["k_sconv.weight_proj"].contiguous()
            self.v_proj = w["v_sconv.weight_proj"].contiguous()
        blocks = (history + 64 + PAGE - 1) // PAGE
        self.kv_cache = torch.zeros((blocks, KV_HEADS, PAGE, 2 * HEAD_DIM), dtype=torch.bfloat16, device=DEV)
        self.key_cache, self.value_cache = self.kv_cache.transpose(1, 2).split(HEAD_DIM, dim=-1)
        self.conv_cache = torch.zeros((blocks, KV_HEADS, PAGE, 2 * HEAD_DIM), dtype=torch.bfloat16, device=DEV)
        self.block_table = torch.arange(blocks, dtype=torch.int32, device=DEV)[None, :].contiguous()

    def project(self, xq, xk, xv):
        if self.is_local:
            assert xk is xq and xv is xq
            return list(linear(xq, self.qkvr).split(self.splits, dim=-1)) + [None, None]
        q_side, kv = sum(self.splits[:4]), self.splits[4]
        projected = linear(xq, self.qkvr[:q_side])
        k = linear(xk, self.qkvr[q_side : q_side + kv])
        v = linear(xv, self.qkvr[q_side + kv : q_side + 2 * kv])
        # Inkling2ShortConv.dynamic_taps: the K width is below the k-group dispatch.
        dk = torch.nn.functional.linear(xk, self.k_proj)
        dv = torch.nn.functional.linear(xv, self.v_proj)
        return [*projected.split(self.splits[:4], dim=-1), k, v, dk, dv]

    def inputs(self, pos: int, t: int):
        xq = gen(0, pos, t)
        if self.is_local:
            return xq, xq, xq
        return xq, gen(1, pos, t), gen(2, pos, t)

    def prologue(self, pos: int, t: int, proj):
        q, r, gate, sinks, k, v, dk, dv = proj
        positions = torch.arange(pos, pos + t, dtype=torch.int64, device=DEV)
        tau = None if self.is_local else compute_log_scaling_tau(positions, N_FLOOR, ALPHA)
        q = q.view(t, HEADS, HEAD_DIM)
        clipped_q = q.new_empty(q.shape)
        rel_logits = q.new_empty((t + 128, HEADS, EXTENT + 256))
        zeros = torch.zeros(t, dtype=torch.int32, device=DEV)
        self.cu = torch.tensor([0, t], dtype=torch.int32, device=DEV)
        self.seq_lens = torch.tensor([pos + t], dtype=torch.int32, device=DEV)
        attention_prologue(
            q,
            r.view(t, HEADS, D_REL),
            k,
            v,
            self.q_scale,
            self.r_scale,
            tau,
            self.rel_proj,
            self.k_weight,
            self.v_weight,
            dk,
            dv,
            self.conv_cache,
            positions,
            self.block_table,
            zeros,
            positions,
            zeros,
            self.key_cache,
            self.value_cache,
            positions,
            clipped_q,
            rel_logits,
            self.cu,
            self.seq_lens,
            clip_threshold=QK_CLIP,
            rel_threshold=REL_CLIP,
            norm_eps=EPS,
        )
        return clipped_q, rel_logits, tau

    def fill(self, pos: int, t: int) -> None:
        self.prologue(pos, t, self.project(*self.inputs(pos, t)))

    def call(self, out: Writer, idx: int, pos: int, t: int, flags: int) -> int:
        proj = self.project(*self.inputs(pos, t))
        q, r, gate, sinks, k, v, dk, dv = proj
        clipped_q, rel_logits, tau = self.prologue(pos, t, proj)
        output = torch.empty(gate.shape, dtype=q.dtype, device=DEV)
        splits = plan_decode_attention(
            self.is_local, num_reqs=1, max_query_len=t, num_heads=HEADS, num_kv_heads=KV_HEADS, rel_extent=EXTENT
        )
        common = dict(block_table=self.block_table, cache_seqlens=self.seq_lens, cu_seqlens_q=self.cu, max_query_len=t)
        if splits:
            rel_decode_attention(
                clipped_q,
                self.key_cache,
                self.value_cache,
                rel_logits,
                gate,
                sinks,
                output,
                num_actual_tokens=t,
                softmax_scale=HEAD_DIM**-0.5,
                is_local=self.is_local,
                num_splits=splits,
                **common,
            )
        alt = None
        if not splits or flags & F_ALT:
            o = torch.empty((t, HEADS, HEAD_DIM), dtype=torch.float32, device=DEV)
            lse = torch.empty((HEADS, t), dtype=torch.float32, device=DEV)
            rel_attention(
                clipped_q,
                self.key_cache,
                self.value_cache,
                o,
                lse,
                rel_logits,
                softmax_scale=HEAD_DIM**-0.5,
                window=EXTENT if self.is_local else 0,
                num_splits=1,
                mode=MODE_OUT_LSE,
                **common,
            )
            alt = output if not splits else torch.empty_like(output)
            gate_sink(o, gate, lse.t(), sinks, alt)
        result = linear(output, self.wo)
        torch.cuda.synchronize()

        n = f"c{idx}."
        out.add(n + "out", result)
        out.add(n + "y", output)
        if splits and alt is not None:
            out.add(n + "y_alt", alt)
        out.add(n + "q", clipped_q.reshape(t, -1))
        out.add(n + "k", self.key_cache.reshape(-1, KV_HEADS, HEAD_DIM)[pos : pos + t].reshape(t, -1))
        out.add(n + "v", self.value_cache.reshape(-1, KV_HEADS, HEAD_DIM)[pos : pos + t].reshape(t, -1))
        if tau is not None:
            out.add(n + "tau", tau)
        if flags & F_PROJ:
            names = ["pq", "pr", "pgate", "psink", "pk", "pv", "pdk", "pdv"]
            for name, p in zip(names, proj):
                if p is not None:
                    out.add(n + name, p)
        if flags & F_REL:
            # Token 0 of a call: tile_end = t, so the diagonal (distance 0) sits
            # at column pos + E + 256 - cdiv(pos + t, 128) * 128.
            diag = pos + EXTENT + 256 - -(-(pos + t) // 128) * 128
            cols = diag - torch.arange(EXTENT, device=DEV)
            out.add(n + "rel", rel_logits[0][:, cols])
        return splits


def main() -> None:
    layer_idx, path = int(sys.argv[1]), sys.argv[2]
    with safe_open(MODEL, framework="pt", device="cpu") as f:
        is_local = f"model.llm.layers.{layer_idx}.attn.k_sconv.weight" in f.keys()
    history = LOCAL_HISTORY if is_local else GLOBAL_HISTORY
    calls = LOCAL_CALLS if is_local else GLOBAL_CALLS
    layer = Layer(layer_idx, history)
    for pos in range(0, history, 16):
        layer.fill(pos, 16)
    out = Writer()
    table = []
    for idx, (pos, t, flags) in enumerate(calls):
        splits = layer.call(out, idx, pos, t, flags)
        table.append([pos, t, flags, splits])
    out.add("meta", [layer_idx, SEED, history, int(is_local)])
    out.add("calls", table)
    out.save(path)
    print(f"layer {layer_idx} ({'local' if is_local else 'global'}): {len(calls)} calls -> {path}")
    print("calls (pos, t, flags, reference splits):", table)
    print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")


main()
