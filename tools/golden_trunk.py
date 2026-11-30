#!/usr/bin/env python3
"""Expected values for the trunk kernels, produced by the reference ops.

Runs inside the reference container:
  docker exec -i inkling-2-mini python3 - < tools/golden_trunk.py
and writes raw little-endian tensors to /tmp/golden_trunk/<case>/<name>.bin
(bf16 as uint16 bit patterns, everything else fp32), which are then copied to
tests/golden/trunk/ with `docker cp`.
"""
import os

import torch
from safetensors import safe_open

from vllm.models.inkling2.nvidia.ops.attn_res import attn_res
from vllm.models.inkling2.nvidia.ops.loop import blend_rms_norm, pair_rms_norm
from vllm.models.inkling2.nvidia.ops.norm import rms_norm

OUT = "/tmp/golden_trunk"
CKPT = "/models/Inkling-2-Mini/model-00001-of-00001.safetensors"
D = 2304
dev = "cuda"
torch.manual_seed(1234)
f = safe_open(CKPT, "pt", device="cpu")


def w(name):
    return f.get_tensor("model.llm." + name).to(dev)


def save(case, **tensors):
    os.makedirs(f"{OUT}/{case}", exist_ok=True)
    for name, t in tensors.items():
        t = t.detach().contiguous().cpu()
        if t.dtype == torch.bfloat16:
            t = t.view(torch.int16)
        else:
            assert t.dtype == torch.float32, (name, t.dtype)
        t.numpy().tofile(f"{OUT}/{case}/{name}.bin")


def rows(t, std):
    return (torch.randn(t, D, device=dev) * std).to(torch.bfloat16)


for T in (5, 300):
    # RMSNorm of the embeddings entering layer 0.
    x = rows(T, 1.0)
    wn = w("layers.0.attn_norm.weight")
    save(f"rms_norm_T{T}", x=x, w=wn, out=rms_norm(x, wn, 1e-6))

    # Mix of two stored blocks and the partial (+ addend) through the q/k/v
    # input norms of global layer 5.
    stack = torch.stack([rows(T, 0.7), rows(T, 2.5)])
    last, addend = rows(T, 1.3), rows(T, 0.4)
    q3 = (w("attn_res.attn_queries.4").view(3, D) * D**-0.5).contiguous()
    n3 = torch.stack([w(f"layers.5.{s}_input_norm.weight") for s in "qkv"]).contiguous()
    save(
        f"mix_norm_T{T}",
        stack=stack,
        last=last,
        addend=addend,
        queries=q3,
        normw=n3,
        out=attn_res(stack, last, addend, q3, n3, 1e-6, True),
        out_no_addend=attn_res(stack, last, None, q3, n3, 1e-6, True),
    )

    # Loop messages: fp32 mixes of the bank's block and partial, four queries
    # in stream order (attn, k, v, mlp) for core layer 6.
    am = w("middle_cycle_cross_pass_queries").view(-1, 2, D)
    kv = w("middle_cycle_cross_pass_kv_queries").view(-1, 2, D)
    q4 = (torch.stack((am[:, 0], kv[:, 0], kv[:, 1], am[:, 1]), 1) * D**-0.5)[0].contiguous()
    bank = torch.stack([rows(T, 1.1), rows(T, 1.9)])
    messages = attn_res(bank[:1], bank[1], None, q4, None, 0.0, True)
    save(f"mix_f32_T{T}", stack=bank[:1], last=bank[1], queries=q4, out=messages)

    # Controllers of core layer 6, all four streams.
    streams = ("attn", "k", "v", "mlp")
    down = torch.stack([w(f"layers.6.controllers.{s}.down_weight") for s in streams])
    gain = torch.stack([w(f"layers.6.controllers.{s}.gain_weight") for s in streams])
    forget = torch.stack([w(f"layers.6.controllers.{s}.forget_weight") for s in streams])
    gain_forget = torch.cat([gain, forget], 1).contiguous()
    dest = attn_res(stack, last, None, q4, None, 0.0, True)
    normw = torch.stack(
        [w("layers.6.attn_norm.weight")] * 3 + [w("layers.6.mlp_norm.weight")]
    ).contiguous()
    pair = pair_rms_norm(dest, messages)
    hidden = torch.bmm(pair, down.transpose(1, 2))
    gf = torch.bmm(hidden, gain_forget.transpose(1, 2), out_dtype=torch.float32)
    out = blend_rms_norm(dest, messages, gf, normw, 1e-6)
    save(
        f"blend_T{T}",
        dest=dest,
        message=messages,
        down=down,
        gain=gain,
        forget=forget,
        normw=normw,
        hidden=hidden,
        out=out,
    )
print("done")
