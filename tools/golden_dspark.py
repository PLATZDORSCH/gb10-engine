#!/usr/bin/env python3
"""Expected values for the DSpark drafter, produced by the reference ops.

Runs inside the reference container:
  docker exec -i inkling-2-mini python3 - < tools/golden_dspark.py
and writes raw little-endian tensors to /tmp/golden_dspark/<case>/<name>.bin
(bf16 as uint16 bit patterns, fp32, int32), which are then copied to
tests/golden/dspark/ with `docker cp`. The full-vocabulary draft logits go to
/tmp/golden_dspark_full/<case>/q_full.bin (too large for the repository; the
test compares them when the file is present next to the other files).

The drafter module itself is not instantiated (it needs a vLLM engine
config, paged KV-cache managers and a scheduler). The script follows
`Inkling2DSparkModel` / `Inkling2DSparkSpeculator` line by line and calls the
same functions the module calls for every numeric step: `mix_rmsnorm`,
`linear`, FlashInfer `rmsnorm` / `fused_add_rmsnorm`, `qk_norm_rope_`,
`rope_`, `block_decode_attention`, `silu_and_mul`, `torch.addmm`,
`markov_gate`, `add_softcap`, `greedy_argmax`, `gumbel_sample`.
"""
import os

import numpy as np
import torch
from flashinfer.norm import fused_add_rmsnorm, rmsnorm
from safetensors import safe_open

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.models.inkling2.nvidia.ops.attention import (
    block_decode_attention,
    plan_decode_attention,
)
from vllm.models.inkling2.nvidia.ops.dspark import (
    add_softcap,
    markov_gate,
    mix_rmsnorm,
    qk_norm_rope_,
    rope_,
    silu_and_mul,
)
from vllm.models.inkling2.nvidia.ops.linear import linear
from vllm.models.inkling2.nvidia.ops.norm import rms_norm
from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

OUT = "/tmp/golden_dspark"
FULL = "/tmp/golden_dspark_full"
DIR = "/models/Inkling-2-Mini"
D, HEADS, KV_HEADS, HD, RANK = 2304, 24, 8, 128, 256
BLOCK, WINDOW, VOCAB, PADDED = 8, 1024, 200058, 201024
LOCAL = (0, 2)
EPS, SOFTCAP = 1e-6, 30.0
PAGE = 16
dev = "cuda"

mtp = safe_open(f"{DIR}/mtp.safetensors", "pt", device="cpu")
tgt = safe_open(f"{DIR}/model-00001-of-00001.safetensors", "pt", device="cpu")
W = {k: mtp.get_tensor(k).to(dev) for k in mtp.keys()}


# Stage recordings kept per detail level (the repository holds a few MB):
# 2 = every stage, 1 = without the widest ones, 0 = inputs to and outputs of
# the Markov head only.
WIDE = ("act_", "qkv_raw_")
STAGES = ("h_in_", "qkv_", "attn_", "o_", "h_post_", "mlp_", "mix_", "x_embed", "residual")


def keep(name, detail):
    if name.startswith(WIDE):
        return detail >= 2
    if name.startswith(STAGES):
        return detail >= 1
    return True


def save(case, detail=2, **tensors):
    os.makedirs(f"{OUT}/{case}", exist_ok=True)
    for name, t in tensors.items():
        if not keep(name, detail):
            continue
        t = t.detach().contiguous().cpu()
        if t.dtype == torch.bfloat16:
            t = t.view(torch.int16)
        elif t.dtype == torch.int64:
            t = t.to(torch.int32)
        else:
            assert t.dtype in (torch.float32, torch.int32), (name, t.dtype)
        t.numpy().tofile(f"{OUT}/{case}/{name}.bin")


def fmix32(h):
    h = h.astype(np.uint32)
    h ^= h >> 16
    h *= np.uint32(0x85EBCA6B)
    h ^= h >> 13
    h *= np.uint32(0xC2B2AE35)
    h ^= h >> 16
    return h


TAP_SCALE = (1.0 / 128, 1.0 / 64, 1.0 / 32, 1.0 / 64)


def make_taps(first, count, seed):
    """Synthetic target features [count, 4, D]: an integer hash of
    (seed, position, tap, column) mapped to a multiple of the tap's step in
    [-128, 127] steps, exactly representable in bf16. The engine test builds
    the same values."""
    pos = np.arange(first, first + count, dtype=np.uint32)[:, None, None]
    tap = np.arange(4, dtype=np.uint32)[None, :, None]
    col = np.arange(D, dtype=np.uint32)[None, None, :]
    with np.errstate(over="ignore"):
        h = fmix32((pos * np.uint32(4) + tap) * np.uint32(D) + col + np.uint32(seed) * np.uint32(0x9E3779B9))
    v = (h & np.uint32(0xFF)).astype(np.float32) - 128.0
    v = v * np.array(TAP_SCALE, dtype=np.float32)[None, :, None]
    return torch.from_numpy(v).to(dev).to(torch.bfloat16)


# ---- derived weights (refresh_derived_weights) ----
fuse_alpha = torch.softmax(W["fuse_weight"].float(), dim=-1)
rnn_bias = W["markov_head.rnn_proj.bias"].float()
fold_weight = torch.empty((PADDED, RANK), dtype=torch.bfloat16, device=dev)
fold_bias = torch.empty((PADDED,), dtype=torch.bfloat16, device=dev)
projection = W["markov_head.hidden_out.weight"].double()
hidden_out_bias = W["markov_head.hidden_out.bias"].double()
unembed = tgt.get_slice("model.llm.unembed.weight")
for start in range(0, PADDED, 4096):
    head = unembed[start : start + 4096].to(dev).double()
    fold_weight[start : start + 4096].copy_(head @ projection)
    fold_bias[start : start + 4096].copy_(head @ hidden_out_bias)
    del head
embed_norm_w = tgt.get_tensor("model.llm.embed_norm.weight").to(dev)
embed = tgt.get_slice("model.llm.embed.weight")
with set_current_vllm_config(VllmConfig()):
    rope = get_rope(
        HD,
        max_position=1 << 17,
        rope_parameters={"rope_type": "default", "rope_theta": 1e6},
        dtype=torch.float32,
    )
cos_sin = rope.cos_sin_cache.to(dev)
ROPE_ROWS = [0, 1, 2, 3, 7, 100, 1023, 1024, 4097, 32767, 65535, 131071]
save(
    "derived",
    fuse_alpha=fuse_alpha,
    fold_bias=fold_bias[::16],
    fold_weight=fold_weight[::1009],
    cos_sin=cos_sin[ROPE_ROWS],
)


def base_logits_of(hidden):
    """`compute_base_logits`: bf16 `linear` against the whole output head."""
    parts = []
    step = 32768
    for start in range(0, PADDED, step):
        parts.append(linear(hidden, unembed[start : start + step].to(dev)))
    return torch.cat(parts, dim=-1)


def run_case(name, context_len, anchor, taps_seed, temperature, seed, detail):
    C, P = context_len, context_len
    L = len([k for k in W if k.endswith("input_layernorm.weight")])
    pages = (C + BLOCK + PAGE - 1) // PAGE + 1
    block_table = torch.arange(pages, dtype=torch.int32, device=dev).view(1, pages)
    key_cache = [torch.zeros((pages, PAGE, KV_HEADS, HD), dtype=torch.bfloat16, device=dev) for _ in range(L)]
    value_cache = [torch.zeros_like(k) for k in key_cache]
    out = {}

    # ---- precompute_and_store_context_kv, in prefill-sized chunks ----
    sel = list(range(8)) + list(range(C - 8, C))
    step = 512
    for start in range(0, C, step):
        count = min(step, C - start)
        feats = make_taps(start, count, taps_seed)
        positions = torch.arange(start, start + count, device=dev)
        for i in range(L):
            p = f"layers.{i}."
            context = mix_rmsnorm(feats, fuse_alpha[i], W[p + "dflare_norm.weight"], EPS)
            w_ctx = torch.cat([W[p + "self_attn.k_proj_ctx.weight"], W[p + "self_attn.v_proj_ctx.weight"]])
            k, v = linear(context, w_ctx).split([KV_HEADS * HD, KV_HEADS * HD], -1)
            k = rmsnorm(k.reshape(-1, HD), W[p + "self_attn.k_norm_ctx.weight"], EPS)
            k = k.view(-1, KV_HEADS, HD)
            rope_(k, positions, cos_sin)
            key_cache[i].view(-1, KV_HEADS, HD)[start : start + count] = k
            value_cache[i].view(-1, KV_HEADS, HD)[start : start + count] = v.view(-1, KV_HEADS, HD)
            if start == 0:
                out[f"mix_{i}"] = context[:8].clone()
    for i in range(L):
        out[f"ctx_k_{i}"] = key_cache[i].view(-1, KV_HEADS, HD)[sel].clone()
        out[f"ctx_v_{i}"] = value_cache[i].view(-1, KV_HEADS, HD)[sel].clone()
    # compute_f_rnn on the last committed position.
    f_rnn = mix_rmsnorm(make_taps(C - 1, 1, taps_seed), fuse_alpha[-1], W["markov_head.dflare_norm.weight"], EPS)
    out["f_rnn"] = f_rnn

    # ---- the draft block (Inkling2DSparkDecoder.forward) ----
    positions = torch.arange(P, P + BLOCK, device=dev)
    x = W["mask_embed"].expand(1, BLOCK, -1).clone()
    x[:, 0] = rms_norm(embed[anchor : anchor + 1].to(dev), embed_norm_w, EPS)
    x = x.view(-1, D)
    out["x_embed"] = x.clone()
    residual = None
    seq_lens = torch.tensor([P + BLOCK], dtype=torch.int32, device=dev)
    cu_q = torch.tensor([0, BLOCK], dtype=torch.int32, device=dev)
    for i in range(L):
        p = f"layers.{i}."
        local = i in LOCAL
        if residual is None:
            residual = x
            x = rmsnorm(x, W[p + "input_layernorm.weight"], EPS)
        else:
            fused_add_rmsnorm(x, residual, W[p + "input_layernorm.weight"], EPS)
        out[f"h_in_{i}"] = x.clone()
        qkv_w = torch.cat([W[p + f"self_attn.{n}_proj.weight"] for n in "qkv"])
        qkv = linear(x, qkv_w)
        out[f"qkv_raw_{i}"] = qkv.clone()
        qk_norm_rope_(
            qkv, positions, W[p + "self_attn.q_norm.weight"], W[p + "self_attn.k_norm.weight"], cos_sin, HEADS, KV_HEADS, EPS
        )
        out[f"qkv_{i}"] = qkv.clone()
        q, k, v = qkv.split([HEADS * HD, KV_HEADS * HD, KV_HEADS * HD], dim=-1)
        key_cache[i].view(-1, KV_HEADS, HD)[P : P + BLOCK] = k.reshape(-1, KV_HEADS, HD)
        value_cache[i].view(-1, KV_HEADS, HD)[P : P + BLOCK] = v.reshape(-1, KV_HEADS, HD)
        attn = q.new_zeros((BLOCK, HEADS * HD))
        window = WINDOW + BLOCK if local else 0
        splits = max(1, plan_decode_attention(local, 1, BLOCK, HEADS, KV_HEADS, window))
        block_decode_attention(
            q.reshape(BLOCK, HEADS, HD).contiguous(),
            key_cache[i],
            value_cache[i],
            attn,
            block_table=block_table,
            cache_seqlens=seq_lens,
            cu_seqlens_q=cu_q,
            block=BLOCK,
            window=window,
            num_splits=splits,
        )
        out[f"attn_{i}"] = attn.clone()
        x = linear(attn, W[p + "self_attn.o_proj.weight"])
        out[f"o_{i}"] = x.clone()
        fused_add_rmsnorm(x, residual, W[p + "post_attention_layernorm.weight"], EPS)
        out[f"h_post_{i}"] = x.clone()
        gate_up = torch.cat([W[p + "mlp.gate_proj.weight"], W[p + "mlp.up_proj.weight"]])
        act = silu_and_mul(linear(x, gate_up))
        out[f"act_{i}"] = act.clone()
        x = linear(act, W[p + "mlp.down_proj.weight"])
        out[f"mlp_{i}"] = x.clone()
    fused_add_rmsnorm(x, residual, W["norm.weight"], EPS)
    out["h_final"] = x.clone()
    out["residual"] = residual.clone()

    # ---- Inkling2DSparkSpeculator._sample_sequential ----
    n_spec = BLOCK - 1
    hidden = x[1:].contiguous()
    base_logits = base_logits_of(hidden)
    rnn_w = W["markov_head.rnn_proj.weight"]
    inputs = torch.cat([hidden, f_rnn.expand_as(hidden)], dim=-1)
    context = torch.addmm(rnn_bias, inputs, rnn_w[:, 2 * RANK :].T, out_dtype=torch.float32)
    out["rnn_context"] = context.clone()
    state = hidden.new_zeros(1, RANK)
    prev = torch.tensor([anchor], device=dev)
    temp = torch.tensor([temperature], dtype=torch.float32, device=dev)
    seeds = torch.tensor([seed], dtype=torch.int64, device=dev)
    idx_map = torch.zeros(1, dtype=torch.int32, device=dev)
    cache = torch.zeros((1, n_spec, VOCAB), dtype=torch.bfloat16, device=dev)
    cols = torch.arange(n_spec, dtype=torch.int32, device=dev)
    raws, states, latents, tokens, logit_rows, biases = [], [], [], [], [], []
    for i in range(n_spec):
        step_in = torch.cat([state, W["markov_head.markov_w1.weight"][prev]], dim=-1)
        raw = torch.addmm(context[i : i + 1], step_in, rnn_w[:, : 2 * RANK].T, out_dtype=torch.float32)
        state, latent = markov_gate(raw, state)
        bias = torch.addmm(fold_bias, latent, fold_weight.T)
        logits = add_softcap(base_logits[i : i + 1], bias, SOFTCAP)[:, :VOCAB]
        if temperature == 0.0:
            prev = greedy_argmax(logits)
        else:
            # sample_pos - 1 = the position before the sampled token.
            pos = torch.tensor([P + i], dtype=torch.int64, device=dev)
            prev = gumbel_sample(
                logits,
                idx_map,
                temp,
                seeds,
                pos,
                apply_temperature=True,
                is_drafting=True,
                logits_cache=cache,
                logits_cache_col=cols[i],
            )
        raws.append(raw)
        states.append(state)
        latents.append(latent)
        biases.append(bias[:, :VOCAB])
        logit_rows.append(logits)
        tokens.append(prev)
    q = torch.cat(logit_rows)
    top = q.float().topk(32, dim=-1)
    out.update(
        base_sub=base_logits[:, :VOCAB:97],
        rnn_raw=torch.cat(raws),
        rnn_state=torch.cat(states),
        rnn_latent=torch.cat(latents),
        bias_sub=torch.cat(biases)[:, ::97],
        q_sub=q[:, ::97],
        q_top_values=top.values,
        q_top_ids=top.indices,
        tokens=torch.cat(tokens),
    )
    save(name, detail, **out)
    os.makedirs(f"{FULL}/{name}", exist_ok=True)
    q.contiguous().cpu().view(torch.int16).numpy().tofile(f"{FULL}/{name}/q_full.bin")
    print(name, "tokens", torch.cat(tokens).tolist(), "top1 logit", top.values[:, 0].tolist())


# The engine test (src/dspark_test.zig) lists the same cases.
run_case("ctx40_greedy", 40, 1000, 1, 0.0, 0, 1)
run_case("ctx1500_greedy", 1500, 31337, 2, 0.0, 0, 2)
run_case("ctx3000_t08", 3000, 150000, 3, 0.8, 1234567890123, 0)
run_case("ctx700_t10", 700, 77, 4, 1.0, 42, 0)
print("done")
