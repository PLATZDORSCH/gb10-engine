#!/usr/bin/env python3
"""Records reference results of the MoE feed-forward path, stage by stage.

Runs the pure op functions of the vLLM Inkling2 implementation (the kernels a
GB10 deployment uses) on tensors loaded straight from the checkpoint, one
layer at a time, and writes one file per (layer, case).

Run it where the reference is installed, e.g. inside the serving container:
    docker exec -i inkling-2-mini python3 - /tmp/golden_moe 3 21 < tools/golden_moe.py
    docker cp inkling-2-mini:/tmp/golden_moe/. tests/golden/moe/

Arguments: OUT_DIR LAYER... ; environment INKLING_MODEL overrides the
checkpoint path.

Cases per layer:
  small   12 rows (8 pseudo-random unit-RMS rows, 4 structured ones), every
          intermediate stored: router partials, expert ids, routing weights,
          quantized input, gate/up GEMM output, quantized activation, down
          GEMM output, combined output.
  t40, t300, t2048
          pseudo-random rows that the engine regenerates itself (`gen_rows`);
          stored are all expert ids and routing weights and the combined
          output of a subset of the tokens.

File format (little endian): "MOEGOLD1", u32 count, then per entry a 64-byte
header {name[32], dtype u32 (0 u8, 1 u16, 2 i32, 3 f32), rank u32,
dims u32[4], bytes u64} followed by the data padded to 8 bytes.
"""
import json
import os
import struct
import sys

import numpy as np
import torch

from vllm.models.inkling2.nvidia.ops import activation, linear, moe, moe_sm120, mxfp8, nvfp4
from vllm.models.inkling2.nvidia.ops.trtllm_bmm import expert_plan

MODEL = os.environ.get("INKLING_MODEL", "/models/Inkling-2-Mini")
HIDDEN, INTER, EXPERTS, TOPK = 2304, 1152, 128, 8
DEV = "cuda"

# ---------------------------------------------------------------- checkpoint


class Checkpoint:
    DTYPES = {"F32": np.float32, "BF16": np.uint16, "U8": np.uint8, "F8_E4M3": np.uint8}

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            self.header = json.loads(f.read(n))
        self.base = 8 + n

    def raw(self, name):
        info = self.header[name]
        begin, end = info["data_offsets"]
        dtype = self.DTYPES[info["dtype"]]
        data = np.fromfile(self.path, dtype=dtype, count=(end - begin) // np.dtype(dtype).itemsize, offset=self.base + begin)
        return info["dtype"], torch.from_numpy(data.reshape(info["shape"]))

    def tensor(self, name):
        kind, t = self.raw(name)
        t = t.to(DEV)
        if kind == "BF16":
            t = t.view(torch.int16).view(torch.bfloat16)
        elif kind == "F8_E4M3":
            t = t.view(torch.float8_e4m3fn)
        return t


# -------------------------------------------------------------------- inputs

MASK = (1 << 64) - 1


def gen_rows(seed, t):
    """Pseudo-random bf16 rows [t, HIDDEN] with RMS about 1 (times a per-row
    power of two); reproduced bit for bit by `genRows` of src/moe_test.zig."""
    row = np.arange(t, dtype=np.uint64)[:, None]
    col = np.arange(HIDDEN, dtype=np.uint64)[None, :]
    with np.errstate(over="ignore"):
        z = (np.uint64(seed) << np.uint64(40)) + row * np.uint64(HIDDEN) + col
        z = z + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    s = np.zeros(z.shape, dtype=np.int64)
    for i in range(4):
        s += ((z >> np.uint64(16 * i)) & np.uint64(0xFFFF)).astype(np.int64)
    # Sum of four uniform 16-bit integers: standard deviation 65536 / sqrt(3).
    amp = np.array([1, 1, 0.5, 1, 2, 1, 0.25, 1], dtype=np.float32)[np.arange(t) % 8][:, None]
    v = (s - 131070).astype(np.float32) * (np.float32(2.6429157e-05) * amp)
    return torch.from_numpy(v).to(torch.bfloat16)


def small_rows():
    x = gen_rows(1, 12).float()
    cols = torch.arange(HIDDEN)
    x[8] = 0.0
    x[9] = torch.where((cols // 16) % 2 == 0, 1.0, -1.0)
    x[10, 100] = 40.0
    x[11] = torch.where((cols // 32) % 2 == 0, x[11] * 1e-3, 0.0)
    return x.to(torch.bfloat16)


# ----------------------------------------------------------------- reference


def scale_offsets(rows, cols, ncols, tile):
    """`block_scales._scale_offsets` for rows [R, 1] and cols [1, C]."""
    if tile >= 128:
        t = (rows // 128) * (ncols // 4) + cols // 4
        return t * 512 + (rows % 32) * 16 + (rows // 32 % 4) * 4 + cols % 4
    t = (rows // 8) * (ncols // 4) + cols // 4
    return t * 32 + (rows % 8) * 4 + cols % 4


def bits16(t):
    return t.contiguous().view(torch.int16).cpu().numpy().view(np.uint16)


def bytes8(t):
    return t.contiguous().view(torch.uint8).cpu().numpy()


class Layer:
    def __init__(self, ckpt, config, layer):
        p = f"model.llm.layers.{layer}.mlp."
        self.gate_w = ckpt.tensor(p + "gate.weight")
        self.gate_b = ckpt.tensor(p + "gate.bias")
        self.nvfp4 = ckpt.header[p + "experts.w13_weight"]["dtype"] == "U8"
        self.w = {}
        for name in ("w13", "w2"):
            entry = [ckpt.tensor(p + f"experts.{name}_weight"), ckpt.tensor(p + f"experts.{name}_weight_scale"), None, None]
            if self.nvfp4:
                entry[2] = ckpt.tensor(p + f"experts.{name}_weight_amax")
                entry[3] = ckpt.tensor(p + f"experts.{name}_weight_outer_scale_denominator")
            self.w[name] = entry
        self.route_scale = config["route_scale"]
        self.gate_cap = config["mlp_gate_softcap"]
        self.up_cap = config["mlp_up_softcap"]
        self.counters = torch.zeros(moe.NUM_COUNTERS, dtype=torch.int32, device=DEV)
        self.counts = torch.zeros(EXPERTS, dtype=torch.int32, device=DEV)
        self.ones = torch.ones(EXPERTS, dtype=torch.float32, device=DEV)
        self.bounds = torch.tensor([0, EXPERTS], dtype=torch.int32, device=DEV)
        self.shapes = ((2 * INTER, HIDDEN), (HIDDEN, INTER))

    def forward(self, x, full):
        """The reference forward of `Inkling2MoE` on bf16 x [T, H]; returns
        every stage indexed by (token, slot)."""
        t = x.shape[0]
        plan = expert_plan(t, TOPK, EXPERTS, self.nvfp4, self.shapes)
        m = plan.max_ctas
        w13, w13_scale, w13_amax, w13_den = self.w["w13"]
        w2, w2_scale, w2_amax, w2_den = self.w["w2"]
        routing, quantized = moe.route(
            x, self.gate_w, self.gate_b, self.counters, self.counts, TOPK, self.route_scale,
            self.bounds, plan, w13_amax, w13_den,
        )
        src2dst, gammas, rows, tiles = routing
        gate_up = moe_sm120.bmm(*quantized, w13, w13_scale, self.ones, tiles, plan, 0)
        activated = activation.swiglu_quantize(
            gate_up, gammas, self.gate_cap, self.up_cap, (rows, tiles[2 * m + 2 :], tiles[:m]), plan.tile, w2_amax, w2_den,
        )
        down = moe_sm120.bmm(*activated, w2, w2_scale, self.ones, tiles, plan, 1)
        out = moe.combine(down, src2dst, TOPK, torch.bfloat16)
        torch.cuda.synchronize()

        dst = src2dst.long()
        assert int(dst.min()) >= 0
        res = {
            "ids": tiles[:m][dst // plan.tile].view(t, TOPK).int().cpu().numpy(),
            "gammas": gammas[dst].view(t, TOPK).cpu().numpy(),
            "out": bits16(out),
        }
        if not full:
            return res

        def unswizzle(scales, ncols):
            offs = scale_offsets(dst[:, None], torch.arange(ncols, device=DEV)[None, :], ncols, plan.tile)
            return scales.view(torch.uint8).flatten()[offs]

        group = 16 if self.nvfp4 else 32
        xq_values = bytes8(quantized[0])[dst.cpu().numpy()].reshape(t, TOPK, -1)
        xq_scales = unswizzle(quantized[1], HIDDEN // group).cpu().numpy().reshape(t, TOPK, -1)
        # A token is quantized once; its eight rows are copies.
        assert (xq_values == xq_values[:, :1]).all() and (xq_scales == xq_scales[:, :1]).all()
        res["xq_values"] = xq_values[:, 0].copy()
        res["xq_scales"] = xq_scales[:, 0].copy()
        res["gate_up"] = bits16(gate_up[dst]).reshape(t, TOPK, 2 * INTER)
        res["aq_values"] = bytes8(activated[0])[dst.cpu().numpy()].reshape(t, TOPK, -1)
        res["aq_scales"] = unswizzle(activated[1], INTER // group).cpu().numpy().reshape(t, TOPK, -1)
        res["down"] = bits16(down[dst]).reshape(t, TOPK, HIDDEN)
        if self.nvfp4:
            res["row_scale13"] = quantized[2][dst].view(t, TOPK).cpu().numpy()
            res["row_scale2"] = activated[2][dst].view(t, TOPK).cpu().numpy()
            values, scales, amax = nvfp4.nvfp4_quantize(x)
            res["x_amax"] = amax.cpu().numpy()
        else:
            values, scales = mxfp8.mxfp8_quantize(x)
        # The standalone quantizer agrees with the one fused into routing.
        assert (bytes8(values) == res["xq_values"]).all() and (bytes8(scales) == res["xq_scales"]).all()
        partials = linear.k_group_partials(x, self.gate_w)
        res["partials"] = partials.cpu().numpy()
        return res


# -------------------------------------------------------------------- output

CODES = {np.dtype(np.uint8): 0, np.dtype(np.uint16): 1, np.dtype(np.int32): 2, np.dtype(np.float32): 3}


def write_case(path, entries):
    with open(path, "wb") as f:
        f.write(b"MOEGOLD1" + struct.pack("<I", len(entries)))
        for name, a in entries.items():
            a = np.ascontiguousarray(a)
            dims = list(a.shape) + [1] * (4 - a.ndim)
            f.write(struct.pack("<32sII4IQ", name.encode(), CODES[a.dtype], a.ndim, *dims, a.nbytes))
            f.write(a.tobytes() + b"\0" * (-a.nbytes % 8))
    print(f"  {os.path.basename(path)}: {os.path.getsize(path) / 1e6:.2f} MB", flush=True)


def main():
    out_dir = sys.argv[1]
    layers = [int(a) for a in sys.argv[2:]]
    os.makedirs(out_dir, exist_ok=True)
    ckpt = Checkpoint(f"{MODEL}/model-00001-of-00001.safetensors")
    with open(f"{MODEL}/config.json") as f:
        config = json.load(f)["text_config"]
    for layer_id in layers:
        layer = Layer(ckpt, config, layer_id)
        print(f"layer {layer_id}: {'nvfp4' if layer.nvfp4 else 'mxfp8'}", flush=True)

        x = small_rows().to(DEV)
        small = layer.forward(x, True)
        # A token's result does not depend on the batch it is in (which
        # changes the reference's kernels and row layout).
        for t in (1, 4, 8):
            part = layer.forward(x[:t].contiguous(), True)
            for key, value in part.items():
                same = np.array_equal(value, small[key][:, :t] if key == "partials" else small[key][:t])
                assert same, (t, key)
        mixed = layer.forward(torch.cat([x, gen_rows(2, 28).to(DEV)]), False)
        for key in ("ids", "gammas", "out"):
            diff = int((mixed[key][:12] != small[key]).sum())
            print(f"  small rows inside a batch of 40: {key} differs in {diff} elements")
        write_case(f"{out_dir}/layer{layer_id}_small.bin", {"x": bits16(x), **small})

        for seed, t in ((40, 40), (300, 300), (2048, 2048)):
            res = layer.forward(gen_rows(seed, t).to(DEV), False)
            sub = np.arange(0, t, max(1, t // 32), dtype=np.int32)
            write_case(
                f"{out_dir}/layer{layer_id}_t{t}.bin",
                {"seed": np.array([seed], dtype=np.int32), "ids": res["ids"], "gammas": res["gammas"], "out_rows": sub, "out_sub": res["out"][sub]},
            )
        del layer
        torch.cuda.empty_cache()
    print("peak GPU MiB", torch.cuda.max_memory_allocated() >> 20)


if __name__ == "__main__":
    main()
