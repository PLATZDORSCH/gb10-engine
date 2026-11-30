#!/usr/bin/env python3
"""Compares per-visit tensor dumps of the engine (`check --dump DIR`) with dumps
of the instrumented reference (files named v<visit>_<name>.<dtype>.<shape>.bin).

Usage: compare_dumps.py REF_CALL_DIR OUR_DIR
Prints, per visit and tensor, the share of bit-identical values and the error
relative to the tensor's RMS.
"""
import os
import re
import sys

import numpy as np

ref_dir, our_dir = sys.argv[1], sys.argv[2]


def load(path, kind):
    if kind == "bf16":
        return (np.fromfile(path, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    return np.fromfile(path, dtype=np.float32)


rows = []
for f in sorted(os.listdir(ref_dir)):
    m = re.match(r"v(\d+)_(\w+)\.(bf16|float32)\.([\dx]+)\.bin", f)
    if not m:
        continue
    visit, name, kind, shape = int(m[1]), m[2], m[3], [int(x) for x in m[4].split("x")]
    ref = load(f"{ref_dir}/{f}", kind)
    if name == "attn_in":
        ref = ref.reshape(shape)
        parts = [(f"attn_in{j}", ref[j].ravel()) for j in range(shape[0])]
    elif name in ("mlp_in", "next_in"):
        parts = [(name, ref.reshape(shape)[0].ravel())] if name == "mlp_in" else []
    else:
        parts = [(name, ref)]
    for pname, r in parts:
        p = f"{our_dir}/v{visit:02d}_{pname}.bin"
        if not os.path.exists(p):
            continue
        o = load(p, kind)
        if o.size != r.size:
            rows.append((visit, pname, "size mismatch %d vs %d" % (o.size, r.size)))
            continue
        rms = float(np.sqrt((r.astype(np.float64) ** 2).mean())) or 1.0
        err = np.abs(o - r)
        rows.append((visit, pname, "exact %6.2f%%  mean err/rms %.2e  max err/rms %.2e  rms %.3g" % (100 * (o == r).mean(), err.mean() / rms, err.max() / rms, rms)))
for visit, name, text in rows:
    print(f"v{visit:02d} {name:<13} {text}")
