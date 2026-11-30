#!/usr/bin/env python3
"""Checksums of every tensor of a GGUF file, as printed by
`gb10-engine gguf <file> --sums`: wrapping 64-bit sum of the
little-endian u32 words of the tensor bytes (zero padded).

    python -I tools/gguf_sums.py <gguf-py dir> <file.gguf>
"""
import sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import gguf

r = gguf.GGUFReader(sys.argv[2])
for t in r.tensors:
    b = np.ascontiguousarray(t.data).view(np.uint8).reshape(-1)
    pad = (-len(b)) % 4
    if pad:
        b = np.concatenate([b, np.zeros(pad, np.uint8)])
    s = int(b.view('<u4').astype(np.uint64).sum(dtype=np.uint64))
    print(f"sum {t.name} {s}")
