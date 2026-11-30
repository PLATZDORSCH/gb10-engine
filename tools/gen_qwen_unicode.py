#!/usr/bin/env python3
"""Generate src/tokenizer/qwen_unicode.zig: the Unicode data behind the NFC
normalizer that Qwen3.5's tokenizer applies before pre-tokenization.

Everything is taken from the reference normalizers in `tokenizers` (NFD and
NFC), so the tables track the Unicode version of the reference and not that
of Python's `unicodedata`:

  * canonical combining classes, found by observing how the reference
    reorders a mark against anchor marks of every known class;
  * full canonical decompositions (Hangul syllables are left to the
    algorithm);
  * primary composition pairs (a, b) -> c, derived from the decompositions of
    the characters that NFC leaves alone;
  * the code points that can change under NFC, so that text without any of
    them skips the normalizer.

Usage: python tools/gen_qwen_unicode.py [output.zig]
"""
import sys
import unicodedata

import tokenizers
from tokenizers import normalizers

NFD = normalizers.NFD()
NFC = normalizers.NFC()

HANGUL_S = range(0xAC00, 0xAC00 + 11172)
JAMO_L = range(0x1100, 0x1100 + 19)
JAMO_V = range(0x1161, 0x1161 + 21)
JAMO_T = range(0x11A8, 0x11A8 + 27)


def scalars():
    for cp in range(0x110000):
        if not 0xD800 <= cp <= 0xDFFF:
            yield cp


def nfd(s: str) -> str:
    return NFD.normalize_str(s)


def nfc(s: str) -> str:
    return NFC.normalize_str(s)


def combining_classes(candidates):
    """ccc of every candidate, from the reference's reordering behaviour.

    For marks x and y with ccc(x) > ccc(y) > 0 the sequence x y is reordered to
    y x. With anchors of every known class this gives, per candidate c: the
    anchors it is smaller than (anchor c reorders) and larger than (c anchor
    reorders); the class is the anchor class it neither precedes nor follows.
    """
    known_py = sorted({unicodedata.combining(chr(c)) for c in scalars()} - {0})
    # Anchors: for each class, a character the reference agrees has a class
    # above every earlier anchor's. (The reference's Unicode data can be older
    # than Python's, so a class Python knows may be missing from it.)
    anchor = {}
    for v in known_py:
        for c in scalars():
            if unicodedata.combining(chr(c)) != v or nfd(chr(c)) != chr(c):
                continue
            a = chr(c)
            if all(nfd("a" + a + anchor[u]) == "a" + anchor[u] + a for u in anchor):
                anchor[v] = a
                break
    known = sorted(anchor)
    print("combining classes known to the reference: %d of %d in unicodedata" % (len(known), len(known_py)), file=sys.stderr)
    result = {}
    for c in candidates:
        ch = chr(c)
        same = [v for v in known if anchor[v] == ch]
        if same:
            result[c] = same[0]
            continue
        smaller = [v for v in known if nfd("a" + anchor[v] + ch) == "a" + ch + anchor[v]]  # v > ccc(c) > 0
        larger = [v for v in known if nfd("a" + ch + anchor[v]) == "a" + anchor[v] + ch]  # ccc(c) > v > 0
        if not smaller and not larger:
            continue  # class 0
        # Classes strictly below ccc(c) are in `larger`; the first anchor not
        # below it is the candidate's own class, or a smaller one above it.
        below = max(larger) if larger else 0
        above = min(smaller) if smaller else 256
        equal = [v for v in known if below < v < above]
        if len(equal) != 1:
            raise SystemExit("cannot place U+%04X: below %d above %d" % (c, below, above))
        result[c] = equal[0]
    return result


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "src/tokenizer/qwen_unicode.zig"

    # Candidates for a non-zero combining class: marks and anything the
    # reference's Unicode data (14.0 in Python) knows as combining.
    candidates = set()
    for c in scalars():
        cat = unicodedata.category(chr(c))
        if cat[0] == "M" or unicodedata.combining(chr(c)):
            candidates.add(c)
    # Characters newer than Python's data: assigned in the reference, unknown
    # to Python. Any of them could be a mark, so probe them all.
    probes = [chr(0x0334), chr(0x0316), chr(0x0300)]  # classes 1, 220, 230: every class differs from one of them
    for c in scalars():
        if unicodedata.category(chr(c)) == "Cn" and c >= 0x300:
            ch = chr(c)
            if any(nfd("a" + p + ch) != "a" + p + ch or nfd("a" + ch + p) != "a" + ch + p for p in probes):
                candidates.add(c)
    ccc = combining_classes(sorted(candidates))
    # Cross-check with Python's table where both know the character.
    diffs = [c for c in ccc if unicodedata.category(chr(c)) != "Cn" and unicodedata.combining(chr(c)) != ccc[c]]
    print("ccc: %d marks with a class, %d differ from unicodedata" % (len(ccc), len(diffs)), file=sys.stderr)

    # Decompositions and composition pairs.
    decomp = {}
    pairs = {}
    excluded = set()
    for c in scalars():
        if c in HANGUL_S:
            continue
        ch = chr(c)
        d = nfd(ch)
        if d != ch:
            decomp[c] = [ord(x) for x in d]
        n = nfc(ch)
        if n != ch:
            excluded.add(c)  # composition exclusion, singleton or non-starter decomposition
    for c, d in decomp.items():
        if c in excluded or len(d) < 2:
            continue
        a = nfc("".join(map(chr, d[:-1])))
        b = chr(d[-1])
        if len(a) != 1:
            raise SystemExit("U+%04X: prefix does not recompose to one character" % c)
        if nfc(a + b) != chr(c):
            raise SystemExit("U+%04X: pair does not compose back" % c)
        if (ord(a), ord(b)) in pairs:
            raise SystemExit("duplicate pair for U+%04X" % c)
        pairs[(ord(a), ord(b))] = c

    seconds = {b for (_, b) in pairs}
    needs = set(excluded) | seconds | set(ccc) | set(JAMO_V) | set(JAMO_T)
    needs |= {c for c in decomp if c in HANGUL_S}
    assert min(needs) >= 0x300, hex(min(needs))
    # The Hangul syllable block composes/decomposes algorithmically.
    needs |= set(HANGUL_S)
    first_low = min(needs)
    print("decompositions %d, pairs %d, may-change code points %d (lowest U+%04X)" % (len(decomp), len(pairs), len(needs), first_low), file=sys.stderr)

    def ranges(cps, key=None):
        cps = sorted(cps)
        out = []
        for c in cps:
            k = key(c) if key else 0
            if out and out[-1][1] + 1 == c and out[-1][2] == k:
                out[-1][1] = c
            else:
                out.append([c, c, k])
        return out

    with open(out_path, "w") as f:
        f.write("//! Generated by tools/gen_qwen_unicode.py from the reference normalizers\n")
        f.write("//! (tokenizers %s). Do not edit by hand.\n//!\n" % tokenizers.__version__)
        f.write("//! Data for the NFC normalizer: %d combining classes, %d decompositions,\n" % (len(ccc), len(decomp)))
        f.write("//! %d composition pairs.\n\n" % len(pairs))
        f.write("pub const CccRange = struct { first: u21, last: u21, class: u8 };\n")
        f.write("pub const Range = struct { first: u21, last: u21 };\n")
        f.write("pub const Decomposition = struct { cp: u21, offset: u32, len: u8 };\n")
        f.write("pub const Pair = struct { first: u21, second: u21, composed: u21 };\n\n")

        f.write("/// Sorted ranges of code points with a non-zero canonical combining class.\n")
        f.write("pub const combining = [_]CccRange{\n")
        for a, b, k in ranges(ccc, lambda c: ccc[c]):
            f.write("    .{ .first = 0x%04X, .last = 0x%04X, .class = %d },\n" % (a, b, k))
        f.write("};\n\n")

        f.write("/// Sorted ranges of the code points NFC can change or take part in changing:\n")
        f.write("/// text made only of other code points is already normalized.\n")
        f.write("pub const may_change = [_]Range{\n")
        for a, b, _ in ranges(needs):
            f.write("    .{ .first = 0x%04X, .last = 0x%04X },\n" % (a, b))
        f.write("};\n\n")

        f.write("/// Sorted by code point; `offset`/`len` index `decomposition_pool`.\n")
        f.write("pub const decompositions = [_]Decomposition{\n")
        pool = []
        for c in sorted(decomp):
            f.write("    .{ .cp = 0x%04X, .offset = %d, .len = %d },\n" % (c, len(pool), len(decomp[c])))
            pool.extend(decomp[c])
        f.write("};\n\n")
        f.write("/// Full canonical decompositions in canonical order, concatenated.\n")
        f.write("pub const decomposition_pool = [_]u21{\n")
        for i in range(0, len(pool), 12):
            f.write("    " + ", ".join("0x%04X" % x for x in pool[i : i + 12]) + ",\n")
        f.write("};\n\n")

        f.write("/// Sorted by (first, second).\n")
        f.write("pub const compositions = [_]Pair{\n")
        for (a, b), c in sorted(pairs.items()):
            f.write("    .{ .first = 0x%04X, .second = 0x%04X, .composed = 0x%04X },\n" % (a, b, c))
        f.write("};\n")


if __name__ == "__main__":
    main()
