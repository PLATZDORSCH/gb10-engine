#!/usr/bin/env python3
"""Generate tokenizer golden data from the reference tokenizer (HF `tokenizers`
on the model's tokenizer.json).

  tests/golden/tok_cases.bin   torture cases, the model README, random fuzz
  tests/golden/tok_sweep.bin   a representative subset of the code-point sweep
  with --full <dir>:           <dir>/tok_sweep_full.bin (every Unicode scalar
                               value) and <dir>/tok_fuzz_full.bin (large fuzz)

File formats (all integers are LEB128 varints):
  cases: "TKG1", then records until EOF:
         mode byte (0 = plain text, 1 = special tokens recognised),
         text length, text bytes, id count, ids
  sweep: "TKS1", context count, then per context prefix length, prefix,
         suffix length, suffix; then records until EOF:
         code point, and per context: id count, ids
         (the encoded text is prefix + code point + suffix)

Usage: python tools/gen_tokenizer_golden.py [--model-dir DIR] [--full OUTDIR]
"""
import argparse
import os
import random
import re

from tokenizers import Tokenizer

SWEEP_CONTEXTS = [("a", "a"), ("A", ""), (" ", ""), ("a'", " ")]


def varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


class Reference:
    def __init__(self, model_dir: str):
        path = os.path.join(model_dir, "tokenizer.json")
        self.special = Tokenizer.from_file(path)
        self.plain = Tokenizer.from_file(path)
        # Plain mode: special-token literals are ordinary text.
        self.plain.encode_special_tokens = True
        self.special_literals = [
            t.content for t in self.special.get_added_tokens_decoder().values()
        ]

    def encode(self, texts, mode=0):
        tok = self.special if mode else self.plain
        out = []
        for i in range(0, len(texts), 20000):
            out.extend(e.ids for e in tok.encode_batch(texts[i : i + 20000], add_special_tokens=False))
        return out


def write_cases(path, ref, cases):
    """cases: list of (mode, text)."""
    with open(path, "wb") as f:
        f.write(b"TKG1")
        for mode in (0, 1):
            texts = [t for m, t in cases if m == mode]
            for text, ids in zip(texts, ref.encode(texts, mode)):
                raw = text.encode("utf-8")
                f.write(bytes([mode]) + varint(len(raw)) + raw + varint(len(ids)))
                f.write(b"".join(varint(i) for i in ids))
    print(path, len(cases), "cases", os.path.getsize(path), "bytes")


def write_sweep(path, ref, cps):
    per_ctx = []
    for prefix, suffix in SWEEP_CONTEXTS:
        per_ctx.append(ref.encode([prefix + chr(c) + suffix for c in cps]))
    with open(path, "wb") as f:
        f.write(b"TKS1" + varint(len(SWEEP_CONTEXTS)))
        for prefix, suffix in SWEEP_CONTEXTS:
            p, s = prefix.encode(), suffix.encode()
            f.write(varint(len(p)) + p + varint(len(s)) + s)
        for i, cp in enumerate(cps):
            rec = bytearray(varint(cp))
            for ctx in per_ctx:
                rec += varint(len(ctx[i]))
                for t in ctx[i]:
                    rec += varint(t)
            f.write(rec)
    print(path, len(cps), "code points", os.path.getsize(path), "bytes")


def scalars():
    return [c for c in range(0x110000) if not 0xD800 <= c <= 0xDFFF]


def class_boundaries(zig_table: str):
    """Code points at the edges of every class range of the generated table."""
    out = set()
    for m in re.finditer(r"\.first = 0x([0-9A-F]+), \.last = 0x([0-9A-F]+)", open(zig_table).read()):
        a, b = int(m.group(1), 16), int(m.group(2), 16)
        out.update((a - 1, a, b, b + 1))
    return {c for c in out if 0 <= c < 0x110000 and not 0xD800 <= c <= 0xDFFF}


TORTURE = [
    "", " ", "  ", "   ", "\n", "\n\n", " \n", "\n ", " \n ", "\r\n", "\r\n\r\n", "\t", "\t\t", " \t\n",
    "a", "a ", " a", "a  b", "a   b", "a\nb", "a\n\nb", "a \n b", "a\r\nb", "a\t\tb", "a \t b",
    "hello world", "Hello World", "HELLO WORLD", "helloWorld", "HelloWorld", "HTTPServer", "getHTTPResponse",
    "don't", "DON'T", "Don'T", "I'm", "I'M", "we'll", "WE'LL", "they're", "THEY'RE", "you've", "YOU'VE",
    "he'd", "HE'D", "it's", "IT'S", "it'S", "it'ſ", "it'ſx", "'s", "'t", "x's'", "a'sb", "a'tt", "a'r", "a're're",
    "a'l", "a'll", "a'lll", "a'v", "a've", "a'm", "a'd", "o'clock", "rock'n'roll", "'tis", "''", "a''s",
    "0", "12", "123", "1234", "12345", "123456", "1234567", "1 2 3", "1,234,567.89", "3.14159", "1e10", "0x1F",
    "2024-01-15", "12:34:56", "v1.2.3", "١٢٣٤٥", "一二三123", "①②③④", "½⅓¼¾", "x²y³",
    "!", "!!", "!!!", "...", "?!", " !", "  !", "! ", "a!b", "a/b", "a//b", "http://example.com/a/b?c=d&e=f#g",
    "/", "//", "///", "/\n", "//\n//", "/* c */", "a/\n/b", "\\n\\t", "foo();\n\nbar();\r\n", "x = y / z;",
    "#include <stdio.h>\nint main(void) {\n\treturn 0;\n}\n", "def f(x):\n    return x  # c\n\n\n",
    "{\"a\":1,\"b\":[true,false,null],\"c\":{\"d\":\"e\"}}", "<|", "|>", "<|x|>", "< |endoftext| >",
    "trailing space ", "trailing spaces   ", "trailing newline\n", "trailing newlines\n\n\n", "   leading",
    "\n\nleading", "mixed \t\n\r whitespace", "nbsp here", " ", "  ", "a b", "a b",
    "a　b", "a\u0085b", "a​b", "a​​b", "a﻿b", "﻿", "a  b", "x   y",
    "\x0b", "\x0c", "a\x0bb", "a\x0c\x0cb", "\x1c\x1d\x1e\x1f", "a\x00b", "\x00", "\x7f",
    "naïve café", "NAÏVE CAFÉ", "é", "É", "á̂b", "́", " ́", "́́",
    "́a", "a ́", "1́", "!́", "\ń", "ǅ", "ǅa", "aǅ", "ǅǅ", "ʰ", "aʰ", "Aʰ", "ʰa", "ʰA",
    "ßS", "straße", "STRASSE", "İstanbul", "ıi", "ǆǅǄ", "ᾈ", "ᾈa",
    "中文", "中文测试。", "日本語のテキスト", "한국어 텍스트", "中a文B", "A中", "中A", "中'sa", "ひらがなカタカナ漢字",
    "Привет, мир!", "ПРИВЕТ", "приветМир", "Ελληνικά", "العربية", "עברית", "हिन्दी", "ไทย", "ქართული",
    "مرحبا بالعالم", "שלום עולם", "नमस्ते दुनिया", "สวัสดีชาวโลก", "Xin chào thế giới", "Tiếng Việt",
    "😀", "😀😀", "👍🏽", "👨‍👩‍👧‍👦", "🇩🇪", "a😀b", " 😀", "😀 ", "😀\n", "1️⃣", "✔️", "™®©",
    "𝕳𝖊𝖑𝖑𝖔", "𝟏𝟐𝟑𝟒", "𐍈", "\U0010ffff", "\U000e0041", "a\U000e0041",
    "$100", "€1.000,50", "50%", "#hashtag", "@user", "a_b_c", "a-b-c", "a.b.c", "a+b=c", "x*y", "`code`",
    "```python\nprint('hi')\n```", "**bold** _it_", "- item\n- item\n", "1. one\n2. two\n", "> quote\n",
    "a" * 50, "a" * 200, "ab" * 150, " " * 50, "\n" * 50, "!" * 50, "9" * 50, "aA" * 60, "Aa" * 60, "é" * 120,
    "中" * 150, "😀" * 40, "/" * 50, "a/" * 50, "́" * 120, "abcdefghijklmnopqrstuvwxyz" * 8,
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ" * 8, "Pneumonoultramicroscopicsilicovolcanoconiosis" * 4,
    "x" * 97, "x" * 96, "x" * 95, "qzj" * 40, "ZQJ" * 40,
]


def fuzz_cases(ref, rng, count):
    words = ("the of and to in is you that it he was for on are as with his they I at be this have from or one had by "
             "word but not what all were we when your can said there use an each which she do how their if will up "
             "other about out many then them these so some her would make like him into time has look two more write "
             "go see number no way could people my than first water been call who oil its now find long down day did "
             "get come made may part Hello World API JSON HTTP GPU Zig vLLM don't it's we'll I'm they're you've he'd").split()
    scripts = [
        (0x00C0, 0x024F), (0x0370, 0x03FF), (0x0400, 0x04FF), (0x0530, 0x058F), (0x0590, 0x05FF), (0x0600, 0x06FF),
        (0x0900, 0x097F), (0x0E00, 0x0E7F), (0x10A0, 0x10FF), (0x1100, 0x11FF), (0x1E00, 0x1FFF), (0x2000, 0x206F),
        (0x2070, 0x209F), (0x20A0, 0x20CF), (0x2100, 0x218F), (0x2190, 0x21FF), (0x2200, 0x22FF), (0x2460, 0x24FF),
        (0x2500, 0x257F), (0x3000, 0x303F), (0x3040, 0x30FF), (0x4E00, 0x9FFF), (0xAC00, 0xD7A3), (0xFB00, 0xFB4F),
        (0xFF00, 0xFFEF), (0x1F300, 0x1F64F), (0x1F900, 0x1F9FF), (0x1D400, 0x1D7FF), (0x0300, 0x036F), (0x02B0, 0x02FF),
        (0x0660, 0x0669), (0x1C80, 0x1CBF), (0xA720, 0xA7FF), (0x10400, 0x1044F),
    ]
    spaces = [" ", " ", " ", "  ", "\n", "\n\n", "\t", "\r\n", " \n", " ", "　", " ", "   ", "\x0b", " "]
    punct = list("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~") + ["...", "//", "->", "=>", "::", "'s", "'t", "'re", "'LL", "'", "/\n"]
    literals = ref.special_literals

    def atom(with_special):
        r = rng.random()
        if r < 0.30:
            w = rng.choice(words)
            return rng.choice([w, w.upper(), w.capitalize(), w + rng.choice(words).capitalize()])
        if r < 0.45:
            a, b = rng.choice(scripts)
            return "".join(chr(rng.randint(a, b)) for _ in range(rng.randint(1, 6)))
        if r < 0.58:
            return rng.choice(spaces)
        if r < 0.72:
            return rng.choice(punct)
        if r < 0.80:
            return str(rng.randint(0, 10 ** rng.randint(1, 9)))
        if r < 0.86:
            c = rng.randint(0, 0x10FFFF)
            return chr(c) if not 0xD800 <= c <= 0xDFFF else "x"
        if r < 0.90:
            return "".join(rng.choice("abcXYZ019 _-'\n") for _ in range(rng.randint(1, 8)))
        if r < 0.94 and with_special:
            return rng.choice(literals)
        if r < 0.96:
            return rng.choice(["<|", "|>", "<|unused", "<|end_message", "message|>", "<|endoftext|"])
        return rng.choice(words) + rng.choice(["'s", "'S", "'t", "'ll", "'RE", "'ve", "'d", "'m", "'ſ"])

    cases = []
    for i in range(count):
        mode = 1 if i % 4 == 3 else 0
        text = "".join(atom(True) for _ in range(rng.randint(1, 40)))
        cases.append((mode, text))
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/opt/vllm/models/Inkling-2-Mini")
    ap.add_argument("--out", default="tests/golden")
    ap.add_argument("--full", metavar="OUTDIR", help="also write the exhaustive sweep and a large fuzz set")
    args = ap.parse_args()
    ref = Reference(args.model_dir)
    rng = random.Random(20261128)

    cases = [(0, t) for t in TORTURE]
    cases += [(1, t) for t in TORTURE[::3]]
    readme = open(os.path.join(args.model_dir, "README.md"), encoding="utf-8").read()
    cases.append((0, readme))
    cases.append((1, readme))
    cases += [(0, line) for line in readme.split("\n") if line.strip()]
    for lit in ref.special_literals:
        cases += [(1, lit), (1, "a" + lit + " b"), (0, lit), (1, lit + lit), (1, " " + lit + "\n")]
    cases += [(1, "<|message_user|><|content_text|>Hi there<|end_message|>"), (1, "x <|end_message|> y"),
              (1, "<|<|endoftext|>|>"), (1, "<|endoftext|"), (1, "<<|endoftext|>>"), (1, "a  <|endoftext|>  b"),
              (1, "a \n<|endoftext|>\n b"), (1, "<|ENDOFTEXT|>"), (1, "<|unused_200007|><|unused_200056|>")]
    cases += fuzz_cases(ref, rng, 4000)
    os.makedirs(args.out, exist_ok=True)
    write_cases(os.path.join(args.out, "tok_cases.bin"), ref, cases)

    all_cps = scalars()
    edges = class_boundaries("src/tokenizer/unicode_classes.zig")
    subset = [c for c in all_cps if c < 0x3100 or c in edges or c % 131 == 0]
    write_sweep(os.path.join(args.out, "tok_sweep.bin"), ref, subset)

    if args.full:
        os.makedirs(args.full, exist_ok=True)
        write_sweep(os.path.join(args.full, "tok_sweep_full.bin"), ref, all_cps)
        write_cases(os.path.join(args.full, "tok_fuzz_full.bin"), ref, fuzz_cases(ref, random.Random(7), 100000))


if __name__ == "__main__":
    main()
