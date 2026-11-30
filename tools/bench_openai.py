#!/usr/bin/env python3
"""Single-stream benchmark of an OpenAI-compatible chat endpoint.

Streams each request and reports time to first token, generation rate
(completion tokens after the first chunk divided by the time after it) and
end-to-end rate. Works against the vLLM reference and against gb10-engine.

Usage: bench_openai.py BASE_URL [--model NAME] [--runs N] [--max-tokens N] [--json OUT]
"""
import argparse
import json
import statistics
import time
import urllib.request

FILLER = (
    "The harbour town of Velden sits where the river Asche meets the sea. "
    "Its ledgers record grain, salt, timber and wool, each entry signed by the weigher on duty. "
    "In 1764 the council fixed the toll at three pfennig per barrel and two per bale; "
    "smugglers answered by landing at night on the northern spit. "
)

CASES = [
    ("essay", "Write a detailed essay about the history of the printing press.", 0.0),
    ("code", "Write a Python implementation of a red-black tree with insert and delete, with comments.", 0.0),
    ("essay_t1", "Write a detailed essay about the history of the printing press.", 1.0),
    ("long_prompt", FILLER * 60 + "Summarize the text above in five detailed paragraphs.", 0.0),
]


def run(base, model, prompt, temperature, max_tokens, seed):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    t_first = None
    usage = None
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("usage"):
                usage = chunk["usage"]
            if t_first is None and chunk.get("choices"):
                d = chunk["choices"][0].get("delta", {})
                if d.get("content") or d.get("reasoning_content") or d.get("reasoning") or d.get("tool_calls"):
                    t_first = time.perf_counter()
    t1 = time.perf_counter()
    n = usage["completion_tokens"]
    return {
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": n,
        "ttft_s": t_first - t0,
        "gen_tok_s": (n - 1) / (t1 - t_first) if n > 1 else 0.0,
        "total_tok_s": n / (t1 - t0),
        "total_s": t1 - t0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--model", default="inkling-2-mini")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--json")
    a = ap.parse_args()
    out = {}
    print(f"{'case':<12} {'prompt':>6} {'gen':>5} {'TTFT s':>8} {'gen tok/s':>10} {'total tok/s':>12}")
    for name, prompt, temp in CASES:
        # A fresh nonce per run defeats prefix caching, so TTFT includes prefill.
        rs = [run(a.base, a.model, f"[run {time.time_ns()}] " + prompt, temp, a.max_tokens, i) for i in range(a.runs)]
        out[name] = rs
        med = lambda k: statistics.median(r[k] for r in rs)
        print(
            f"{name:<12} {rs[0]['prompt_tokens']:>6} {int(med('completion_tokens')):>5} "
            f"{med('ttft_s'):>8.3f} {med('gen_tok_s'):>10.1f} {med('total_tok_s'):>12.1f}"
        )
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
