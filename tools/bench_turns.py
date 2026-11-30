#!/usr/bin/env python3
"""Multi-turn chat benchmark: each conversation sends its turns one after the
other, every request carrying the full history (system prompt, earlier user
messages and the model's earlier answers). Reports time to first token per
turn and writes all answers, so runs with and without prefix caching can be
compared.

Usage: bench_turns.py BASE_URL [--model NAME] [--json OUT]
"""
import argparse
import json
import time
import urllib.request

SYSTEM = ("You are a meticulous assistant for a logistics company. " * 40).strip()
TURNS = [
    "List five risks of shipping fresh fish by road in summer.",
    "Which of those risks is the most expensive when it happens? Explain briefly.",
    "Write a short checklist for drivers that addresses it.",
    "Now translate the checklist into German.",
]


def chat(base, model, messages, no_think=False):
    body = {"model": model, "messages": messages, "max_tokens": 160, "temperature": 0, "stream": True}
    if no_think:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = None
    text = []
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            if not line.startswith(b"data: ") or line[6:].strip() == b"[DONE]":
                continue
            d = json.loads(line[6:])
            if not d.get("choices"):
                continue
            c = d["choices"][0].get("delta", {}).get("content")
            if c:
                if first is None:
                    first = time.perf_counter()
                text.append(c)
    return "".join(text), (first or time.perf_counter()) - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--model", default="qwen3.5-9b")
    ap.add_argument("--json")
    ap.add_argument("--no-think", action="store_true", help="send enable_thinking=false (models that think by default)")
    a = ap.parse_args()
    messages = [{"role": "system", "content": SYSTEM}]
    out = []
    for i, turn in enumerate(TURNS):
        messages.append({"role": "user", "content": turn})
        answer, ttft = chat(a.base, a.model, messages, a.no_think)
        messages.append({"role": "assistant", "content": answer})
        out.append({"turn": i + 1, "ttft_s": ttft, "answer": answer})
        print(f"turn {i + 1}: time to first token {ttft:.3f} s, answer {len(answer)} chars")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
