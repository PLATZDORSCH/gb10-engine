#!/usr/bin/env python3
"""Records reference outputs of the vLLM deployment for end-to-end checks.

For each case the prompt is tokenized by the reference, then replayed as raw
token ids through /v1/completions at temperature 0. Stored per case:
  prompt_ids      prompt token ids
  prompt_top      per prompt position (from 1): top-N {token id: logprob} of the
                  teacher-forced distribution, i.e. the prefill path
  gen_ids         greedy continuation
  gen_top         per generated position: top-N {token id: logprob}

Usage: golden_model.py OUT_DIR [BASE_URL] [CASE...]
Environment: GOLDEN_MODEL selects the served model name (default inkling-2-mini).
"""
import json
import sys
import urllib.request

OUT = sys.argv[1]
BASE = sys.argv[2] if len(sys.argv) > 2 else "http://localhost:8041"
MODEL = __import__("os").environ.get("GOLDEN_MODEL", "inkling-2-mini")
TOP = 20


def post(path, body):
    req = urllib.request.Request(
        BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def tok_id(key):
    # With return_tokens_as_token_ids the reference names tokens "token_id:N".
    assert key.startswith("token_id:"), key
    return int(key.split(":", 1)[1])


def chat_ids(messages, **kw):
    return post("/tokenize", {"model": MODEL, "messages": messages, **kw})["tokens"]


def record(name, prompt_ids, max_tokens):
    r = post(
        "/v1/completions",
        {
            "model": MODEL,
            "prompt": prompt_ids,
            "max_tokens": max_tokens,
            "temperature": 0,
            "logprobs": TOP,
            "prompt_logprobs": TOP,
            "return_tokens_as_token_ids": True,
            "skip_special_tokens": False,
        },
    )
    c = r["choices"][0]
    prompt_top = []
    for entry in c["prompt_logprobs"][1:]:
        prompt_top.append({str(k): v["logprob"] for k, v in entry.items()})
    lp = c["logprobs"]
    case = {
        "name": name,
        "prompt_ids": prompt_ids,
        "prompt_top": prompt_top,
        "gen_ids": [tok_id(t) for t in lp["tokens"]],
        "gen_top": [{str(tok_id(k)): v for k, v in d.items()} for d in lp["top_logprobs"]],
        "finish_reason": c["finish_reason"],
    }
    assert len(prompt_top) == len(prompt_ids) - 1
    with open(f"{OUT}/{name}.json", "w") as f:
        json.dump(case, f)
    print(name, "prompt", len(prompt_ids), "generated", len(case["gen_ids"]), c["finish_reason"])


FILLER = (
    "The harbour town of Velden sits where the river Asche meets the sea. "
    "Its ledgers record grain, salt, timber and wool, each entry signed by the weigher on duty. "
    "In 1764 the council fixed the toll at three pfennig per barrel and two per bale; "
    "smugglers answered by landing at night on the northern spit. "
)

cases = [
    ("short_fact", [{"role": "user", "content": "What is the capital of France? Answer in one word."}], 48),
    ("short_de", [{"role": "user", "content": "Nenne drei Primzahlen größer als 100."}], 64),
    (
        "code",
        [
            {"role": "system", "content": "You are a terse coding assistant."},
            {"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number iteratively."},
        ],
        96,
    ),
    ("medium_600", [{"role": "user", "content": FILLER * 7 + "Summarize the text above in one sentence."}], 64),
    ("long_2500", [{"role": "user", "content": FILLER * 30 + "What was the toll per barrel?"}], 48),
]

if __name__ == "__main__":
    only = set(sys.argv[3:])
    for name, messages, max_tokens in cases:
        if only and name not in only:
            continue
        record(name, chat_ids(messages), max_tokens)
