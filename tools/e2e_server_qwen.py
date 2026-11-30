#!/usr/bin/env python3
"""End-to-end check of `gb10-engine serve --fake-engine` on the Qwen3.5
model directory: chat (streaming and not), thinking on and off, tool calls
with typed arguments, error responses, tokenize, and client disconnects.

The fake engine replays three scripted outputs (src/qwen/fake_scripts.zig),
selected by the request seed: 0 reasoning then "51", 1 a get_weather call,
2 unicode text.

Usage: python tools/e2e_server_qwen.py [--binary zig-out/bin/gb10-engine] [--model-dir DIR]
Exit status is non-zero if any check fails.
"""
import argparse
import json
import subprocess
import sys
import tempfile

import e2e_server as base
from e2e_server import Client, accumulate, check, run_disconnect_checks, start_server, wait_for

MODEL = "qwen3.5-9b"
WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}
EXAMPLE_PROMPT = [248045, 846, 198, 3710, 369, 279, 6511, 314, 9338, 30, 21134, 303, 799, 3299, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="zig-out/bin/gb10-engine")
    ap.add_argument("--model-dir", default="/opt/vllm/models/Qwen3.5-9B")
    args = ap.parse_args()
    base.MODEL = MODEL

    proc, c, port = start_server(args.binary, ["--model-dir", args.model_dir, "--fake-delay-ms", "2"])
    try:
        run_checks(c)
    finally:
        proc.terminate()
        proc.wait(timeout=10)

    # Endless generation: only cancellation ends a request.
    # The text is "Hi Hi Hi ...": one token for "Hi", then one per " Hi".
    ids = subprocess.run([args.binary, "tokenize", "--model-dir", args.model_dir, "Hi" + " Hi" * 49], capture_output=True, text=True).stdout.split()
    with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
        json.dump([int(i) for i in ids], f)
        f.flush()
        proc, c, port = start_server(args.binary, ["--model-dir", args.model_dir, "--fake-delay-ms", "5", "--fake-loop", "--fake-script", f.name])
        try:
            run_disconnect_checks(c, port, stop_tokens=4)
        finally:
            proc.terminate()
            proc.wait(timeout=10)
    print("%d checks, %d failed" % (base.n_checks, len(base.failures)))
    sys.exit(1 if base.failures else 0)


def run_checks(c):
    U = lambda text: [{"role": "user", "content": text}]
    status, body = c.get("/v1/models")
    check("models", json.loads(body)["data"][0]["id"] == MODEL)

    # Thinking is off by default: the scripted reasoning is plain content.
    status, r = c.post("/v1/chat/completions", {"model": MODEL, "messages": U("x"), "seed": 0, "return_token_ids": True})
    ch = r["choices"][0]
    check("default status", status == 200, r)
    check("default content", ch["message"]["content"] == "The user wants just the number.\n\n\n51" and ch["message"]["reasoning"] is None, ch["message"])
    check("default finish", ch["finish_reason"] == "stop" and ch["token_ids"][-1] == 248046)
    check("default prompt", r["prompt_token_ids"][-6:] == [248045, 74455, 198, 248068, 271, 248069][-6:] or r["prompt_token_ids"][-4:] == [248068, 271, 248069, 271], r["prompt_token_ids"][-6:])

    # Thinking on: reasoning is split from the content, in both transports.
    body = {"model": MODEL, "messages": U("x"), "seed": 0, "chat_template_kwargs": {"enable_thinking": True}}
    status, r = c.post("/v1/chat/completions", body)
    m = r["choices"][0]["message"]
    check("thinking on", m["reasoning_content"] == "The user wants just the number.\n" and m["reasoning"] == m["reasoning_content"] and m["content"] == "\n\n51", m)
    check("reasoning tokens", r["usage"]["completion_tokens_details"]["reasoning_tokens"] == 8, r["usage"])
    ctype, events, done = c.sse("/v1/chat/completions", {**body, "stream": True, "stream_options": {"include_usage": True}})
    acc = accumulate(events)
    check("sse framing", ctype.startswith("text/event-stream") and done)
    check("sse thinking", acc["reasoning"] == m["reasoning"] and acc["content"] == m["content"] and acc["finish"] == "stop", acc)
    check("sse usage", acc["usage"]["completion_tokens"] == r["usage"]["completion_tokens"])
    status, r = c.post("/v1/chat/completions", {"model": MODEL, "messages": U("x"), "seed": 0, "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": True}})
    check("effort none is not thinking", r["choices"][0]["message"]["reasoning"] is None)

    # Tool call, arguments typed by the schema.
    body = {"model": MODEL, "messages": U("Weather?"), "seed": 1, "tools": [WEATHER]}
    status, r = c.post("/v1/chat/completions", body)
    ch = r["choices"][0]
    call = ch["message"]["tool_calls"][0]
    check("tool call", call["function"]["name"] == "get_weather" and call["function"]["arguments"] == '{"city": "Paris", "days": 3}', call)
    check("tool call id", call["id"].startswith("chatcmpl-tool-") and len(call["id"]) == 30 and ch["finish_reason"] == "tool_calls")
    check("tool call content", ch["message"]["content"] == "I will check the weather.")
    ctype, events, done = c.sse("/v1/chat/completions", {**body, "stream": True})
    acc = accumulate(events)
    check("sse tool call", [(t["name"], t["arguments"]) for t in acc["calls"]] == [("get_weather", '{"city": "Paris", "days": 3}')] and acc["finish"] == "tool_calls", acc)
    status, r = c.post("/v1/chat/completions", {**body, "tool_choice": "none"})
    check("tool_choice none", status == 200 and not r["choices"][0]["message"]["tool_calls"])
    # Without a schema the values stay strings.
    status, r = c.post("/v1/chat/completions", {"model": MODEL, "messages": U("Weather?"), "seed": 1})
    check("untyped arguments", r["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == '{"city": "Paris", "days": "3"}')

    # Unicode in a stream split across tokens.
    ctype, events, done = c.sse("/v1/chat/completions", {"model": MODEL, "messages": U("x"), "seed": 2, "stream": True})
    acc = accumulate(events)
    check("sse unicode", acc["content"] == "Paris is the capital of France \U0001F1EB\U0001F1F7, naïve café.", acc["content"])

    # Tokenize renders the chat template.
    status, r = c.post("/tokenize", {"messages": [{"role": "user", "content": "What is the capital of France? Answer in one word."}]})
    check("tokenize chat", [int(t) for t in r["tokens"]] == EXAMPLE_PROMPT, r)
    status, r = c.post("/tokenize", {"prompt": "<|im_start|>user\nHi<|im_end|>", "return_token_strs": True})
    check("tokenize prompt", [int(t) for t in r["tokens"]][:2] == [248045, 846] and r["token_strs"][0] == "<|im_start|>", r)
    status, r = c.post("/detokenize", {"tokens": [248045, 846, 198, 248046]})
    check("detokenize", r["prompt"] == "<|im_start|>user\n<|im_end|>", r)

    # Rejections.
    for name, body, expected in [
        ("n", {"messages": U("x"), "n": 2}, 400),
        ("model", {"model": "other", "messages": U("x")}, 404),
        ("image", {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]}]}, 400),
        ("no user", {"messages": [{"role": "assistant", "content": "x"}]}, 400),
        ("bad role", {"messages": [{"role": "robot", "content": "x"}]}, 400),
        ("messages type", {"messages": "nope"}, 400),
        ("kwargs type", {"messages": U("x"), "chat_template_kwargs": 3}, 400),
    ]:
        status, r = c.post("/v1/chat/completions", body)
        check("reject " + name, status == expected and r["error"]["message"], (status, r))
    status, r = c.post("/v1/chat/completions", b"not json")
    check("reject bad json", status == 400)
    # The failing request streamed is an error event, not a half response.
    status, r = c.post("/v1/chat/completions", {"messages": U("x"), "max_tokens": 4, "seed": 2})
    check("max_tokens", r["choices"][0]["finish_reason"] == "length" and r["usage"]["completion_tokens"] == 4)
    status, r = c.post("/v1/completions", {"prompt": "<|im_start|>user\nHi<|im_end|>", "seed": 2})
    check("completions", status == 200 and r["choices"][0]["text"].startswith("Paris is the capital"), r)


if __name__ == "__main__":
    main()
