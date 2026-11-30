#!/usr/bin/env python3
"""Record real outputs of the live reference server for the parser tests.

For each request the generated token ids are recorded together with the
message the reference parsed from them (content, reasoning, tool calls) and
its reasoning-token count. Requests marked for streaming are sent a second
time as a streaming request; that run is stored as its own record with the
per-chunk token ids and the accumulated stream deltas.

Generation requests are kept small (max_tokens <= 100, about a dozen requests).

Usage: python tools/gen_parse_golden.py [--url http://localhost:8041] [--out FILE]
"""
import argparse
import json
import urllib.request

MODEL = "inkling-2-mini"

WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}}

U = lambda text: [{"role": "user", "content": text}]

# (name, request, also record a streaming run)
REQUESTS = [
    ("reasoning_then_text", dict(messages=U("What is 17 * 3? Answer with just the number."), reasoning_effort="low", max_tokens=100), True),
    ("short_reply", dict(messages=U("Reply with exactly: Hi"), reasoning_effort="none", max_tokens=60), False),
    ("tool_call", dict(messages=U("Call get_weather for Paris now. Do not deliberate."), tools=[WEATHER], reasoning_effort="none", max_tokens=100), True),
    ("parallel_tool_calls", dict(messages=U("Call get_weather for Paris and for Rome now, both calls in one turn. Do not deliberate."), tools=[WEATHER], reasoning_effort="none", max_tokens=100), False),
    ("tool_choice_none", dict(messages=U("What is the weather in Paris right now?"), tools=[WEATHER], tool_choice="none", reasoning_effort="none", max_tokens=40), False),
    ("truncated_reasoning", dict(messages=U("Explain why the sky is blue."), reasoning_effort="high", max_tokens=30), False),
    ("unicode_text", dict(messages=U("Antworte nur mit: Schöne Grüße 😀🎉"), reasoning_effort="none", max_tokens=80), True),
    ("tool_result_followup", dict(messages=[
        {"role": "user", "content": "What is the weather in Paris right now? Answer in one short sentence."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp_c\": 18.5, \"sky\": \"cloudy\"}"}],
        tools=[WEATHER], reasoning_effort="none", max_tokens=100), False),
    ("code_block", dict(messages=U("Output exactly this and nothing else:\n```python\nprint(\"hi\")\n```"), reasoning_effort="none", max_tokens=100), False),
]


def post(url, body, stream=False):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json"})
    resp = urllib.request.urlopen(req, timeout=300)
    if not stream:
        return json.load(resp)
    events = []
    for line in resp:
        line = line.decode().strip()
        if line.startswith("data: ") and line != "data: [DONE]":
            events.append(json.loads(line[6:]))
    return events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8041")
    ap.add_argument("--out", default="tests/golden/parse_recordings.jsonl")
    args = ap.parse_args()
    url = args.url + "/v1/chat/completions"
    with open(args.out, "w", encoding="utf-8") as out:
        for name, request, stream in REQUESTS:
            body = {"model": MODEL, "temperature": 0, "seed": 1234, "return_token_ids": True, **request}
            r = post(url, body)
            choice = r["choices"][0]
            m = choice["message"]
            rec = {
                "name": name,
                "request": request,
                "suppress_tool_calls": request.get("tool_choice") == "none" and bool(request.get("tools")),
                "prompt_token_ids": r["prompt_token_ids"],
                "token_ids": choice["token_ids"],
                "message": {"content": m.get("content"), "reasoning": m.get("reasoning"), "tool_calls": m.get("tool_calls") or []},
                "finish_reason": choice["finish_reason"],
                "usage": r["usage"],
                "reasoning_tokens": (r["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
            }
            out.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            print(name, choice["finish_reason"], len(rec["token_ids"]), "tokens,", "tool_calls=%d" % len(rec["message"]["tool_calls"]),
                  "reasoning_tokens=%d" % rec["reasoning_tokens"])
            if not stream:
                continue

            # The streaming run is its own record: sampling is not
            # bit-reproducible across requests, so its ids may differ.
            events = post(url, {**body, "stream": True, "stream_options": {"include_usage": True}}, stream=True)
            content, reasoning, chunks, calls, finish, usage = "", "", [], {}, None, None
            for ev in events:
                usage = ev.get("usage") or usage
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    content += d.get("content") or ""
                    reasoning += d.get("reasoning") or ""
                    for tc in d.get("tool_calls") or []:
                        c = calls.setdefault(tc["index"], {"name": "", "arguments": ""})
                        fn = tc.get("function") or {}
                        c["name"] += fn.get("name") or ""
                        c["arguments"] += fn.get("arguments") or ""
                    if ch.get("token_ids"):
                        chunks.append(ch["token_ids"])
                    finish = ch.get("finish_reason") or finish
            srec = {
                "name": name + "_stream",
                "request": request,
                "suppress_tool_calls": rec["suppress_tool_calls"],
                "token_ids": [t for c in chunks for t in c],
                "stream_chunks": chunks,
                "stream_message": {"content": content or None, "reasoning": reasoning or None,
                                   "tool_calls": [{"function": calls[i]} for i in sorted(calls)]},
                "finish_reason": finish,
                "usage": usage,
                "reasoning_tokens": ((usage or {}).get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
            }
            out.write(json.dumps(srec, ensure_ascii=False, separators=(",", ":")) + "\n")
            print(srec["name"], finish, len(srec["token_ids"]), "tokens in", len(chunks), "chunks, tool_calls=%d" % len(calls))


if __name__ == "__main__":
    main()
