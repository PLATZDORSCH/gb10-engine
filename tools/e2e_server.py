#!/usr/bin/env python3
"""End-to-end check of `gb10-engine serve --fake-engine`.

Starts the server on a free port and drives it with curl, raw sockets and (if
importable) the OpenAI Python client: non-streaming and streaming chat, tool
calls, completions, tokenize/detokenize, error cases, concurrency and client
disconnects. The fake engine replays outputs recorded from the reference
server, so the parsed messages are compared with what the reference returned
for the same token ids (tests/golden/parse_recordings.jsonl).

Usage: python tools/e2e_server.py [--binary zig-out/bin/gb10-engine]
Exit status is non-zero if any check fails.
"""
import argparse
import concurrent.futures
import json
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

MODEL = "inkling-2-mini"
failures = []
n_checks = 0


def check(name, cond, detail=""):
    global n_checks
    n_checks += 1
    if not cond:
        failures.append(name)
        print("FAIL", name, detail)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(binary, extra):
    port = free_port()
    proc = subprocess.Popen([binary, "serve", "--fake-engine", "--port", str(port)] + extra,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    c = Client("http://127.0.0.1:%d" % port)
    for _ in range(100):
        try:
            c.get("/health")
            break
        except OSError:
            time.sleep(0.05)
    return proc, c, port


def wait_for(pred, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.05)
    return False


class Client:
    def __init__(self, base):
        self.base = base

    def post(self, path, body, raw=False):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data, {"content-type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                payload = r.read()
                return r.status, payload if raw else json.loads(payload)
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=30) as r:
            return r.status, r.read().decode()

    def sse(self, path, body):
        req = urllib.request.Request(self.base + path, json.dumps(body).encode(), {"content-type": "application/json"})
        events, done = [], False
        with urllib.request.urlopen(req, timeout=60) as r:
            ctype = r.headers.get("content-type", "")
            for line in r:
                line = line.decode().rstrip("\n")
                if line == "data: [DONE]":
                    done = True
                elif line.startswith("data: "):
                    events.append(json.loads(line[6:]))
        return ctype, events, done

    def metric(self, name):
        for line in self.get("/metrics")[1].splitlines():
            if line.startswith("inkling_" + name + " "):
                return int(line.split()[1])
        raise KeyError(name)


def accumulate(events):
    content, reasoning, reasoning_content, calls, finish, usage = "", "", "", {}, None, None
    for ev in events:
        usage = ev.get("usage") or usage
        for ch in ev["choices"]:
            d = ch["delta"]
            content += d.get("content") or ""
            reasoning += d.get("reasoning") or ""
            reasoning_content += d.get("reasoning_content") or ""
            for tc in d.get("tool_calls") or []:
                c = calls.setdefault(tc["index"], {"id": None, "name": "", "arguments": ""})
                c["id"] = tc.get("id") or c["id"]
                c["name"] += tc["function"].get("name") or ""
                c["arguments"] += tc["function"].get("arguments") or ""
            finish = ch.get("finish_reason") or finish
    return dict(content=content, reasoning=reasoning, reasoning_content=reasoning_content,
                calls=[calls[i] for i in sorted(calls)], finish=finish, usage=usage)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="zig-out/bin/gb10-engine")
    ap.add_argument("--recordings", default="tests/golden/parse_recordings.jsonl")
    args = ap.parse_args()

    recs = {}
    for line in open(args.recordings, encoding="utf-8"):
        r = json.loads(line)
        recs[r["name"]] = r
    # The server's built-in fake scripts, selected by request seed.
    scripts = ["reasoning_then_text", "tool_call", "unicode_text"]

    proc, c, port = start_server(args.binary, ["--fake-delay-ms", "2"])
    try:
        run_checks(c, port, recs, scripts)
    finally:
        proc.terminate()
        proc.wait(timeout=10)

    # A second instance whose generations never end on their own: an endless
    # text-only script at 5 ms per token. Only cancellation can end a request.
    with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
        json.dump([200001, 200004] + [4896, 220] * 50, f)
        f.flush()
        proc, c, port = start_server(args.binary, ["--fake-delay-ms", "5", "--fake-loop", "--fake-script", f.name])
        try:
            run_disconnect_checks(c, port)
        finally:
            proc.terminate()
            proc.wait(timeout=10)
    print("%d checks, %d failed" % (n_checks, len(failures)))
    sys.exit(1 if failures else 0)


def run_checks(c, port, recs, scripts):
    U = lambda text: [{"role": "user", "content": text}]
    base = c.base

    # ---- plain endpoints --------------------------------------------------
    status, body = c.get("/health")
    check("health", status == 200 and body == "")
    status, body = c.get("/v1/models")
    check("models", json.loads(body)["data"][0]["id"] == MODEL)
    out = subprocess.run(["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", base + "/health"], capture_output=True, text=True)
    check("curl health", out.stdout == "200", out.stdout)

    # ---- chat, non-streaming: each recorded script against the reference ---
    for seed, name in enumerate(scripts):
        ref = recs[name]
        status, r = c.post("/v1/chat/completions", {"model": MODEL, "messages": U("x"), "seed": seed, "return_token_ids": True})
        check(name + " status", status == 200, r)
        ch = r["choices"][0]
        m = ch["message"]
        check(name + " object", r["object"] == "chat.completion" and r["id"].startswith("chatcmpl-") and r["model"] == MODEL)
        check(name + " token ids", ch["token_ids"] == ref["token_ids"])
        check(name + " content", m["content"] == ref["message"]["content"], m["content"])
        check(name + " reasoning", m["reasoning"] == ref["message"]["reasoning"] and m["reasoning_content"] == m["reasoning"])
        ref_calls = [(t["function"]["name"], t["function"]["arguments"]) for t in ref["message"]["tool_calls"]]
        check(name + " tool calls", [(t["function"]["name"], t["function"]["arguments"]) for t in m["tool_calls"]] == ref_calls, m["tool_calls"])
        for t in m["tool_calls"]:
            check(name + " tool id", t["type"] == "function" and len(t["id"]) == 30 and t["id"].startswith("chatcmpl-tool-")
                  and all(x in "0123456789abcdef" for x in t["id"][14:]), t["id"])
        check(name + " finish", ch["finish_reason"] == ref["finish_reason"], ch["finish_reason"])
        u = r["usage"]
        check(name + " usage", u["completion_tokens"] == ref["usage"]["completion_tokens"]
              and u["completion_tokens_details"]["reasoning_tokens"] == ref["reasoning_tokens"]
              and u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"], u)
        check(name + " prompt ids", len(r["prompt_token_ids"]) == u["prompt_tokens"])

        # The same request streamed must accumulate to the same message.
        ctype, events, done = c.sse("/v1/chat/completions", {"model": MODEL, "messages": U("x"), "seed": seed, "stream": True,
                                                              "stream_options": {"include_usage": True}})
        acc = accumulate(events)
        check(name + " sse framing", ctype.startswith("text/event-stream") and done)
        check(name + " sse chunks", all(e["object"] == "chat.completion.chunk" and e["id"] == events[0]["id"] for e in events))
        check(name + " sse first delta", events[0]["choices"][0]["delta"].get("role") == "assistant")
        check(name + " sse content", (acc["content"] or None) == ref["message"]["content"], acc["content"])
        check(name + " sse reasoning", (acc["reasoning"] or None) == ref["message"]["reasoning"] and acc["reasoning"] == acc["reasoning_content"])
        check(name + " sse tool calls", [(t["name"], t["arguments"]) for t in acc["calls"]] == ref_calls, acc["calls"])
        check(name + " sse finish", acc["finish"] == ref["finish_reason"])
        check(name + " sse usage", acc["usage"] == u, acc["usage"])
        check(name + " sse usage last", events[-1]["choices"] == [] and events[-1]["usage"] is not None)

    # ---- request options ---------------------------------------------------
    status, r = c.post("/v1/chat/completions", {"messages": U("x"), "max_tokens": 5})
    check("max_tokens", r["choices"][0]["finish_reason"] == "length" and r["usage"]["completion_tokens"] == 5, r)
    status, r = c.post("/v1/chat/completions", {"messages": U("x"), "max_completion_tokens": 7, "max_tokens": 3})
    check("max_completion_tokens", r["usage"]["completion_tokens"] == 7, r["usage"])
    status, r = c.post("/v1/chat/completions", {"messages": U("x"), "stop": ["17*3", "zzz"]})
    check("stop string", r["choices"][0]["finish_reason"] == "stop" and r["choices"][0]["message"]["reasoning"] == "The user wants just the number."
          and r["choices"][0]["message"]["content"] is None and r["usage"]["completion_tokens"] < 32, r)
    status, r = c.post("/v1/chat/completions", {"messages": U("x"), "logprobs": True, "top_logprobs": 3})
    lp = r["choices"][0]["logprobs"]["content"]
    check("logprobs", len(lp) == r["usage"]["completion_tokens"] and all(len(e["top_logprobs"]) == 3 and isinstance(e["logprob"], float) for e in lp)
          and lp[2]["token"] == "The" and lp[2]["bytes"] == [84, 104, 101], lp[:3])
    ctype, events, done = c.sse("/v1/chat/completions", {"messages": U("x"), "logprobs": True, "top_logprobs": 1, "stream": True})
    n_lp = sum(len((ch.get("logprobs") or {}).get("content") or []) for e in events for ch in e["choices"])
    check("stream logprobs", n_lp == 32, n_lp)
    status, r = c.post("/v1/chat/completions", {"messages": U("x"), "seed": 1, "tools": [{"type": "function", "function": {"name": "get_weather"}}], "tool_choice": "none"})
    check("tool_choice none suppresses calls", r["choices"][0]["message"]["tool_calls"] == [] and r["choices"][0]["finish_reason"] == "stop", r["choices"][0])
    p_default = c.post("/v1/chat/completions", {"messages": U("x"), "max_tokens": 1})[1]["usage"]["prompt_tokens"]
    p_low = c.post("/v1/chat/completions", {"messages": U("x"), "max_tokens": 1, "reasoning_effort": "low", "return_token_ids": True})[1]
    p_kw = c.post("/v1/chat/completions", {"messages": U("x"), "max_tokens": 1, "chat_template_kwargs": {"reasoning_effort": 0.25}, "return_token_ids": True})[1]
    # "Thinking effort level: 0.2" / "0.25" instead of the default "0.9".
    check("reasoning_effort", p_default == 16 and p_low["prompt_token_ids"][8:11] == [15, 13, 17] and p_kw["prompt_token_ids"][8:11] == [15, 13, 68105],
          (p_default, p_low["prompt_token_ids"], p_kw["prompt_token_ids"]))

    # ---- errors ------------------------------------------------------------
    def expect_error(name, body, code, path="/v1/chat/completions"):
        status, r = c.post(path, body)
        ok = status == code and isinstance(r.get("error"), dict) and r["error"]["code"] == code and r["error"]["message"]
        check("error " + name, ok, (status, r))

    expect_error("n=2", {"messages": U("x"), "n": 2}, 400)
    expect_error("response_format json_object", {"messages": U("x"), "response_format": {"type": "json_object"}}, 400)
    expect_error("response_format json_schema", {"messages": U("x"), "response_format": {"type": "json_schema", "json_schema": {}}}, 400)
    expect_error("unknown model", {"model": "gpt-4", "messages": U("x")}, 404)
    expect_error("invalid json", b"{not json", 400)
    expect_error("missing messages", {"model": MODEL}, 400)
    expect_error("bad role", {"messages": [{"role": "wizard", "content": "x"}]}, 400)
    expect_error("image part", {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]}]}, 400)
    expect_error("temperature", {"messages": U("x"), "temperature": -1}, 400)
    expect_error("top_p", {"messages": U("x"), "top_p": 1.5}, 400)
    expect_error("top_logprobs without logprobs", {"messages": U("x"), "top_logprobs": 2}, 400)
    expect_error("max_tokens", {"messages": U("x"), "max_tokens": 0}, 400)
    expect_error("max_tokens too large", {"messages": U("x"), "max_tokens": 10**7}, 400)
    expect_error("reasoning_effort", {"messages": U("x"), "reasoning_effort": "bogus"}, 400)
    expect_error("stream type", {"messages": U("x"), "stream": "yes"}, 400)
    expect_error("empty prompt", {"prompt": ""}, 400, "/v1/completions")
    expect_error("completions n", {"prompt": "x", "n": 3}, 400, "/v1/completions")
    expect_error("tokenize nothing", {}, 400, "/tokenize")
    expect_error("detokenize bad id", {"tokens": [999999999]}, 400, "/detokenize")
    status, r = c.post("/nope", {})
    check("404", status == 404 and r["error"]["code"] == 404)
    try:
        urllib.request.urlopen(base + "/v1/chat/completions", timeout=10)
        check("405", False)
    except urllib.error.HTTPError as e:
        check("405", e.code == 405)
    status, r = c.post("/v1/chat/completions", {"messages": U("x"), "response_format": {"type": "text"}, "n": 1})
    check("response_format text accepted", status == 200)

    # ---- completions -------------------------------------------------------
    ref = recs["reasoning_then_text"]
    status, r = c.post("/v1/completions", {"model": MODEL, "prompt": "<|message_user|><|content_text|>Hi<|end_message|>", "return_token_ids": True})
    ch = r["choices"][0]
    full_text = ref["message"]["reasoning"] + ref["message"]["content"]
    check("completions", status == 200 and r["object"] == "text_completion" and ch["text"] == full_text and ch["finish_reason"] == "stop"
          and ch["prompt_token_ids"] == [200000, 200004, 4896, 200010] and r["usage"]["prompt_tokens"] == 4 and r["usage"]["completion_tokens"] == 32, r)
    status, r = c.post("/v1/completions", {"prompt": "Hi", "skip_special_tokens": False, "max_tokens": 4})
    check("completions specials", r["choices"][0]["text"].startswith("<|message_model|><|content_thinking|>The user") and r["choices"][0]["finish_reason"] == "length", r)
    status, r = c.post("/v1/completions", {"prompt": [200000, 4896], "stop": "number", "logprobs": 2})
    ch = r["choices"][0]
    check("completions stop+logprobs", ch["text"] == "The user wants just the " and ch["finish_reason"] == "stop"
          and len(ch["logprobs"]["tokens"]) == len(ch["logprobs"]["token_logprobs"]) == len(ch["logprobs"]["top_logprobs"]) == len(ch["logprobs"]["text_offset"])
          and all(len(t) == 2 for t in ch["logprobs"]["top_logprobs"]), ch)
    ctype, events, done = c.sse("/v1/completions", {"prompt": "Hi", "seed": 2, "stream": True, "stream_options": {"include_usage": True}})
    text = "".join(ch["text"] for e in events for ch in e["choices"])
    ref_u = recs["unicode_text"]
    check("completions stream", done and text == ref_u["message"]["reasoning"] + ref_u["message"]["content"]
          and events[-1]["usage"]["completion_tokens"] == 75 and events[-2]["choices"][0]["finish_reason"] == "stop", text)

    # ---- tokenize / detokenize ---------------------------------------------
    status, r = c.post("/tokenize", {"model": MODEL, "prompt": "Hi <|end_message|> there", "return_token_strs": True})
    check("tokenize prompt", r["tokens"] == [4896, 220, 200010, 150102] and r["count"] == 4 and r["token_strs"] == ["Hi", "Ġ", "<|end_message|>", "Ġthere"], r)
    status, r = c.post("/tokenize", {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi <|end_message|> there"}]})
    check("tokenize messages", r["tokens"] == [200002, 200004, 1618, 156834, 13, 200010, 200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 24,
                                               200010, 200000, 200004, 4896, 196982, 91, 406, 62, 65752, 91, 29, 150102, 200010], r)
    status, r = c.post("/detokenize", {"tokens": [4896, 220, 200010, 150102]})
    check("detokenize", r == {"prompt": "Hi <|end_message|> there"}, r)

    # ---- curl: streaming over a real HTTP client ----------------------------
    out = subprocess.run(["curl", "-sN", base + "/v1/chat/completions", "-H", "content-type: application/json", "-d",
                          json.dumps({"messages": U("x"), "seed": 2, "stream": True})], capture_output=True, text=True, timeout=60)
    lines = [l for l in out.stdout.split("\n") if l.startswith("data: ")]
    acc = accumulate([json.loads(l[6:]) for l in lines[:-1]])
    check("curl stream", lines[-1] == "data: [DONE]" and acc["content"] == "Schöne Grüße 😀🎉" and acc["finish"] == "stop", acc)
    out = subprocess.run(["curl", "-s", "-w", "\n%{http_code}", base + "/v1/chat/completions", "-d", "{\"messages\":[],\"n\":2}"], capture_output=True, text=True)
    check("curl error", out.stdout.endswith("\n400") and "\"error\"" in out.stdout, out.stdout)
    big = json.dumps({"messages": U("lorem ipsum " * 50000), "max_tokens": 2})
    out = subprocess.run(["curl", "-s", base + "/v1/chat/completions", "-H", "content-type: application/json", "-d", "@-"], input=big, capture_output=True, text=True, timeout=60)
    check("curl large body", json.loads(out.stdout).get("usage", {}).get("prompt_tokens", 0) > 100000, out.stdout[:200])

    # ---- keep-alive: several requests on one connection ---------------------
    s = socket.create_connection(("127.0.0.1", port))
    payload = json.dumps({"messages": U("x"), "max_tokens": 2}).encode()
    req = b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(payload) + payload
    f = s.makefile("rb")
    ok = True
    for _ in range(3):
        s.sendall(req)
        status_line = f.readline()
        length = 0
        while True:
            h = f.readline()
            if h in (b"\r\n", b""):
                break
            if h.lower().startswith(b"content-length:"):
                length = int(h.split(b":")[1])
        ok = ok and status_line.startswith(b"HTTP/1.1 200") and json.loads(f.read(length))["usage"]["completion_tokens"] == 2
    s.close()
    check("keep-alive", ok)

    # ---- concurrency: more requests than engine slots -----------------------
    def one(i):
        return c.post("/v1/chat/completions", {"messages": U("x"), "seed": i % 3})[1]["usage"]["completion_tokens"]
    with concurrent.futures.ThreadPoolExecutor(12) as ex:
        results = list(ex.map(one, range(12)))
    check("concurrent requests", results == [32, 84, 75] * 4, results)

    # ---- OpenAI Python client ----------------------------------------------
    try:
        import openai
    except ImportError:
        print("openai client not importable; skipping those checks")
        return
    client = openai.OpenAI(base_url=base + "/v1", api_key="unused", max_retries=0)
    check("openai models", [m.id for m in client.models.list().data] == [MODEL])
    r = client.chat.completions.create(model=MODEL, messages=U("What is 17 * 3?"))
    check("openai chat", r.choices[0].message.content == "51" and r.choices[0].finish_reason == "stop"
          and r.usage.completion_tokens == 32 and r.usage.completion_tokens_details.reasoning_tokens == 24, r)
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
    r = client.chat.completions.create(model=MODEL, messages=U("Weather in Paris?"), tools=tools, seed=1)
    tc = r.choices[0].message.tool_calls
    check("openai tool call", r.choices[0].finish_reason == "tool_calls" and len(tc) == 1 and tc[0].function.name == "get_weather"
          and json.loads(tc[0].function.arguments) == {"city": "Paris", "unit": "celsius"} and tc[0].id.startswith("chatcmpl-tool-"), r)
    # Feeding the tool result back must render (assistant tool call + tool message).
    r2 = client.chat.completions.create(model=MODEL, tools=tools, seed=0, messages=U("Weather in Paris?") + [
        {"role": "assistant", "content": None, "tool_calls": [{"id": tc[0].id, "type": "function", "function": {"name": "get_weather", "arguments": tc[0].function.arguments}}]},
        {"role": "tool", "tool_call_id": tc[0].id, "content": "{\"temp_c\": 18}"}])
    check("openai tool round trip", r2.choices[0].message.content == "51")
    content, reasoning, calls, finish, usage = "", "", {}, None, None
    stream = client.chat.completions.create(model=MODEL, messages=U("x"), tools=tools, seed=1, stream=True, stream_options={"include_usage": True})
    for chunk in stream:
        usage = chunk.usage or usage
        for ch in chunk.choices:
            content += ch.delta.content or ""
            reasoning += getattr(ch.delta, "reasoning_content", None) or ""
            for t in ch.delta.tool_calls or []:
                e = calls.setdefault(t.index, {"name": "", "arguments": "", "id": None})
                e["id"] = t.id or e["id"]
                e["name"] += t.function.name or ""
                e["arguments"] += t.function.arguments or ""
            finish = ch.finish_reason or finish
    check("openai stream tool call", finish == "tool_calls" and calls[0]["name"] == "get_weather" and calls[0]["id"]
          and json.loads(calls[0]["arguments"]) == {"city": "Paris", "unit": "celsius"}
          and reasoning == recs["tool_call"]["message"]["reasoning"] and usage.completion_tokens == 84, (calls, finish))
    stream = client.chat.completions.create(model=MODEL, messages=U("x"), seed=2, stream=True)
    text = "".join(ch.delta.content or "" for chunk in stream for ch in chunk.choices)
    check("openai stream text", text == "Schöne Grüße 😀🎉", text)
    r = client.completions.create(model=MODEL, prompt="Hello", max_tokens=6)
    check("openai completions", r.choices[0].finish_reason == "length" and r.usage.completion_tokens == 6, r)
    try:
        client.chat.completions.create(model=MODEL, messages=U("x"), n=2)
        check("openai 400", False)
    except openai.BadRequestError as e:
        check("openai 400", e.status_code == 400 and "n=1" in str(e), str(e))
    try:
        client.chat.completions.create(model="other-model", messages=U("x"))
        check("openai 404", False)
    except openai.NotFoundError as e:
        check("openai 404", e.status_code == 404)


def run_disconnect_checks(c, port, stop_tokens=9):
    U = lambda text: [{"role": "user", "content": text}]

    def raw_request(body):
        s = socket.create_connection(("127.0.0.1", port))
        payload = json.dumps(body).encode()
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % len(payload) + payload)
        return s

    # Sanity: without a disconnect the request runs to max_tokens.
    status, r = c.post("/v1/chat/completions", {"messages": U("x"), "max_tokens": 150})
    check("looping script runs to max_tokens", r["choices"][0]["finish_reason"] == "length" and r["usage"]["completion_tokens"] == 150, r["usage"])
    check("nothing cancelled yet", c.metric("requests_cancelled_total") == 0 and c.metric("requests_running") == 0)

    endless = {"messages": U("x"), "max_tokens": 200000}
    s = raw_request({**endless, "stream": True})
    s.recv(4096)
    check("running while streaming", c.metric("requests_running") == 1)
    s.close()
    check("disconnect cancels streaming request", wait_for(lambda: c.metric("requests_running") == 0) and c.metric("requests_cancelled_total") == 1)

    s = raw_request(endless)
    check("non-streaming request running", wait_for(lambda: c.metric("requests_running") == 1))
    s.close()
    check("disconnect cancels non-streaming request", wait_for(lambda: c.metric("requests_running") == 0) and c.metric("requests_cancelled_total") == 2)

    # Six at once (more than the engine's four slots), all abandoned.
    socks = [raw_request({**endless, "stream": i % 2 == 0}) for i in range(6)]
    check("six requests running", wait_for(lambda: c.metric("requests_running") == 6))
    for s in socks:
        s.close()
    check("all six cancelled", wait_for(lambda: c.metric("requests_running") == 0) and c.metric("requests_cancelled_total") == 8, c.metric("requests_cancelled_total"))

    # A stop string ends the request server-side; that is not a cancellation.
    # The text is "Hi Hi Hi ..."; the stop string completes with the 7th text token.
    status, r = c.post("/v1/chat/completions", {"messages": U("x"), "max_tokens": 200000, "stop": [" Hi Hi Hi"]})
    check("stop string ends endless generation", status == 200 and r["choices"][0]["finish_reason"] == "stop" and r["choices"][0]["message"]["content"] == "Hi"
          and r["usage"]["completion_tokens"] == stop_tokens and c.metric("requests_cancelled_total") == 8, r)

    try:
        import openai
    except ImportError:
        return
    client = openai.OpenAI(base_url=c.base + "/v1", api_key="unused", max_retries=0)
    stream = client.chat.completions.create(model=MODEL, messages=U("x"), max_tokens=200000, stream=True)
    it = iter(stream)
    next(it)
    next(it)
    stream.close()
    check("openai stream close cancels", wait_for(lambda: c.metric("requests_running") == 0) and c.metric("requests_cancelled_total") == 9)
    try:
        client.with_options(timeout=0.5).chat.completions.create(model=MODEL, messages=U("x"), max_tokens=200000)
        check("openai timeout", False)
    except openai.APITimeoutError:
        check("openai timeout cancels", wait_for(lambda: c.metric("requests_running") == 0) and c.metric("requests_cancelled_total") == 10)
    status, r = c.post("/v1/chat/completions", {"messages": U("x"), "max_tokens": 3})
    check("server alive after disconnects", status == 200 and r["usage"]["completion_tokens"] == 3)


if __name__ == "__main__":
    main()
