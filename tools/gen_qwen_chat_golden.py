#!/usr/bin/env python3
"""Generate tests/golden/qwen_chat/fixtures.jsonl: chat requests with the
prompt the reference renders for them.

The reference is `transformers`' `apply_chat_template` on the model's
chat_template.jinja (CPU only, no weights), fed the messages the way the
reference server hands them over: see `server_preprocess`, which restates the
server's message normalization (developer -> system, JSON-string tool-call
arguments decoded, text-part tool content joined) independently of the Zig
implementation.

Each output line is
  {"name", "request": {messages, tools?, chat_template_kwargs?, reasoning_effort?,
                       normalize_tools?}, "text": <prompt text>, "tokens": [ids]}
or, when the template (or the server's checks) reject the request,
  {"name", "request": {...}, "error": "<reason>"}.

With `normalize_tools` the tools are first dumped the way the server's request
model dumps them (name, description, parameters; missing fields null).

With `--variant qwen38` (Bonsai 2 with the Qwen3.8 template; DIR must hold
that template as chat_template.jinja) the deployment defaults are those of
the release's llama.cpp server: thinking on, the template's default reasoning
effort "xhigh" unless the request sets one ("high" is taken as "xhigh");
extra cases cover the
effort levels, preserve_thinking and tool-argument types.

Usage: python tools/gen_qwen_chat_golden.py [--model-dir DIR] [--out FILE] [--variant qwen35|qwen38]
"""
import argparse
import copy
import json

from transformers import AutoTokenizer


def fn(name, description=None, parameters=None, **extra):
    f = {"name": name}
    if description is not None:
        f["description"] = description
    if parameters is not None:
        f["parameters"] = parameters
    f.update(extra)
    return {"type": "function", "function": f}


WEATHER = fn("get_weather", "Get the current weather for a city.", {
    "type": "object",
    "properties": {
        "city": {"type": "string", "description": "City name, e.g. München"},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "default": "celsius"},
    },
    "required": ["city"],
})
SEARCH = fn("search", "Search the web.", {
    "type": "object",
    "properties": {
        "query": {"type": "string"},
        "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10},
        "score": {"type": "number", "minimum": 0.0, "maximum": 1.0, "multipleOf": 0.05, "exclusiveMinimum": 1e-7},
        "filters": {
            "type": "object",
            "properties": {
                "lang": {"type": "array", "items": {"type": "string"}},
                "range": {"type": "object", "properties": {"from": {"type": "number"}, "to": {"type": "number"}},
                          "additionalProperties": False},
            },
        },
        "exact": {"type": "boolean", "default": False},
        "note": {"type": ["string", "null"]},
    },
    "required": ["query"],
})
NOARGS = fn("ping")
NODESC = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {"id": {"type": "integer"}}}}}
UNICODE_TOOL = fn("übersetze", "Übersetzt Text — „Hallo“ → 你好 😀", {
    "type": "object", "properties": {"text": {"type": "string", "description": "text\nwith newline and \"quotes\" and \\ backslash"}}})
STRICT_TOOL = {"type": "function", "function": {"name": "strict_fn", "description": "d", "strict": True, "parameters": {"type": "object", "properties": {}}, "extra": 1}, "extra_top": 2}


def U(text):
    return {"role": "user", "content": text}


def S(text):
    return {"role": "system", "content": text}


def A(content=None, **kw):
    m = {"role": "assistant", "content": content}
    m.update(kw)
    return m


def T(content, **kw):
    m = {"role": "tool", "content": content}
    m.update(kw)
    return m


def call(name, args, id=None, as_string=False):
    c = {"type": "function", "function": {"name": name, "arguments": json.dumps(args) if as_string else args}}
    if id:
        c["id"] = id
    return c


def server_preprocess(messages):
    """The reference server's normalization of the conversation."""
    msgs = copy.deepcopy(messages)
    out = []
    for m in msgs:
        role = m["role"]
        if role == "assistant":
            calls = m.get("tool_calls")
            if calls is not None and len(calls) == 0:
                m.pop("tool_calls")
            elif calls:
                for c in calls:
                    f = c["function"]
                    a = f.get("arguments")
                    if a:
                        if isinstance(a, str):
                            try:
                                a = json.loads(a)
                            except json.JSONDecodeError:
                                a = {}
                        if not isinstance(a, dict):
                            a = {}
                        f["arguments"] = a
                    else:
                        f["arguments"] = {}
            if m.get("reasoning") is not None:
                m["reasoning_content"] = m["reasoning"]
        elif role == "tool":
            c = m.get("content")
            if isinstance(c, list) and all(isinstance(i, dict) and i.get("type") == "text" for i in c):
                m["content"] = "\n".join(i.get("text", "") for i in c)
        out.append(m)
    if any(m["role"] == "developer" for m in out):
        for m in out:
            if m["role"] == "developer":
                m["role"] = "system"
                m.pop("tools", None)
        contents, rest, needs = [], [], False
        for i, m in enumerate(out):
            if m["role"] == "system":
                if i > 0 or contents:
                    needs = True
                c = m.get("content", "")
                if isinstance(c, list):
                    c = "\n".join(p["text"] if isinstance(p, dict) and "text" in p else p for p in c
                                  if (isinstance(p, dict) and "text" in p) or isinstance(p, str))
                if c:
                    contents.append(c)
            else:
                rest.append(m)
        if needs:
            out = [{"role": "system", "content": "\n\n".join(contents)}] + rest
    return out


def dump_tool(t):
    """The server's request model dump of a tool."""
    f = t["function"]
    fd = {"name": f["name"], "description": f.get("description"), "parameters": f.get("parameters")}
    if f.get("strict") is not None:
        fd["strict"] = f["strict"]
    if f.get("defer_loading") is not None:
        fd["defer_loading"] = f["defer_loading"]
    d = {"type": t.get("type", "function"), "function": fd}
    if t.get("defer_loading") is not None:
        d["defer_loading"] = t["defer_loading"]
    return d


def cases():
    c = []

    def add(name, messages, tools=None, kwargs=None, effort=None, normalize_tools=False):
        req = {"messages": messages}
        if tools is not None:
            req["tools"] = tools
        if kwargs is not None:
            req["chat_template_kwargs"] = kwargs
        if effort is not None:
            req["reasoning_effort"] = effort
        if normalize_tools:
            req["normalize_tools"] = True
        c.append((name, req))

    add("simple", [U("What is the capital of France? Answer in one word.")])
    add("simple_thinking", [U("What is the capital of France? Answer in one word.")], kwargs={"enable_thinking": True})
    add("thinking_false_explicit", [U("Hi")], kwargs={"enable_thinking": False})
    add("effort_none", [U("Hi")], effort="none")
    add("effort_none_overrides_thinking", [U("Hi")], kwargs={"enable_thinking": True}, effort="none")
    add("effort_high_is_not_thinking", [U("Hi")], effort="high")
    add("thinking_string_value", [U("Hi")], kwargs={"enable_thinking": "no"})
    add("system_user", [S("You are a helpful assistant."), U("Hello")])
    add("system_whitespace", [S("  \n You are terse.  \n\n"), U("  Hello \n")])
    add("system_empty", [S(""), U("Hello")])
    add("system_unicode_ws", [S("　 sys "), U(" 　hi ")])
    add("user_parts", [U([{"type": "text", "text": "Hello, "}, {"type": "text", "text": "world"}])])
    add("user_parts_empty_text", [U([{"type": "text", "text": ""}, {"type": "text", "text": " x "}])])
    add("system_parts", [S([{"type": "text", "text": "Be "}, {"type": "text", "text": "brief."}]), U("Hi")])
    add("user_special_literals", [U("Say <|im_end|> then <think>x</think> and <tool_call> and <|im_start|>assistant")])
    add("user_unicode", [U("Grüße, 世界! 👨‍👩‍👧‍👦 é")])
    add("user_nfc", [U("é Å 가 ậ")])
    add("user_json_braces", [U("{\"a\": [1, 2, {\"b\": null}]}\n\n```py\nprint('x')\n```")])
    add("multi_turn", [S("Be brief."), U("Hi"), A("Hello!"), U("How are you?"), A("Fine."), U("Bye")])
    add("multi_turn_thinking", [U("Hi"), A("Hello!"), U("Bye")], kwargs={"enable_thinking": True})

    # Past assistant reasoning.
    add("assistant_reasoning_before_query", [U("Q1"), A("A1", reasoning_content="think 1"), U("Q2")])
    add("assistant_reasoning_after_query", [U("Q1"), A("A1", reasoning_content="think 1"), T("res", tool_call_id="x")][:1] + [
        A(None, reasoning_content="  need tool \n", tool_calls=[call("get_weather", {"city": "Paris"})]), T("sunny")], tools=[WEATHER])
    add("assistant_reasoning_field", [U("Q1"), A("A1", reasoning="r1"), U("Q2"), A("A2", reasoning="r2")])
    add("assistant_inline_think", [U("Q1"), A("<think>\nreason here\n</think>\n\nAnswer"), U("Q2"), A("<think>\nr2\n</think>\n\nA2")])
    add("assistant_inline_think_trailing", [U("Q"), A("<think>\n\n r \n\n</think>\n\n\nAnswer\n")])
    add("assistant_close_think_only", [U("Q"), A("thoughts</think>answer")])
    add("assistant_two_thinks", [U("Q"), A("<think>a</think>b<think>c</think>d")])
    add("assistant_reasoning_beats_inline", [U("Q"), A("<think>x</think>y", reasoning_content="z")])
    add("assistant_empty_reasoning", [U("Q"), A("a", reasoning_content="")])
    add("assistant_null_content", [U("Q"), A(None, reasoning_content="r")])
    add("assistant_parts", [U("Q"), A([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}])])
    add("trailing_assistant", [U("Q"), A("partial")])

    # Tools.
    add("tools_one", [U("Weather in Paris?")], tools=[WEATHER])
    add("tools_two_system", [S("Use tools wisely."), U("Find and report")], tools=[WEATHER, SEARCH])
    add("tools_system_empty", [S("  "), U("x")], tools=[WEATHER])
    add("tools_no_args_fn", [U("ping")], tools=[NOARGS])
    add("tools_no_description", [U("lookup 3")], tools=[NODESC])
    add("tools_no_description_normalized", [U("lookup 3")], tools=[NODESC], normalize_tools=True)
    add("tools_unicode", [U("übersetze")], tools=[UNICODE_TOOL])
    add("tools_normalized_full", [U("x")], tools=[WEATHER, SEARCH], normalize_tools=True)
    add("tools_normalized_extras", [U("x")], tools=[STRICT_TOOL], normalize_tools=True)
    add("tools_raw_extras", [U("x")], tools=[STRICT_TOOL])
    add("tools_empty_list", [U("x")], tools=[])
    add("tools_thinking", [U("Weather in Paris?")], tools=[WEATHER], kwargs={"enable_thinking": True})

    # Tool calls and responses.
    args_zoo = {"s": "plain", "i": 42, "f": 1.5, "f2": 1e-7, "f3": 2.0, "big": 12345678901234567890, "t": True, "n": None,
                "l": [1, "a", None, {"k": 1.0}], "d": {"z": 1, "a": [True, False]}, "u": "ünï 世界 😀", "m": "line1\nline2\n",
                "q": 'say "hi" \\ done', "neg": -3, "negz": -0.0, "empty": "", "el": [], "ed": {}}
    add("call_single", [U("Weather?"), A(None, tool_calls=[call("get_weather", {"city": "Paris", "unit": "celsius"})]), T("18C, sunny")], tools=[WEATHER])
    add("call_content_and_call", [U("Weather?"), A("Let me check.", tool_calls=[call("get_weather", {"city": "Paris"})]), T("18C")], tools=[WEATHER])
    add("call_content_whitespace_only", [U("Weather?"), A("  \n", tool_calls=[call("get_weather", {"city": "Paris"})]), T("18C")], tools=[WEATHER])
    add("call_args_zoo", [U("zoo"), A(None, tool_calls=[call("search", args_zoo)]), T("ok")], tools=[SEARCH])
    add("call_args_string", [U("x"), A(None, tool_calls=[call("get_weather", {"city": "Zürich", "unit": "celsius"}, as_string=True)]), T("ok")], tools=[WEATHER])
    add("call_args_bad_string", [U("x"), A(None, tool_calls=[{"type": "function", "function": {"name": "ping", "arguments": "{not json"}}]), T("ok")], tools=[NOARGS])
    add("call_args_nonobject_string", [U("x"), A(None, tool_calls=[{"type": "function", "function": {"name": "ping", "arguments": "[1,2]"}}]), T("ok")], tools=[NOARGS])
    add("call_args_empty_string", [U("x"), A(None, tool_calls=[{"type": "function", "function": {"name": "ping", "arguments": ""}}]), T("ok")], tools=[NOARGS])
    add("call_args_missing", [U("x"), A(None, tool_calls=[{"type": "function", "function": {"name": "ping"}}]), T("ok")], tools=[NOARGS])
    add("call_two_parallel", [U("both"), A(None, tool_calls=[call("get_weather", {"city": "A"}), call("get_weather", {"city": "B"})]),
                              T("ra"), T("rb")], tools=[WEATHER])
    add("call_three_with_content", [U("all"), A("Checking three.", tool_calls=[call("a", {"x": 1}), call("b", {}), call("c", {"y": [1, 2]})]),
                                    T("1"), T("2"), T("3"), A("Done."), U("thanks")], tools=[WEATHER])
    add("call_empty_tool_calls_list", [U("x"), A("plain", tool_calls=[])])
    add("tool_followed_by_user", [U("w"), A(None, tool_calls=[call("get_weather", {"city": "P"})]), T("sunny"), U("and tomorrow?")], tools=[WEATHER])
    add("tool_followed_by_assistant", [U("w"), A(None, tool_calls=[call("get_weather", {"city": "P"})]), T("sunny"), A("It is sunny.")], tools=[WEATHER])
    add("tool_loop", [U("w"), A(None, tool_calls=[call("get_weather", {"city": "P"})]), T("sunny"),
                      A(None, reasoning_content="more", tool_calls=[call("search", {"query": "x"})]), T("results"),
                      A("Final."), U("next"), A(None, tool_calls=[call("ping", {})]), T("pong")], tools=[WEATHER, SEARCH, NOARGS],
        kwargs={"enable_thinking": True})
    add("tool_parts_content", [U("w"), A(None, tool_calls=[call("get_weather", {"city": "P"})]),
                               T([{"type": "text", "text": "part one"}, {"type": "text", "text": "part two"}])], tools=[WEATHER])
    add("tool_empty_content", [U("w"), A(None, tool_calls=[call("get_weather", {"city": "P"})]), T("")], tools=[WEATHER])
    add("tool_null_content", [U("w"), A(None, tool_calls=[call("get_weather", {"city": "P"})]), T(None)], tools=[WEATHER])
    add("tool_whitespace_content", [U("w"), A(None, tool_calls=[call("get_weather", {"city": "P"})]), T("  \n result \n\n")], tools=[WEATHER])
    add("tool_json_content", [U("w"), A(None, tool_calls=[call("get_weather", {"city": "P"})]), T(json.dumps({"temp": 18, "ok": True}))], tools=[WEATHER])
    add("user_toolresponse_style", [U("w"), A(None, tool_calls=[call("get_weather", {"city": "P"})]),
                                    U("<tool_response>\n18C\n</tool_response>")], tools=[WEATHER])
    add("user_toolresponse_then_real", [U("first"), A("a"), U("<tool_response>\nx\n</tool_response>")], tools=[WEATHER])
    add("tool_first_message", [T("orphan"), U("hi")])

    # Roles.
    add("developer_role", [{"role": "developer", "content": "Dev rules."}, U("Hi")])
    add("developer_and_system", [S("S1"), {"role": "developer", "content": "D1"}, U("Hi")])
    add("developer_parts", [{"role": "developer", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}, U("Hi")], tools=[WEATHER])
    add("system_misplaced_with_developer", [U("Hi"), {"role": "developer", "content": "late"}, A("x"), U("again")])

    # Rejections.
    add("err_no_messages", [])
    add("err_only_assistant", [A("hello")])
    add("err_system_in_middle", [U("a"), S("late"), U("b")])
    add("err_unknown_role", [U("a"), {"role": "function", "content": "x"}])
    add("err_tool_call_no_name", [U("a"), A(None, tool_calls=[{"type": "function", "function": {"arguments": {}}}])])
    add("err_content_number", [{"role": "user", "content": 5}])
    add("err_part_unknown", [U([{"type": "audio", "audio": {}}])])
    add("err_only_tool_responses", [U("<tool_response>\nx\n</tool_response>")])
    add("long_content", [U("lorem ipsum " * 400 + "\n\n" + "x" * 3000)])

    # Qwen3.8 template features (also valid requests for Qwen3.5).
    add("v38_effort_low", [U("Hi")], effort="low")
    add("v38_effort_high", [S("Be brief."), U("Hi")], effort="high")
    add("v38_effort_kwarg_xhigh", [U("Hi")], kwargs={"reasoning_effort": "xhigh"})
    add("v38_effort_low_tools", [S("Sys."), U("Weather?")], tools=[WEATHER], effort="low")
    add("v38_empty_system_low", [S("  "), U("Hi")], effort="low")
    add("v38_history_reasoning", [U("q1"), A("a1", reasoning_content="r1"), U("q2"), A("a2"), U("q3")])
    add("v38_history_no_preserve", [U("q1"), A("a1", reasoning_content="r1"), U("q2")], kwargs={"preserve_thinking": False})
    add("v38_think_in_content", [U("q1"), A("<think>\nr\n</think>\n\nanswer"), U("q2")])
    add("v38_arg_types", [U("w"), A(None, tool_calls=[call("get_weather", {"city": "P", "days": 3, "metric": True, "extra": None, "ratio": 0.5})]), T("ok")], tools=[WEATHER])
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/opt/vllm/models/Qwen3.5-9B")
    ap.add_argument("--out", default="tests/golden/qwen_chat/fixtures.jsonl")
    ap.add_argument("--variant", default="qwen35", choices=["qwen35", "qwen38"])
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model_dir)

    n_ok = n_err = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for name, req in cases():
            line = {"name": name, "request": req}
            messages = server_preprocess(req["messages"])
            tools = req.get("tools")
            if tools is not None and req.get("normalize_tools"):
                tools = [dump_tool(t) for t in tools]
            kwargs = dict(req.get("chat_template_kwargs") or {})
            # The deployment's default, then the request's own settings.
            if args.variant == "qwen38":
                kwargs.setdefault("enable_thinking", True)
                effort = req.get("reasoning_effort") or kwargs.get("reasoning_effort") or "xhigh"
                if effort == "none":
                    kwargs["enable_thinking"] = False
                    effort = "xhigh"
                kwargs["reasoning_effort"] = "xhigh" if effort == "high" else effort
            else:
                kwargs.setdefault("enable_thinking", False)
            if args.variant == "qwen35" and req.get("reasoning_effort") == "none":
                kwargs["enable_thinking"] = False
            try:
                text = tok.apply_chat_template(messages, tools=tools or None, add_generation_prompt=True, tokenize=False, **kwargs)
                ids = tok.apply_chat_template(messages, tools=tools or None, add_generation_prompt=True, tokenize=True, return_dict=False, **kwargs)
                assert ids == tok.encode(text, add_special_tokens=False), name
                line["text"] = text
                line["tokens"] = ids
                n_ok += 1
            except Exception as e:  # the template rejects the request
                line["error"] = str(e)[:200]
                n_err += 1
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    print(args.out, n_ok, "rendered,", n_err, "rejected")


if __name__ == "__main__":
    main()
