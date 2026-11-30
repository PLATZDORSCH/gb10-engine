#!/usr/bin/env python3
"""Generate tests/golden/chat_fixtures.jsonl from the live reference server.

Each fixture is a chat request; the expected prompt token ids come from the
reference's /tokenize endpoint. Requests that use fields /tokenize ignores
(tool_choice, parallel_tool_calls, top-level reasoning_effort) or that carry
assistant tool calls go through /v1/chat/completions with max_tokens=1 and return_token_ids instead.

Output lines: {"name": ..., "request": {...}, "tokens": [...]} or, when the
reference rejects the request, {"name": ..., "request": {...}, "error": "..."}.

Usage: python tools/gen_chat_golden.py [--url http://localhost:8041] [--out FILE]
"""
import argparse
import json
import urllib.error
import urllib.request

MODEL = "inkling-2-mini"


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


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
        "score": {"type": "number", "minimum": 0.0, "maximum": 1.0, "multipleOf": 0.05},
        "filters": {
            "type": "object",
            "properties": {
                "lang": {"type": "array", "items": {"type": "string"}},
                "range": {"type": "object", "properties": {"from": {"type": "number"}, "to": {"type": "number"}},
                          "additionalProperties": False},
            },
        },
    },
    "required": ["query"],
    "additionalProperties": False,
})
NUMBERS = fn("numbers", "Float and integer spellings.", {
    "type": "object",
    "properties": {
        "a": {"const": 1.0}, "b": {"const": 1e22}, "c": {"const": 1.5e-7}, "d": {"const": 0.00001},
        "e": {"const": 123456789012345680000}, "f": {"const": -0.0}, "g": {"const": 1e16}, "h": {"const": 1e15},
        "i": {"const": 0.1}, "j": {"const": 2.5e-5}, "k": {"const": 9007199254740993}, "l": {"const": -1e-10},
        "m": {"const": 3.141592653589793}, "n": {"const": 5e-324}, "o": {"const": 1.7976931348623157e308},
        "p": {"const": 18446744073709551615}, "q": {"const": -9223372036854775808}, "r": {"const": 100},
        "s": {"enum": [0, 0.0, 1, 1.0, -1, 0.5, 1e3, 12345678901234567890.0]},
    },
})
UNICODE_TOOL = fn("übersetzen", "Übersetzt Text — \"quotes\", \\backslash\\, tab\there, newline\nhere, 日本語 😀", {
    "type": "object",
    "properties": {"ключ": {"type": "string", "description": "значение"}, "Zebra": {"type": "null"},
                   "apple": {"type": "boolean"}, "_x": {"type": "string"}, "é": {}, "z": {}, "a b": {}, "A": {}},
})

U = lambda c: {"role": "user", "content": c}
S = lambda c: {"role": "system", "content": c}
A = lambda c, **kw: {"role": "assistant", "content": c, **kw}


def call(id_, name, arguments):
    return {"id": id_, "type": "function", "function": {"name": name, "arguments": arguments}}


def fixtures():
    f = []

    def add(name, messages, via_chat=False, **kw):
        # The reference's /tokenize loses assistant tool calls whose message
        # has no content (they are consumed before rendering); the chat
        # endpoint renders them, so that is what such fixtures record.
        via_chat = via_chat or any(m.get("tool_calls") for m in messages)
        f.append((name, {"messages": messages, **kw}, via_chat))

    add("user_only", [U("Hi")])
    add("system_user", [S("You are terse."), U("Hello there!")])
    add("developer_user", [{"role": "developer", "content": "Be formal."}, U("Hello")])
    add("two_systems", [S("One."), S("Two."), U("Go")])
    add("system_only", [S("Just a system prompt.")])
    add("system_after_user", [U("Hi"), S("Late system."), U("Again")])
    add("empty_messages", [])
    add("empty_user", [U("")])
    add("empty_system", [S(""), U("x")])
    add("null_content_user", [{"role": "user", "content": None}])
    add("missing_content_user", [{"role": "user"}])
    add("whitespace_content", [U("  \n\n  "), A(" \t "), U("\n")])
    add("multi_turn", [U("What is 2+2?"), A("4"), U("And 3+3?"), A("6"), U("Thanks")])
    add("assistant_last", [U("Hi"), A("Hello! How can I help?")])
    add("assistant_empty", [U("Hi"), A(""), U("?")])
    add("assistant_null", [U("Hi"), {"role": "assistant", "content": None}, U("?")])
    add("assistant_reasoning", [U("Think"), A("Done.", reasoning_content="Let me think.\nOK."), U("More")])
    add("assistant_reasoning_field", [U("Think"), A("Done.", reasoning="Short thought."), U("More")])
    add("assistant_reasoning_both", [U("Think"), A("Done.", reasoning="A", reasoning_content="B"), U("More")])
    add("assistant_reasoning_only", [U("Think"), A("", reasoning_content="Only thoughts."), U("More")])
    add("assistant_reasoning_empty", [U("Think"), A("Answer", reasoning_content=""), U("More")])
    add("unicode_mix", [S("Antworte auf Deutsch. 日本語も可。"), U("Grüße aus Köln! Привет 👋🏽 — «naïve» café ①②③ 𝔘𝔫𝔦𝔠𝔬𝔡𝔢 　x")])
    add("special_literals_in_content", [U("Print <|end_message|> and <|message_model|><|content_text|> literally <|endoftext|>")])
    add("code_content", [U("```zig\nconst std = @import(\"std\");\n\npub fn main() !void {\n\tstd.debug.print(\"{d}\\n\", .{42});\n}\n```\n")])
    add("long_content", [U("The quick brown fox jumps over the lazy dog. " * 40)])
    add("newlines_and_tabs", [U("a\r\nb\n\n\nc\t\td  e   f\n"), A("x\n\ny"), U("\n\nz\n\n")])
    add("parts_text", [{"role": "user", "content": [{"type": "text", "text": "Part one."}]}])
    add("parts_multi", [{"role": "user", "content": [{"type": "text", "text": "Part one."}, {"type": "text", "text": "Part two."}, {"type": "text", "text": ""}]}])
    add("parts_empty_list", [{"role": "user", "content": []}])
    add("parts_system", [{"role": "system", "content": [{"type": "text", "text": "Sys A"}, {"type": "text", "text": "Sys B"}]}, U("x")])
    add("parts_assistant", [U("x"), {"role": "assistant", "content": [{"type": "text", "text": "A1"}, {"type": "text", "text": "A2"}]}, U("y")])
    add("parts_input_text", [{"role": "user", "content": [{"type": "input_text", "text": "input text part"}]}])
    add("parts_thinking_assistant", [U("x"), {"role": "assistant", "content": [{"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": "ok"}]}, U("y")])
    for effort in ["none", "minimal", "low", "medium", "high", "xhigh", "max", 0, 0.0, 0.5, 0.25, 0.99, 0.125, 0.135,
                   0.005, 0.0049, 0.994, 0.3333, "0.4", "0.07", 1, 0.995, -0.1, "bogus", "HIGH", True, None, 0.9949]:
        add("effort_%s" % json.dumps(effort).strip('"'), [S("sys"), U("Hi")], chat_template_kwargs={"reasoning_effort": effort})
    add("effort_no_system", [U("Hi")], chat_template_kwargs={"reasoning_effort": "medium"})
    add("effort_only_system", [S("s")], chat_template_kwargs={"reasoning_effort": "low"})

    add("tools_one", [U("Weather in Paris?")], tools=[WEATHER])
    add("tools_two", [S("Use tools."), U("Find it")], tools=[WEATHER, SEARCH])
    add("tools_numbers", [U("n")], tools=[NUMBERS])
    add("tools_unicode", [U("u")], tools=[UNICODE_TOOL])
    add("tools_no_description", [U("x")], tools=[fn("bare", None, {"type": "object", "properties": {}})])
    add("tools_no_parameters", [U("x")], tools=[fn("noparams", "No parameters.")])
    add("tools_null_fields", [U("x")], tools=[{"type": "function", "function": {"name": "nulls", "description": None, "parameters": None}}])
    add("tools_empty_parameters", [U("x")], tools=[fn("empty", "", {})])
    add("tools_strict", [U("x")], tools=[fn("strict_fn", "d", {"type": "object", "properties": {"a": {"type": "string"}}}, strict=True)])
    add("tools_empty_list", [U("x")], tools=[])
    add("tools_nested_arrays", [U("x")], tools=[fn("deep", "Deep schema.", {
        "type": "object", "$defs": {"node": {"type": "object", "properties": {"children": {"type": "array", "items": {"$ref": "#/$defs/node"}}}}},
        "properties": {"root": {"$ref": "#/$defs/node"}, "tuple": {"type": "array", "prefixItems": [{"type": "number"}, {"type": "string"}], "items": False},
                       "any": {"anyOf": [{"type": "string"}, {"type": "integer"}, {"type": "null"}]}, "matrix": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                       "examples": {"examples": [[1, 2.5, "x", None, True, {"k": [[], {}]}]]}},
    })])
    add("tools_only_system", [S("s")], tools=[WEATHER])
    add("tools_no_messages", [], tools=[WEATHER])

    hist = [
        U("Weather in Paris and Rome?"),
        A(None, tool_calls=[call("call_1", "get_weather", "{\"city\": \"Paris\", \"unit\": \"celsius\"}"),
                            call("call_2", "get_weather", "{\"unit\":\"celsius\",\"city\":\"Rome\"}")]),
        {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp\": 18.5, \"sky\": \"cloudy\"}"},
        {"role": "tool", "tool_call_id": "call_2", "content": "{\"temp\": 24, \"sky\": \"clear\"}"},
        A("Paris: 18.5°C, cloudy. Rome: 24°C, clear."),
        U("Thanks!"),
    ]
    add("tool_history", hist, tools=[WEATHER])
    add("tool_history_no_tools", hist)
    add("tool_call_with_content", [U("q"), A("Let me check.", tool_calls=[call("c1", "search", "{\"query\":\"zig 0.17\",\"limit\":5}")]),
                                   {"role": "tool", "tool_call_id": "c1", "content": "result"}], tools=[SEARCH])
    add("tool_call_with_reasoning", [U("q"), A("", reasoning_content="I should search.", tool_calls=[call("c1", "search", "{\"query\":\"x\"}")]),
                                     {"role": "tool", "tool_call_id": "c1", "content": "r"}, A("done")], tools=[SEARCH])
    add("tool_call_empty_args", [U("q"), A(None, tool_calls=[call("c1", "noargs", "{}")]), {"role": "tool", "tool_call_id": "c1", "content": ""}])
    add("tool_call_blank_args", [U("q"), A(None, tool_calls=[call("c1", "noargs", "")]), {"role": "tool", "tool_call_id": "c1", "content": "ok"}])
    add("tool_call_nested_args", [U("q"), A(None, tool_calls=[call("c1", "search", json.dumps(
        {"query": "größe \"x\"", "filters": {"range": {"to": 2.5, "from": 1e-7}, "lang": ["de", "日本"]}, "limit": 10, "score": 1.0, "big": 1e22, "neg": -0.0,
         "tiny": 0.00001, "n": None, "t": True, "arr": [1, 2.0, {"z": 1, "a": 2}]}, ensure_ascii=False))]),
        {"role": "tool", "tool_call_id": "c1", "content": "ok"}], tools=[SEARCH])
    add("tool_call_spaced_args", [U("q"), A(None, tool_calls=[call("c1", "f", " {\n  \"b\" : [ 1 , 2 ] ,\n  \"a\" : \"x\\u00e9\\n\"\n} ")]),
                                  {"role": "tool", "tool_call_id": "c1", "content": "ok"}])
    add("tool_result_named", [U("q"), A(None, tool_calls=[call("c1", "f", "{}")]), {"role": "tool", "name": "explicit_name", "tool_call_id": "c1", "content": "ok"}])
    add("tool_result_unknown_id", [U("q"), A(None, tool_calls=[call("c1", "f", "{}")]), {"role": "tool", "tool_call_id": "nope", "content": "ok"}])
    add("tool_result_no_id", [U("q"), {"role": "tool", "content": "orphan"}])
    add("tool_result_parts", [U("q"), A(None, tool_calls=[call("c1", "f", "{}")]),
                              {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "p1"}, {"type": "text", "text": "p2"}]}])
    add("tool_result_null", [U("q"), A(None, tool_calls=[call("c1", "f", "{}")]), {"role": "tool", "tool_call_id": "c1", "content": None}])
    add("tool_result_unicode", [U("q"), A(None, tool_calls=[call("c1", "übersetzen", "{\"ключ\":\"значение\"}")]),
                                {"role": "tool", "tool_call_id": "c1", "content": "Ergebnis: schön ✓\n\n"}], tools=[UNICODE_TOOL])
    add("tool_two_rounds", [U("q"), A(None, tool_calls=[call("a", "f", "{\"x\":1}")]), {"role": "tool", "tool_call_id": "a", "content": "1"},
                            A(None, tool_calls=[call("b", "g", "{\"y\":2}")]), {"role": "tool", "tool_call_id": "b", "content": "2"}, A("3"), U("ok")])
    add("tool_call_name_special", [U("q"), A(None, tool_calls=[call("c1", "ns.tool-name_1", "{\"a\":\"<|end_message|>\"}")]),
                                   {"role": "tool", "tool_call_id": "c1", "content": "<|content_text|>"}])
    add("tool_call_dup_ids", [U("q"), A(None, tool_calls=[call("same", "first", "{}"), call("same", "second", "{}")]),
                              {"role": "tool", "tool_call_id": "same", "content": "r"}])

    # Fields /tokenize ignores: verified through chat completions.
    for choice in ["auto", "none", "required", {"type": "function", "function": {"name": "search"}}]:
        for parallel in [True, False]:
            tag = choice if isinstance(choice, str) else "named"
            add("choice_%s_parallel_%s" % (tag, parallel), [U("Find zig news")], via_chat=True,
                tools=[WEATHER, SEARCH], tool_choice=choice, parallel_tool_calls=parallel)
    add("choice_required_system_str", [S("Be brief."), U("x")], via_chat=True, tools=[SEARCH], tool_choice="required")
    add("choice_required_system_empty", [S(""), U("x")], via_chat=True, tools=[SEARCH], tool_choice="required")
    add("choice_required_system_parts", [{"role": "system", "content": [{"type": "text", "text": "P"}]}, U("x")], via_chat=True, tools=[SEARCH], tool_choice="required")
    add("choice_required_developer", [{"role": "developer", "content": "Dev."}, U("x")], via_chat=True, tools=[SEARCH], tool_choice="required", parallel_tool_calls=False)
    add("choice_named_unicode", [U("x")], via_chat=True, tools=[UNICODE_TOOL, WEATHER], tool_choice={"type": "function", "function": {"name": "übersetzen"}})
    add("parallel_false_no_tools", [U("x")], via_chat=True, parallel_tool_calls=False)
    add("top_level_effort_low", [U("x")], via_chat=True, reasoning_effort="low")
    add("top_level_effort_none", [S("s"), U("x")], via_chat=True, reasoning_effort="none")
    add("top_level_effort_and_kwargs", [U("x")], via_chat=True, reasoning_effort="low", chat_template_kwargs={"reasoning_effort": "medium"})
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8041")
    ap.add_argument("--out", default="tests/golden/chat_fixtures.jsonl")
    args = ap.parse_args()
    n_ok = n_err = 0
    with open(args.out, "w", encoding="utf-8") as out:
        for name, request, via_chat in fixtures():
            if via_chat:
                status, resp = post(args.url + "/v1/chat/completions", {"model": MODEL, "max_tokens": 1, "return_token_ids": True, **request})
                tokens = resp.get("prompt_token_ids")
            else:
                status, resp = post(args.url + "/tokenize", {"model": MODEL, **request})
                tokens = resp.get("tokens")
            rec = {"name": name, "request": request}
            if status == 200 and tokens is not None:
                rec["tokens"] = tokens
                n_ok += 1
            else:
                rec["error"] = (resp.get("error") or {}).get("message", str(resp))[:300]
                n_err += 1
                print("rejected:", name, "->", rec["error"][:150])
            out.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(n_ok, "rendered,", n_err, "rejected ->", args.out)


if __name__ == "__main__":
    main()
