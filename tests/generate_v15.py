"""Regenerate only from the local Nano tekken.json, with mistral-common==1.13.1."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

path = Path(sys.argv[1])
assert importlib.metadata.version("mistral-common") == "1.13.1"
digest = hashlib.sha256(path.read_bytes()).hexdigest()
assert digest == "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"
tok = MistralTokenizer.from_file(path)
cases = []


def case(label, messages, **kwargs):
    request = {"messages": messages, **kwargs}
    result = tok.encode_chat_completion(ChatCompletionRequest.model_validate(request))
    cases.append(dict(label=label, request=request, text=result.text, tokens=result.tokens))


def msg(role, text, **kw):
    return dict(role=role, content=text, **kw)


def call(cid, name, args):
    return dict(id=cid, type="function", function=dict(name=name, arguments=args))


def result(cid, text):
    return msg("tool", text, tool_call_id=cid)


a, b = "call_chonk_0001", "call_chonk_0000"
schema = {"type": "object", "properties": {"z": {"type": "string"}, "a": {"type": "integer"}},
          "required": ["z", "a"], "additionalProperties": False}
tools = [
    {"function": {"parameters": schema, "strict": True, "name": "search_files"}, "type": "function"},
    {"type": "function", "function": {"parameters": {"type": "object", "properties": {}},
                                      "name": "read_file", "description": "Read: café, β"}},
]
start = [msg("system", "Be brief."), msg("user", "Which files?")]
first = call(a, "search_files", '{"z":"é, x:y","a":2}')
second = call(b, "read_file", {})
recent = start + [msg("assistant", None, tool_calls=[first]), result(a, 'raw: {"a":1}')]
case("recent", recent, tools=tools, reasoning_effort="low")
case("changed-id", start + [msg("assistant", None, tool_calls=[dict(first, id="abcdef123")]),
                            result("abcdef123", 'raw: {"a":1}')], tools=tools, reasoning_effort="low")
case("parallel-reversed", start + [msg("assistant", "Checking.", tool_calls=[first, second]),
     result(b, "SECOND"), result(a, "FIRST")], tools=tools, reasoning_effort="max")
case("past-and-recent", recent + [msg("assistant", "Done."), msg("user", "Again"),
     msg("assistant", None, tool_calls=[second]), result(b, "日本語")], tools=tools, reasoning_effort="high")
case("next-user", recent + [msg("user", "Retry")])
case("settings-default", start)
case("two-system", [msg("system", "First"), *start], reasoning_effort="low")
case("json-object", start, response_format={"type": "json_object"})
case("settings-schema", start, tools=tools, reasoning_effort="max",
     response_format={"type": "json_schema", "json_schema": {"name": "data", "schema": schema}})
case("structured-args", start + [msg("assistant", None, tool_calls=[call(a, "search_files",
     {"z": [True, None, 1.0, 1e-6, {"x": "one\ntwo"}], "a": "a,b:c"})]), result(a, "ok")])
case("args-string", start + [msg("assistant", None, tool_calls=[call(a, "search_files",
     ' { "z" : [1, 2], "a": "a:b,c" } ')]), result(a, "ok")])
case("literal-markers", start + [msg("assistant", None, tool_calls=[first]),
     result(a, "literal [CALL_ID] and [TOOL_CONTENT]")], reasoning_effort="high")
out = dict(mistral_common="1.13.1", tekken_sha256=digest, cases=cases)
Path(__file__).with_name("tekken_v15.json").write_text(json.dumps(out, ensure_ascii=False, indent=None,
    separators=(",", ":")).replace('},{"label":', '},\n{"label":') + "\n")
