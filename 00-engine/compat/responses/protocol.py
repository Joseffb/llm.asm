"""Bounded translation between Responses input and llm.asm's string-only chat."""
import json
from decimal import Decimal, InvalidOperation
import math
import re

BODY_LIMIT = 65536
CHAT_BODY_LIMIT = 23 * 1024  # plus HTTP headers fits bare-metal's 24 KiB TCP buffer
TEXT_LIMIT = 16383
OUTPUT_LIMIT = 32768
CALL_PREFIX = "LLM_ASM_FUNCTION_CALL "
NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
TYPES = {"object": dict, "array": list, "string": str, "boolean": bool,
         "number": (int, float), "integer": int, "null": type(None)}


class Problem(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def require(condition, message, status=400):
    if not condition:
        raise Problem(message, status)


def pack(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def parse(value):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate JSON key")
        return result

    def number(value):
        n = float(value)
        if not math.isfinite(n):
            raise ValueError("invalid JSON number")
        # The argument string later emitted to the caller must keep the original JSON numeric value.
        try:
            if Decimal(value) != Decimal(str(n)):
                raise ValueError("JSON number loses decimal precision")
        except InvalidOperation as exc:
            raise ValueError("JSON number exceeds supported range") from exc
        return n

    obj = json.loads(value, object_pairs_hook=unique, parse_float=number, parse_constant=number)
    # Reject escaped unpaired surrogates before copying a value into a prompt or response.
    pack(obj).encode()
    return obj


def keys(obj, allowed):
    require(isinstance(obj, dict), "Expected an object")
    for name in obj:
        require(name in allowed.split(), f"Unsupported field: {name}")


def valid_name(value):
    return isinstance(value, str) and NAME.fullmatch(value)


def check_schema(s, depth=0):
    require(depth < 12, "Tool schema nesting limit reached")
    keys(s, "type properties required additionalProperties items description enum")
    t = s.get("type")
    require(t is None or isinstance(t, str) and t in TYPES, "Unsupported schema type")
    props = s.get("properties", {})
    req = s.get("required", [])
    require(isinstance(props, dict) and isinstance(req, list) and
            all(isinstance(k, str) for k in req), "Invalid object schema")
    require(type(s.get("additionalProperties", True)) is bool, "Expected boolean additionalProperties")
    if "enum" in s:
        require(isinstance(s["enum"], list) and s["enum"] and
                all(not isinstance(v, (dict, list)) for v in s["enum"]), "Expected nonempty scalar enum")
    for child in props.values():
        check_schema(child, depth + 1)
    if "items" in s:
        check_schema(s["items"], depth + 1)


def same_enum_member(value, member):
    if type(value) in (int, float) and type(member) in (int, float):
        return Decimal(str(value)) == Decimal(str(member))
    return type(value) is type(member) and value == member


def matches(value, s):
    t = s.get("type")
    if t:
        integral = t == "integer" and type(value) is float and value.is_integer()
        if not (isinstance(value, TYPES[t]) or integral) or (type(value) is bool and t in ("number", "integer")):
            return False
    if "enum" in s and not any(same_enum_member(value, member) for member in s["enum"]):
        return False
    if isinstance(value, dict):
        props = s.get("properties", {})
        return (all(k in value for k in s.get("required", [])) and
                all(matches(v, props[k]) if k in props else s.get("additionalProperties", True)
                    for k, v in value.items()))
    if isinstance(value, list) and "items" in s:
        return all(matches(v, s["items"]) for v in value)
    return True


def text_parts(content):
    if isinstance(content, str):
        return content
    require(isinstance(content, list), "Expected text content")
    parts = []
    for part in content:
        keys(part, "type text annotations logprobs")
        require(part.get("type") in ("input_text", "output_text") and isinstance(part.get("text"), str),
                "Only text content parts are supported")
        parts.append(part["text"])
    return "".join(parts)


def tools_for(request):
    tools = request.get("tools", [])
    require(isinstance(tools, list), "Expected tools array")
    schemas = {}
    for tool in tools:
        keys(tool, "type name parameters description strict")
        name = tool.get("name")
        require(tool.get("type") == "function" and valid_name(name) and name not in schemas,
                "Expected uniquely named function tools")
        require(isinstance(tool.get("description", ""), str) and
                (tool.get("strict") is None or type(tool["strict"]) is bool), "Invalid tool definition")
        schema = tool.get("parameters") or {}
        require(tool.get("parameters") is None or isinstance(tool["parameters"], dict), "Invalid parameters")
        check_schema(schema)
        require(schema.get("type", "object") == "object", "Function parameters must describe an object")
        schemas[name] = schema
    choice = request.get("tool_choice", "auto")
    if isinstance(choice, dict):
        keys(choice, "type name")
        name = choice.get("name")
        require(choice.get("type") == "function" and valid_name(name) and name in schemas, "Unknown tool_choice")
        schemas = {name: schemas[name]}
        tools = [t for t in tools if t["name"] == name]
        choice = "required"
    require(choice in ("auto", "required", "none"), "Unsupported tool_choice")
    require(choice != "required" or schemas, "Required tool_choice needs a function")
    if choice == "none":
        return {}, "", False
    instruction = ""
    if tools:
        instruction = ('To propose one function call, start the entire reply with the literal prefix '
                       + repr(CALL_PREFIX) + ' followed by one JSON object {"name":"...","arguments":{...}}. '
                       'Use a declared name and parameters. No markdown or trailing text. '
                       + ("You must propose a call." if choice == "required" else "Otherwise answer directly.")
                       + " Functions: " + pack(tools))
    return schemas, instruction, choice == "required"


def prepare(req, model):
    keys(req, "model instructions input tools tool_choice parallel_tool_calls stream store prompt_cache_key "
              "max_output_tokens include reasoning text")
    require(req.get("model") == model, "Unknown model", 404)
    require(req.get("store", False) is False and type(req.get("stream", False)) is bool,
            "Expected store:false and a boolean stream flag")
    require(type(req.get("parallel_tool_calls", False)) is bool, "Expected boolean parallel_tool_calls")
    require(req.get("prompt_cache_key") is None or isinstance(req["prompt_cache_key"], str), "Invalid prompt_cache_key")
    require(req.get("include", []) in ([], ["reasoning.encrypted_content"]), "Unsupported include")
    require(req.get("reasoning") in (None, {}), "Configure this model without native reasoning controls")
    require(req.get("text", {}) in ({}, {"format": {"type": "text"}}), "Only plain text format is supported")
    limit = req.get("max_output_tokens", 1024)
    require(type(limit) is int and 1 <= limit <= 2048, "max_output_tokens must be 1..2048")
    schemas, instruction, forced = tools_for(req)
    messages = []
    if instruction:
        messages.append({"role": "system", "content": instruction})
    if req.get("instructions") is not None:
        require(isinstance(req["instructions"], str), "Expected string instructions")
        messages.append({"role": "system", "content": req["instructions"]})
    history = req.get("input")
    if isinstance(history, str):
        history = [{"role": "user", "content": history}]
    require(isinstance(history, list) and history, "Expected input text or a nonempty input array")
    seen = set()
    pending = set()
    for item in history:
        require(isinstance(item, dict), "Expected an input item")
        kind = item.get("type", "message")
        if kind == "reasoning":
            # Replay-only metadata. The text engine has no reasoning-state channel.
            continue
        if kind == "message":
            keys(item, "type id status role content phase")
            role = item.get("role")
            require(role in ("user", "system", "developer", "assistant"), "Unknown message role")
            content = text_parts(item.get("content"))
            role = "system" if role == "developer" else role
        elif kind in ("function_call", "function_call_output"):
            call_id = item.get("call_id")
            require(isinstance(call_id, str) and 0 < len(call_id) <= 256, "Invalid call_id")
            if kind == "function_call":
                keys(item, "type id status name arguments call_id")
                name, args = item.get("name"), item.get("arguments")
                require(valid_name(name) and isinstance(args, str) and call_id not in seen, "Invalid historical call")
                try:
                    parsed = parse(args)
                except (ValueError, RecursionError) as exc:
                    raise Problem("Invalid historical arguments") from exc
                require(isinstance(parsed, dict), "Historical arguments must encode an object")
                seen.add(call_id)
                pending.add(call_id)
                role = "assistant"
                content = "Prior function call: " + pack({"call_id": call_id, "name": name, "arguments": parsed})
            else:
                keys(item, "type id status call_id output")
                require(call_id in pending, "Function output requires a unique preceding call with this call_id")
                pending.remove(call_id)
                role = "user"
                content = "Function result: " + pack({"call_id": call_id, "output": text_parts(item.get("output"))})
        else:
            raise Problem("Unsupported input item type")
        messages.append({"role": role, "content": content})
    require(not pending, "Missing function call output")
    require(messages and any(item.get("type") != "reasoning" for item in history), "Missing input")
    require(len(messages) <= 64 and sum(len(m["content"].encode()) for m in messages) <= TEXT_LIMIT,
            "Rendered chat history exceeds engine capacity", 413)
    body = pack({"model": model, "messages": messages, "max_tokens": limit,
                 "stream": True, "stream_options": {"include_usage": True}}).encode()
    require(len(body) <= CHAT_BODY_LIMIT, "Serialized chat exceeds engine capacity", 413)
    return body, schemas, forced


def proposal(text, schemas):
    try:
        call = parse(text[len(CALL_PREFIX):])
        if (isinstance(call, dict) and set(call) == {"name", "arguments"} and valid_name(call["name"]) and
                call["name"] in schemas and isinstance(call["arguments"], dict) and
                matches(call["arguments"], schemas[call["name"]])):
            return call["name"], pack(call["arguments"])
    except (ValueError, RecursionError):
        pass
    raise Problem("Invalid function proposal from engine", 502)
