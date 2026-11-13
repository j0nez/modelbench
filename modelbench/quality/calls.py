"""Tool calls in and out: BFCL's and xlam's function descriptions as OpenAI tool schemas (names a server accepts, mapped
back afterwards), arguments as a string (OpenAI, llama.cpp, LM Studio) or an object (Ollama native), and calls written
as JSON in the answer text (the prompting handler, which measures the model apart from the server's tool parser)."""

import json
import re

# BFCL's type names -> JSON schema (bfcl_eval/constants/type_mappings.py GORILLA_TO_OPENAPI, the Python ones)
BFCL_TYPES = {"integer": "integer", "number": "number", "float": "number", "string": "string", "boolean": "boolean",
              "bool": "boolean", "array": "array", "list": "array", "dict": "object", "object": "object",
              "tuple": "array", "any": "string"}
# xlam's Python type hints (`List[int]`, `str, optional`) -> JSON schema, by the hint's outer name
XLAM_TYPES = {"str": "string", "int": "integer", "float": "number", "bool": "boolean", "list": "array",
              "tuple": "array", "set": "array", "dict": "object"}


def tool_name(name):
    """A function name as OpenAI-style tool APIs accept it (`^[a-zA-Z0-9_-]{1,64}$`): `math.factorial` ->
    `math_factorial`."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", name)[:64]


def _schema(spec):
    """A BFCL parameter spec as JSON schema: its type names converted, nested items and properties too."""
    out = {k: v for k, v in spec.items() if k not in ("type", "items", "properties")}
    if "type" in spec:
        out["type"] = BFCL_TYPES.get(spec["type"], "string")
    if "items" in spec:
        out["items"] = _schema(spec["items"])
    if "properties" in spec:
        out["properties"] = {k: _schema(v) for k, v in spec["properties"].items()}
    return out


def bfcl_tool(function):
    """A BFCL function description as an OpenAI tool."""
    params = _schema(function.get("parameters") or {"type": "dict", "properties": {}})
    params["type"] = "object"
    return {"type": "function", "function": {"name": tool_name(function["name"]),
                                             "description": function.get("description", ""), "parameters": params}}


def _xlam_type(hint):
    outer = re.split(r"[\[,]", str(hint or "str"))[0].strip().lower()
    return XLAM_TYPES.get(outer, "string")


def xlam_tool(tool):
    """An xlam tool ({name, description, parameters: {param: {type, description, default}}}) as an OpenAI tool;
    a parameter is required unless its type says `optional`."""
    params = tool.get("parameters") or {}
    properties = {}
    for name, spec in params.items():
        properties[name] = {"type": _xlam_type(spec.get("type")), "description": spec.get("description", "")}
        if properties[name]["type"] == "array":
            properties[name]["items"] = {}
    required = [n for n, spec in params.items() if "optional" not in str(spec.get("type", ""))]
    return {"type": "function", "function": {"name": tool_name(tool["name"]), "description": tool.get(
        "description", ""), "parameters": {"type": "object", "properties": properties, "required": required}}}


def parse_arguments(raw):
    """A call's arguments as a dict, from a JSON string or an object: (arguments, None) or (None, the error)."""
    if isinstance(raw, dict):
        return raw, None
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}, None
    try:
        value = json.loads(raw)
    except (TypeError, ValueError) as exc:
        return None, f"arguments are not JSON: {exc}"
    return (value, None) if isinstance(value, dict) else (None, f"arguments are a {type(value).__name__}, not an "
                                                                "object")


FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def _json_start(text):
    """Where the first JSON array or object in `text` starts, or -1."""
    found = [i for i in (text.find("["), text.find("{")) if i >= 0]
    return min(found) if found else -1


def calls_from_text(text):
    """The calls an answer writes as JSON ([{name, arguments}], one such object, or `parameters` for `arguments`):
    (calls, None); ([], None) for plain text without JSON; ([], error) for JSON that doesn't parse or isn't calls."""
    text = text or ""
    fenced = FENCE.search(text)
    body = fenced.group(1) if fenced else text
    start = _json_start(body)
    if start < 0:
        return [], None
    try:
        value, _end = json.JSONDecoder().raw_decode(body[start:])
    except ValueError as exc:
        return [], f"the answer's JSON doesn't parse: {exc}"
    items = value if isinstance(value, list) else [value]
    found = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            return [], "the answer's JSON is not a list of {name, arguments} calls"
        args, error = parse_arguments(item.get("arguments", item.get("parameters")))
        if error:
            return [], error
        found.append({"name": item["name"], "arguments": args})
    return found, None


TEXT_PROMPT = """You can call these functions:

{functions}

If one or more of them answer the request, reply with only a JSON array of the calls, nothing else:
[{{"name": "<function name>", "arguments": {{"<parameter>": <value>}}}}]
If none of them fits, say so in plain text and write no JSON."""


def text_prompt(functions):
    """The system prompt of the JSON-in-text handler for these function descriptions (shown as given)."""
    return TEXT_PROMPT.format(functions=json.dumps(functions, indent=1, ensure_ascii=False))
