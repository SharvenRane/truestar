"""MCP tool annotations and the explain_code tool (in process, builtin transport handler)."""

import sys

from truestar import mcp_server
from truestar.mcp_server import TOOLS, handle

# ToolAnnotations fields in the MCP spec 2025-11-25 schema (title is set on the tool itself)
SPEC_HINTS = {"readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"}


def _list():
    return handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]


def _call(name, arguments):
    res = handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                  "params": {"name": name, "arguments": arguments}})["result"]
    return res["structuredContent"], res["isError"]


def test_every_tool_carries_spec_annotations():
    tools = _list()
    assert tools and all("annotations" in t for t in tools)
    for t in tools:
        a = t["annotations"]
        assert set(a) <= SPEC_HINTS and all(isinstance(v, bool) for v in a.values()), t["name"]
        assert a["openWorldHint"] is False and "readOnlyHint" in a
        if not a["readOnlyHint"]:
            assert {"destructiveHint", "idempotentHint"} <= set(a), t["name"]


def test_tools_that_overwrite_files_say_so():
    ann = {t["name"]: t["annotations"] for t in _list()}
    for name in ("record", "export_model"):
        assert ann[name]["readOnlyHint"] is False and ann[name]["destructiveHint"] is True
    for name in ("check_model", "grad_check", "diff"):
        assert ann[name]["readOnlyHint"] is False and ann[name]["destructiveHint"] is False
    for name in ("list_backends", "first_divergence", "explain_code"):
        assert ann[name]["readOnlyHint"] is True


def test_explain_code_tool_answers_in_process_without_torch():
    torch_before = "torch" in sys.modules
    doc, is_error = _call("explain_code", {"codes": ["ts10", "TS020", "nope"]})
    assert is_error is False
    assert [r["code"] for r in doc["codes"]] == ["TS010", "TS020"] and doc["unknown"] == ["nope"]
    assert set(doc["codes"][0]) == {"code", "severity", "slug", "meaning", "fix", "url"}
    assert doc["codes"][0]["url"] == "https://sharvenrane.github.io/truestar/ERRORS/#ts010"
    if not torch_before:
        assert "torch" not in sys.modules


def test_explain_code_rejects_bad_arguments():
    assert _call("explain_code", {"codes": []})[1] is True
    assert _call("explain_code", {"codes": [1]})[1] is True
    assert _call("explain_code", {})[1] is True


def test_sdk_tool_list_passes_annotations_when_the_sdk_has_them():
    class Ann:
        def __init__(self, **kw):
            self.kw = kw

    class Tool:
        def __init__(self, **kw):
            self.kw = kw

    class Types:
        ToolAnnotations = Ann

    Types.Tool = Tool
    tools = mcp_server._sdk_tools(Types)
    assert len(tools) == len(TOOLS)
    assert all(t.kw["annotations"].kw == TOOLS[i]["annotations"] for i, t in enumerate(tools))

    class OldTypes:
        pass

    OldTypes.Tool = Tool
    assert all("annotations" not in t.kw for t in mcp_server._sdk_tools(OldTypes))
