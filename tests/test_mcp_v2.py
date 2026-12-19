"""MCP server v2 (docs/MCP_SERVER.md): spec 2026-07-28 stateless requests and server/discover next to the
2025 initialize handshake, outputSchema on every tool, the environment, compile_native, run_artifact,
certify and bisect tools, progress notifications, cancellation, resources and the tasks extension.

Every test here fails on the tree before MCP v2 (no server/discover, no resultType, no new tools, a stdio
loop that answered one message at a time and ignored notifications/cancelled)."""

import hashlib
import importlib.util
import json
import os
import queue
import subprocess
import sys
import threading
import time

import pytest

import truestar
from truestar import mcp_server
from truestar.mcp_server import call_tool, handle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
V = "2026-07-28"
TASKS = "io.modelcontextprotocol/tasks"
numba = pytest.mark.skipif(importlib.util.find_spec("numba") is None, reason="the CPU compiled executor needs numba")

CLEAN = """
import torch
def get_model():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.ReLU())
def get_inputs():
    torch.manual_seed(1)
    return torch.randn(5, 4)
"""

# stands in for `python -m truestar`: writes its pid, a stderr line per tick, then one agent JSON document
SLOW = """
import json, os, sys, time
with open({pidfile!r}, "w") as f:
    f.write(str(os.getpid()))
for i in range({ticks}):
    print("tick %d" % i, file=sys.stderr, flush=True)
    time.sleep(0.1)
print(json.dumps({{"schema_version": 1, "tool": "truestar", "command": "check", "status": "ok",
                  "exit_code": 0, "codes": [], "next_actions": []}}))
"""


def _meta(caps=None, **extra):
    d = {"io.modelcontextprotocol/protocolVersion": V, "io.modelcontextprotocol/clientCapabilities": caps or {}}
    d.update(extra)
    return d


def _req(method, params=None, id_=1):
    m = {"jsonrpc": "2.0", "id": id_, "method": method}
    if params is not None:
        m["params"] = params
    return m


def _is(v, t):
    return {"object": isinstance(v, dict), "array": isinstance(v, list), "string": isinstance(v, str),
            "integer": isinstance(v, int) and not isinstance(v, bool),
            "number": isinstance(v, (int, float)) and not isinstance(v, bool),
            "boolean": isinstance(v, bool), "null": v is None}[t]


def _valid(value, schema, path="$"):
    """A small JSON Schema check: type (one or a list), required, properties and items."""
    t = schema.get("type")
    if t is not None:
        assert any(_is(value, x) for x in (t if isinstance(t, list) else [t])), f"{path}: {value!r} is not {t}"
    if isinstance(value, dict):
        for k in schema.get("required", []):
            assert k in value, f"{path}: {k} missing"
        for k, sub in schema.get("properties", {}).items():
            if k in value:
                _valid(value[k], sub, f"{path}.{k}")
    if isinstance(value, list) and "items" in schema:
        for i, v in enumerate(value):
            _valid(v, schema["items"], f"{path}[{i}]")


def _schema(name):
    return next(t for t in mcp_server.TOOLS if t["name"] == name)["outputSchema"]


def _alive(pid):
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError, OSError):
        return False
    return True


@pytest.fixture
def slow(monkeypatch, tmp_path):
    """slow(ticks) makes every tool's child the SLOW script; returns the file its pid goes to."""

    def make(ticks):
        n = len(list(tmp_path.glob("slow*.py")))
        pidfile = tmp_path / f"pid{n}"
        script = tmp_path / f"slow{n}.py"
        script.write_text(SLOW.format(pidfile=str(pidfile), ticks=ticks))
        monkeypatch.setattr(mcp_server, "_truestar_argv", lambda: [sys.executable, str(script)])
        return pidfile

    return make


def _wait_for(pred, seconds=60.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        v = pred()
        if v:
            return v
        time.sleep(0.05)
    raise AssertionError("timed out waiting")


class Stdio:
    """serve_builtin on a thread, over two OS pipes; every line it writes lands in a queue."""

    def __init__(self):
        r1, w1 = os.pipe()
        r2, w2 = os.pipe()
        self.to_server = os.fdopen(w1, "wb", buffering=0)
        server_in, server_out = os.fdopen(r1, "rb"), os.fdopen(w2, "wb")
        self.lines = queue.Queue()

        def serve():
            try:
                mcp_server.serve_builtin(server_in, server_out)
            finally:
                server_out.close()

        def pump():
            with os.fdopen(r2, "rb") as f:
                for line in f:
                    self.lines.put(json.loads(line))
            self.lines.put(None)

        self.server = threading.Thread(target=serve, daemon=True)
        self.reader = threading.Thread(target=pump, daemon=True)
        self.server.start()
        self.reader.start()

    def send(self, obj):
        self.to_server.write((json.dumps(obj) + "\n").encode())

    def until(self, pred, seconds=60.0):
        seen = []
        end = time.monotonic() + seconds
        while True:
            m = self.lines.get(timeout=max(0.01, end - time.monotonic()))
            assert m is not None, f"server closed its output; saw {seen}"
            seen.append(m)
            if pred(m):
                return seen

    def close(self):
        self.to_server.close()
        self.server.join(60)
        rest = []
        while True:
            m = self.lines.get(timeout=60)
            if m is None:
                return rest
            rest.append(m)


# ----------------------------------------------------------------------------- protocol


def test_server_discover_names_versions_capabilities_and_cache_hints():
    r = handle(_req("server/discover", {}))["result"]
    assert r["resultType"] == "complete"
    assert r["supportedVersions"][0] == V and "2025-11-25" in r["supportedVersions"]
    assert {"tools", "resources"} <= set(r["capabilities"])
    assert r["capabilities"]["extensions"] == {TASKS: {}}
    assert isinstance(r["ttlMs"], int) and r["ttlMs"] >= 0 and r["cacheScope"] in ("public", "private")
    assert r["_meta"]["io.modelcontextprotocol/serverInfo"] == {"name": "truestar", "version": truestar.__version__}
    assert r["instructions"] == mcp_server.INSTRUCTIONS


def test_stateless_requests_need_no_initialize():
    a = handle(_req("tools/list", {"_meta": _meta()}))["result"]
    b = handle(_req("tools/list", {"_meta": _meta()}, id_=2))["result"]
    assert a["resultType"] == "complete" and a["cacheScope"] == "public" and a["ttlMs"] > 0
    assert [t["name"] for t in a["tools"]] == [t["name"] for t in b["tools"]] == \
        [t["name"] for t in mcp_server.TOOLS]  # deterministic order
    r = handle(_req("tools/call", {"name": "explain_code", "arguments": {"codes": ["TS010"]},
                                   "_meta": _meta()}, id_=3))["result"]
    assert r["resultType"] == "complete" and r["isError"] is False
    assert r["structuredContent"]["codes"][0]["code"] == "TS010"
    assert "io.modelcontextprotocol/serverInfo" in r["_meta"]


def test_unsupported_protocol_version_is_refused_with_the_supported_list():
    e = handle(_req("tools/list", {"_meta": dict(_meta(), **{"io.modelcontextprotocol/protocolVersion":
                                                                 "2099-01-01"})}))["error"]
    assert e["code"] == -32022
    assert e["data"]["requested"] == "2099-01-01" and V in e["data"]["supported"]


def test_the_2025_initialize_path_is_unchanged():
    init = handle(_req("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                      "clientInfo": {"name": "t", "version": "0"}}))["result"]
    assert init["protocolVersion"] == "2025-06-18" and "tools" in init["capabilities"]
    assert "resultType" not in init
    assert handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    tl = handle(_req("tools/list", id_=2))["result"]
    assert set(tl) == {"tools"}
    assert handle(_req("ping", id_=3))["result"] == {}
    res = handle(_req("tools/call", {"name": "explain_code", "arguments": {"codes": ["TS010"]}}, id_=4))
    assert set(res["result"]) == {"content", "structuredContent", "isError"}
    assert handle(_req("tools/call", {"name": "nope", "arguments": {}}, id_=5))["error"]["code"] == -32602


# ----------------------------------------------------------------------------- tools and outputSchema


def test_every_tool_has_an_output_schema_its_results_and_refusals_meet():
    from truestar.agent import error_to_agent

    for t in mcp_server.TOOLS:
        s = t["outputSchema"]
        assert s["type"] == "object" and s["properties"], t["name"]
        doc, err = call_tool(t["name"], {"no_such_argument": 1})
        assert err is True
        _valid(doc, s)
        if "schema_version" in s["properties"]:
            _valid(dict(error_to_agent("TS021", "x"), command=t["name"]), s)
    doc, err = call_tool("explain_code", {"codes": ["ts10", "nope"]})
    assert err is False
    _valid(doc, _schema("explain_code"))
    bad = {"codes": [{"code": 10}]}
    with pytest.raises(AssertionError):
        _valid(bad, _schema("explain_code"))


def test_new_tools_are_listed_with_arguments_and_annotations():
    by = {t["name"]: t for t in mcp_server.TOOLS}
    for name, required in (("environment", set()), ("compile_native", {"model_path", "output_path"}),
                           ("run_artifact", {"artifact_path", "inputs_path"}), ("certify", {"model_path"}),
                           ("bisect", {"repo", "script_path"})):
        t = by[name]
        assert set(t["inputSchema"].get("required", [])) == required, name
        assert t["annotations"]["openWorldHint"] is False
    assert by["environment"]["annotations"]["readOnlyHint"] is True
    assert by["compile_native"]["annotations"]["destructiveHint"] is True
    assert "RUNS THE PYTHON SCRIPT" in by["bisect"]["description"]


def test_environment_reports_versions_backends_and_the_kernel_set():
    doc, err = call_tool("environment", {})
    assert err is False, doc
    _valid(doc, _schema("environment"))
    assert doc["truestar_version"] == truestar.__version__
    assert doc["backends"][0]["name"] == "cpu" and doc["torch_version"]
    assert len(doc["kernelset"]["id"]) >= 16
    quick, err = call_tool("environment", {"backends": False})
    assert err is False and quick["backends"] is None and quick["kernelset"]["id"] == doc["kernelset"]["id"]


def _cli(*args, cwd=ROOT):
    env = dict(os.environ, PYTHONPATH=SRC, CUDA_VISIBLE_DEVICES="-1")
    return subprocess.run([sys.executable, "-m", "truestar", *args], capture_output=True, text=True, env=env,
                          cwd=cwd, timeout=900)


def test_run_artifact_hashes_outputs_and_compares_them(tmp_path):
    import torch

    from truestar.interop import safeload

    (tmp_path / "m.py").write_text(CLEAN)
    p = _cli("export", str(tmp_path / "m.py"), "-o", str(tmp_path / "m.tstar"))
    assert p.returncode == 0, p.stderr[-2000:]
    torch.manual_seed(3)
    safeload.save_structured(torch.randn(6, 4), str(tmp_path / "x.safetensors"))
    args = {"artifact_path": str(tmp_path / "m.tstar"), "inputs_path": str(tmp_path / "x.safetensors")}
    doc, err = call_tool("run_artifact", dict(args, output_path=str(tmp_path / "y.safetensors")))
    assert err is False, doc
    _valid(doc, _schema("run_artifact"))
    assert doc["verdict"] == "ran" and doc["status"] == "ok" and len(doc["outputs"]) == 1
    out = doc["outputs"][0]
    assert out["shape"] == [6, 3] and len(out["sha256"]) == 64
    y = safeload.load_structured(str(tmp_path / "y.safetensors"))
    y = y[0] if isinstance(y, (list, tuple)) else y
    assert out["sha256"] == hashlib.sha256(y.contiguous().numpy().tobytes()).hexdigest()
    same, err = call_tool("run_artifact", dict(args, expected_path=str(tmp_path / "y.safetensors")))
    assert err is False and same["verdict"] == "match" and same["digest"] == doc["digest"]
    safeload.save_structured([y + 1e-6], str(tmp_path / "other.safetensors"))
    other, err = call_tool("run_artifact", dict(args, expected_path=str(tmp_path / "other.safetensors")))
    assert err is False and other["verdict"] == "differs" and other["exit_code"] == 1
    assert other["status"] == "divergent" and other["differing"]
    (tmp_path / "mine.safetensors").write_bytes(b"not truestar's")
    ref, err = call_tool("run_artifact", dict(args, output_path=str(tmp_path / "mine.safetensors")))
    assert err and "refusing to overwrite" in ref["error"]
    assert (tmp_path / "mine.safetensors").read_bytes() == b"not truestar's"
    pk, err = call_tool("run_artifact", dict(args, inputs_path=str(tmp_path / "x.pt")))
    assert err and "pickle" in pk["error"]


@numba
def test_certify_tool_certifies_and_verifies(tmp_path):
    (tmp_path / "m.py").write_text(CLEAN)
    cert = tmp_path / "cert.json"
    doc, err = call_tool("certify", {"model_path": str(tmp_path / "m.py"), "runs": 2, "output_path": str(cert)})
    assert err is False, doc
    _valid(doc, _schema("certify"))
    assert doc["status"] == "ok" and doc["bits_equal"] is True and doc["certificate"]["bit_equal"]
    assert json.loads(cert.read_text())["digest"] == doc["certificate"]["digest"]
    again, err = call_tool("certify", {"model_path": str(tmp_path / "m.py"), "verify_path": str(cert)})
    assert err is False and again["bits_equal"] is True and again["exit_code"] == 0
    (tmp_path / "notes.json").write_text("{}")
    ref, err = call_tool("certify", {"model_path": str(tmp_path / "m.py"),
                                     "output_path": str(tmp_path / "notes.json")})
    assert err and "not a truestar certificate" in ref["error"]


def test_compile_native_writes_a_verified_c_file_or_refuses(tmp_path):
    from truestar.export.deploy import c_writer

    (tmp_path / "m.py").write_text(CLEAN)
    (tmp_path / "foreign.c").write_text("int main(void) { return 0; }\n")
    ref, err = call_tool("compile_native", {"model_path": str(tmp_path / "m.py"),
                                            "output_path": str(tmp_path / "foreign.c")})
    assert err and "refusing to overwrite" in ref["error"]
    try:
        c_writer.find_compiler()
    except c_writer.CompilerMissing:
        pytest.skip("no C compiler here")
    doc, err = call_tool("compile_native", {"model_path": str(tmp_path / "m.py"),
                                            "output_path": str(tmp_path / "m.c")})
    assert err is False, doc
    _valid(doc, _schema("compile_native"))
    assert doc["status"] == "written" and doc["exit_code"] == 0
    data = (tmp_path / "m.c").read_bytes()
    assert data.startswith(mcp_server.C_MARKER) and doc["output"]["sha256"] == hashlib.sha256(data).hexdigest()
    assert doc["report"]["status"] in ("verified", "runtime_only", "pending")


DUMP = """
import os, sys, torch
torch.save({"y": torch.ones(3) * float(os.environ.get("TS_BISECT_TEST_SCALE", "1"))}, sys.argv[1])
"""


def test_bisect_tool_over_interpreters(tmp_path):
    (tmp_path / "dump.py").write_text(DUMP)
    base = {"repo": str(tmp_path), "script_path": "dump.py"}
    doc, err = call_tool("bisect", dict(base, pythons=[sys.executable, sys.executable]))
    assert err is False, doc
    _valid(doc, mcp_server.TOOLS[[t["name"] for t in mcp_server.TOOLS].index("bisect")]["outputSchema"])
    assert doc["command"] == "bisect" and doc["status"] == "ok" and doc["first_bad"] is None
    for bad in ("../dump.py", str(tmp_path / "dump.py")):
        ref, err = call_tool("bisect", dict(base, script_path=bad, pythons=[sys.executable, sys.executable]))
        assert err and "relative path inside" in ref["error"]
    ref, err = call_tool("bisect", base)
    assert err and "good and bad" in ref["error"]
    if os.name == "nt":
        return
    wrapper = tmp_path / "python_scaled"
    wrapper.write_text(f'#!/bin/sh\nTS_BISECT_TEST_SCALE=2 exec "{sys.executable}" "$@"\n')
    wrapper.chmod(0o755)
    doc, err = call_tool("bisect", dict(base, pythons=[sys.executable, str(wrapper)]))
    assert err is False and doc["status"] == "divergent" and doc["exit_code"] == 1, doc
    assert doc["first_bad"] == str(wrapper) and doc["first_divergent"]["name"] == "y"


def test_sdk_tool_list_passes_output_schema():
    class Tool:
        model_fields = {"name": None, "outputSchema": None}

        def __init__(self, **kw):
            self.kw = kw

    class Types:
        pass

    Types.Tool = Tool
    tools = mcp_server._sdk_tools(Types)
    assert all(t.kw["outputSchema"] == mcp_server.TOOLS[i]["outputSchema"] for i, t in enumerate(tools))

    class OldTool(Tool):
        model_fields = {"name": None}

    Types.Tool = OldTool
    assert all("outputSchema" not in t.kw for t in mcp_server._sdk_tools(Types))


# ----------------------------------------------------------------------------- progress and cancellation


def test_progress_notifications_arrive_while_a_tool_runs(slow, tmp_path):
    slow(3)
    s = Stdio()
    try:
        s.send(_req("tools/call", {"name": "check_model", "arguments": {"model_path": str(tmp_path / "m.py"),
                                                                        "write_repro": False},
                                   "_meta": {"progressToken": "p1"}}, id_=7))
        seen = s.until(lambda m: m.get("id") == 7)
    finally:
        s.close()
    prog = [m["params"] for m in seen if m.get("method") == "notifications/progress"]
    assert prog and all(p["progressToken"] == "p1" for p in prog)
    assert [p["progress"] for p in prog] == list(range(1, len(prog) + 1))
    assert any(p["message"] == "tick 2" for p in prog)
    res = seen[-1]["result"]
    assert res["isError"] is False and res["structuredContent"]["status"] == "ok"
    _valid(res["structuredContent"], _schema("check_model"))


def test_cancel_kills_the_child_and_sends_no_response(slow, tmp_path):
    pidfile = slow(600)  # a minute of ticks unless it is killed
    s = Stdio()
    try:
        s.send(_req("tools/call", {"name": "check_model", "arguments": {"model_path": str(tmp_path / "m.py"),
                                                                        "write_repro": False},
                                   "_meta": {"progressToken": 5}}, id_=8))
        s.until(lambda m: m.get("method") == "notifications/progress" and m["params"]["message"] == "tick 1")
        pid = int(pidfile.read_text())
        assert _alive(pid)
        t0 = time.monotonic()
        s.send({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 8, "reason": "t"}})
        s.send(_req("ping", id_=9))
        seen = s.until(lambda m: m.get("id") == 9)
        assert not any(m.get("id") == 8 for m in seen)
        if os.name != "nt":
            _wait_for(lambda: not _alive(pid), 10)
            assert time.monotonic() - t0 < 10
    finally:
        rest = s.close()
    assert not any(m.get("id") == 8 for m in rest)


# ----------------------------------------------------------------------------- resources


def test_resources_list_and_read():
    lst = handle(_req("resources/list", {"_meta": _meta()}))["result"]
    assert lst["resultType"] == "complete" and lst["cacheScope"] == "public" and lst["ttlMs"] > 0
    uris = [r["uri"] for r in lst["resources"]]
    assert uris[:2] == ["truestar://codes", "truestar://switches"]
    # the agent docs are listed from a source checkout; a wheel install (the CI jobs) has no docs folder
    docs_here = os.path.isfile(os.path.join(mcp_server._ROOT, "docs", "MCP_SERVER.md"))
    assert ("truestar://docs/MCP_SERVER.md" in uris) == docs_here
    assert all(r["mimeType"] and r["name"] for r in lst["resources"])
    codes = handle(_req("resources/read", {"uri": "truestar://codes", "_meta": _meta()}))["result"]
    assert codes["ttlMs"] > 0 and codes["contents"][0]["mimeType"] == "application/json"
    rows = json.loads(codes["contents"][0]["text"])["codes"]
    assert any(r["code"] == "TS010" and r["fix"] for r in rows)
    sw = json.loads(handle(_req("resources/read", {"uri": "truestar://switches"}))["result"]["contents"][0]["text"])
    assert sw["switches"] and all(r["name"].startswith("TRUESTAR_") for r in sw["switches"])
    if docs_here:
        doc = handle(_req("resources/read", {"uri": "truestar://docs/MCP_SERVER.md"}))["result"]["contents"][0]
        assert doc["mimeType"] == "text/markdown" and "server/discover" in doc["text"]
    assert handle(_req("resources/read", {"uri": "truestar://nope", "_meta": _meta()}))["error"]["code"] == -32602
    assert handle(_req("resources/read", {"uri": "truestar://nope"}))["error"]["code"] == -32002


# ----------------------------------------------------------------------------- tasks extension


def _poll(task_id, seconds=60.0):
    def done():
        r = handle(_req("tasks/get", {"taskId": task_id, "_meta": _meta({"extensions": {TASKS: {}}})}))["result"]
        return r if r["status"] != "working" else None
    return _wait_for(done, seconds)


def test_tasks_extension_returns_a_handle_then_the_result(slow, tmp_path):
    slow(2)
    args = {"model_path": str(tmp_path / "m.py"), "write_repro": False}
    caps = {"extensions": {TASKS: {}}}
    r = handle(_req("tools/call", {"name": "check_model", "arguments": args, "_meta": _meta(caps)}))["result"]
    assert r["resultType"] == "task" and r["status"] in ("working", "completed")
    assert r["ttlMs"] > 0 and r["pollIntervalMs"] > 0 and r["createdAt"].endswith("Z")
    g = _poll(r["taskId"])
    assert g["resultType"] == "complete" and g["status"] == "completed" and g["taskId"] == r["taskId"]
    assert g["result"]["resultType"] == "complete" and g["result"]["structuredContent"]["status"] == "ok"
    ack = handle(_req("tasks/update", {"taskId": r["taskId"], "inputResponses": {}}))["result"]
    assert ack["resultType"] == "complete"
    assert handle(_req("tasks/get", {"taskId": "nope"}))["error"]["code"] == -32602
    # without the extension in this request's capabilities: an ordinary result, never a task
    plain = handle(_req("tools/call", {"name": "check_model", "arguments": args, "_meta": _meta()}))["result"]
    assert plain["resultType"] == "complete" and "structuredContent" in plain


def test_tasks_cancel_kills_the_child(slow, tmp_path):
    pidfile = slow(600)
    r = handle(_req("tools/call", {"name": "check_model",
                                   "arguments": {"model_path": str(tmp_path / "m.py"), "write_repro": False},
                                   "_meta": _meta({"extensions": {TASKS: {}}})}))["result"]
    _wait_for(lambda: pidfile.exists() and pidfile.read_text())
    pid = int(pidfile.read_text())
    ack = handle(_req("tasks/cancel", {"taskId": r["taskId"]}))["result"]
    assert ack["resultType"] == "complete"
    g = _poll(r["taskId"], 15)
    assert g["status"] == "cancelled" and "result" not in g
    if os.name != "nt":
        _wait_for(lambda: not _alive(pid), 10)
