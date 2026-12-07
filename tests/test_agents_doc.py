"""AGENTS.md and the MCP server instructions present Truestar as a compiler and runtime first (native
code, compile, export, run, certify) and checking imported models second, and stay short."""

import os
import re

from truestar import _commands
from truestar.mcp_server import INSTRUCTIONS, TOOLS, handle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _agents():
    with open(os.path.join(ROOT, "AGENTS.md"), encoding="utf-8") as f:
        return f.read()


def test_agents_md_leads_with_the_destination_not_a_pytorch_checker():
    text = _agents()
    lead = text.split("\n\n")[1]
    assert "compiler and runtime" in lead and "PyTorch" not in lead.split(".")[0]
    assert not re.search(r"checks whether a PyTorch model", text)
    for word in ("@truestar.native", "truestar export", "truestar run", "truestar certify", "truestar check"):
        assert word in text, word
    assert text.index("truestar export") < text.index("truestar check model.py")


def test_agents_md_is_token_cheap_and_names_only_real_commands_and_tools():
    text = _agents()
    assert len(text.encode("utf-8")) < 8000
    for cmd in set(re.findall(r"`truestar ([a-z][a-z-]*)", text)):
        assert cmd in _commands.COMMANDS, cmd
    names = {t["name"] for t in TOOLS}
    listed = set(re.findall(r"`([a-z_]+)`", text.split("## MCP", 1)[1].split("```", 1)[0]))
    assert names <= listed, names - listed


def test_mcp_instructions_are_short_and_lead_with_the_destination():
    init = handle({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                   "params": {"protocolVersion": "2025-11-25", "capabilities": {},
                              "clientInfo": {"name": "t", "version": "0"}}})["result"]
    assert init["instructions"] == INSTRUCTIONS and len(INSTRUCTIONS) < 800
    first = INSTRUCTIONS.split(":")[0]
    assert "compiler and runtime" in first and "PyTorch" not in first
    assert "explain_code" in INSTRUCTIONS and "next_actions" in INSTRUCTIONS


def test_sdk_server_gets_instructions_only_when_it_takes_them():
    from truestar.mcp_server import _instructions_kw

    class New:
        def __init__(self, name, version=None, instructions=None):
            pass

    class Old:
        def __init__(self, name):
            pass

    assert _instructions_kw(New) == {"instructions": INSTRUCTIONS} and _instructions_kw(Old) == {}
