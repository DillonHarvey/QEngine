"""Scripted inference for real Codex ranked discovery, read-only MCP, and child/parent replay."""
import asyncio
import json
from pathlib import Path
import sys


class NestedFixture:
    child_result = "Child returned value maple-347."
    expected = ["discovery", "spawn", "wait", "replay"]

    def __init__(self):
        self.root_scope = None
        self.child_scope = None
        self.child_seen = asyncio.Event()

    @staticmethod
    def settings(temp):
        fixture = Path(temp) / "mcp-challenge.json"
        fixture.write_text(json.dumps({"tool": "challenge_readable", "value": "fixture-MCP-349"}))
        return ["-c", "features.multi_agent_v2.enabled=true", "-c", "features.multi_agent_v2.non_code_mode_only=false",
                "-c", "mcp_servers.qe_fixture.command=" + json.dumps(sys.executable),
                "-c", "mcp_servers.qe_fixture.args=" + json.dumps([str(Path(__file__).with_name("codex_acceptance_mcp.py")),
                                                                  str(fixture)])]

    @staticmethod
    def scope(headers):
        return headers.get("thread-id") or headers.get("session-id") or headers.get("session_id")

    async def generate(self, request, body, steps, stream, final):
        scope = self.scope(request.headers)
        assert scope, "Expected Codex's thread ID"
        if self.root_scope is None:
            self.root_scope = scope
        if scope != self.root_scope:
            assert self.child_scope in (None, scope)
            self.child_scope = scope
            self.child_seen.set()
            return stream({"content": self.child_result}, "stop")

        spec = next(t["function"] for t in body["tools"] if "Run JavaScript" in t["function"].get("description", ""))
        outputs = [m["content"] for m in body["messages"] if m["role"] == "tool"]
        if not steps:
            source = 'text(await tools.tool_search({query:"QEngine acceptance challenge lookup",limit:4}));'
            steps.append("discovery")
        elif steps[-1] == "discovery":
            assert "mcp__qe_fixture__challenge_readable" in outputs[-1]
            source = ('text(await tools.mcp__qe_fixture__challenge_readable({}));\n'
                      'text(await tools.collaboration__spawn_agent({task_name:"fixture_worker",'
                      'message:"Report your result to the parent.",fork_turns:"all"}));')
            steps.append("spawn")
        elif steps[-1] == "spawn":
            assert "fixture-MCP-349" in outputs[-1] and "/root/fixture_worker" in outputs[-1]
            await asyncio.wait_for(self.child_seen.wait(), timeout=45)
            source = 'text(await tools.collaboration__wait_agent({timeout_ms:10000}));'
            steps.append("wait")
        else:
            assert steps[-1] == "wait"
            assert self.child_result in json.dumps(body["messages"]), "Missing real child result on parent replay"
            steps.append("replay")
            return stream({"content": final}, "stop")
        call = {"index": 0, "id": f"call_nested_{len(steps)}", "type": "function",
                "function": {"name": spec["name"], "arguments": json.dumps({"input": source})}}
        return stream({"tool_calls": [call]}, "tool_calls")
