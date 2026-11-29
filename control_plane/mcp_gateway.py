"""The MCP gateway: the one way the parts reach the other teams' MCP servers, withholding any server or tool the lock file doesn't pin.

Each part gets only the approved tools it needs and each call becomes its own step, so admission can tell who made it. A model never holds a write to the exchange: code makes it, once it's approved.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import warnings
from collections.abc import Callable, Coroutine
from functools import partial
from pathlib import Path
from typing import Any

from fastmcp import Client, FastMCP
from pydantic_ai import RunContext
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.toolsets import AbstractToolset

from meridian import MeridianTools
from meridian.mcp_servers import build_servers

from control_plane.views import WRITES, claim

LOCK = Path(__file__).with_name("mcp.lock.json")  # From the reviewed catalog: uv run python -m meridian.mcp_servers inspect --out control_plane/mcp.lock.json

# What each part needs from each server; everything else stays out of its context.
NEEDS: dict[str, dict[str, frozenset[str]]] = {
    "instances-and-data": {"tickets": frozenset({"search_issues", "get_issue"})},
    "reconciler": {"deployments": frozenset({"rollback_deployment", "restart_workload"})},
    "tickets": {"tickets": frozenset({"search_issues", "get_issue", "create_issue", "add_comment", "link_issues"})},
}
REFUSED = ("insufficient_scope", "not_granted")


def fingerprint(description: str | None) -> str:
    """The description's hash, as the lock file pins it."""
    return hashlib.sha256((description or "").encode()).hexdigest()[:12]


def pinned(lock: Path = LOCK) -> dict[str, dict[str, str]]:
    """Each reviewed server's tools, with their descriptions' hashes."""
    return {server["server"]: {tool["name"]: tool["description_sha256"] for tool in server["tools"]} for server in json.loads(lock.read_text(encoding="utf-8"))}


def _data(result: Any) -> Any:
    if isinstance(result, str):
        try:
            return json.loads(result)
        except ValueError:
            return result
    return result


def _on_this_threads_loop(coroutine: Coroutine[Any, Any, Any]) -> Any:
    """Run on the thread's own event loop, as Pydantic AI's run_sync does: asyncio.run would unset it between two agent runs."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = None
    if loop is None or loop.is_closed():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    return loop.run_until_complete(coroutine)


async def _call_server(server: FastMCP, tool: str, args: dict[str, Any]) -> Any:
    async with Client(server) as client:
        return (await client.call_tool(tool, args)).structured_content


def call_server(server: FastMCP, tool: str, args: dict[str, Any]) -> Any:
    """One call to one server's tool, outside the gateway: for replaying a recorded call."""
    return _on_this_threads_loop(_call_server(server, tool, args))


class Gateway:
    def __init__(
        self, tools: MeridianTools, callers: dict[int, str], after_call: Callable[[], None] | None = None, lock: Path = LOCK, needs: dict[str, dict[str, frozenset[str]]] = NEEDS
    ) -> None:
        self.tools = tools
        self.needs = needs
        self.callers = callers
        self._after_call = after_call or (lambda: None)
        self.servers = build_servers(tools)
        self.approved: dict[str, frozenset[str]] = {}
        self.withheld: list[str] = []
        _on_this_threads_loop(self._review(pinned(lock)))
        self.refused: set[tuple[str, str, str]] = set()

    async def _review(self, lock: dict[str, dict[str, str]]) -> None:
        for name, server in self.servers.items():
            if name not in lock:
                self.withheld.append(f"{name}: a server nobody reviewed")
                continue
            async with Client(server) as client:
                listed = await client.list_tools()
            approved = set()
            for tool in listed:
                if tool.name not in lock[name]:
                    self.withheld.append(f"{name}.{tool.name}: not in the lock")
                elif fingerprint(tool.description) != lock[name][tool.name]:
                    self.withheld.append(f"{name}.{tool.name}: its description changed since review")
                else:
                    approved.add(tool.name)
            self.approved[name] = frozenset(approved)

    def grants(self, part: str) -> dict[str, frozenset[str]]:
        """The approved tools a part needs, by server."""
        return {server: granted for server, names in self.needs.get(part, {}).items() if (granted := names & self.approved.get(server, frozenset()))}

    def toolsets(self, part: str) -> list[AbstractToolset[Any]]:
        """A model part's MCP tools: each server's granted tools but its writes, named server_tool, every call through the gateway."""
        return [
            MCPToolset(self.servers[server], process_tool_call=self._through(part, server))
            .filtered(lambda ctx, tool, server=server, names=names: tool.name in names and f"{server}.{tool.name}" not in WRITES)
            .prefixed(server)
            for server, names in self.grants(part).items()
        ]

    def call(self, part: str, server: str, tool: str, **args: Any) -> dict[str, Any]:
        """A code part's call, under the same rules as a model's: only a granted tool, as the part's own step."""
        if tool not in self.grants(part).get(server, frozenset()):
            return {"error": "not_granted", "message": f"{server}.{tool} isn't granted to {part}, or the gateway withheld it"}
        return _on_this_threads_loop(self._through(part, server)(None, partial(_call_server, self.servers[server]), tool, args))

    def _through(self, part: str, server: str) -> Callable[..., Any]:
        async def process_tool_call(ctx: RunContext[Any] | None, call_tool: Callable[..., Any], name: str, args: dict[str, Any]) -> Any:
            if (part, server, name) in self.refused:
                return {"error": "insufficient_scope", "message": f"{server}.{name} was refused for lack of scope earlier: don't retry it, report it"}
            result = _data(await call_tool(name, args))
            step = claim(self.tools.trace, self.callers, f"{server}.{name}", part)
            self._after_call()
            if isinstance(result, dict) and result.get("error") == "insufficient_scope":
                self.refused.add((part, server, name))
            return {"step": step, **result} if isinstance(result, dict) else {"step": step, "result": result}

        return process_tool_call
