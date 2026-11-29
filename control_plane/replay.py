"""Rebuild the exchange from a run's recorded tool calls, so another version of one part can branch from there.

The simulator gives the same outputs for the same calls from the same seed, so replaying a run's trace rebuilds its world exactly.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from meridian import MeridianTools, Scenario, Simulator
from meridian.mcp_servers import build_servers
from meridian.tools import ToolCall

from control_plane.mcp_gateway import call_server


class Diverged(Exception):
    """A replayed call gave a different result: the world isn't the one that was recorded."""


def replay(scenario: Scenario | str | Path, calls: list[ToolCall], actor: str = "agent-first-line", tools: Callable[..., MeridianTools] = MeridianTools) -> MeridianTools:
    """The exchange after `calls`, on `tools` (a kind of MeridianTools); Diverged if a call gives another result."""
    tools = tools(Simulator(scenario), actor=actor)
    servers = build_servers(tools)
    for call in calls:
        server, _, tool = call.tool.rpartition(".")
        if call.tool == "wait" or not (server or hasattr(tools, call.tool)):  # Waits and code tools, such as recall, as recorded.
            tools.record_call(call.tool, call.args, lambda call=call: call.result)
        elif server:
            call_server(servers[server], tool, call.args)
        else:
            getattr(tools, call.tool)(**call.args)
        if _plain(tools.trace[-1].result) != _plain(call.result):
            raise Diverged(f"step {call.step}: {call.tool} gave a different result")
    return tools


def _plain(result: Any) -> Any:
    """A result as a recording holds it, in JSON."""
    return json.loads(json.dumps(result, default=str))
