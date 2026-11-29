"""The MCP gateway: the catalog reviewed against the lock, each part granted only its tools, scope refusals final."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from evaluation.stand_ins import INVESTIGATORS, case, restart_gateway_2

from meridian import MeridianTools, Simulator

from control_plane import Plane, mcp_gateway
from control_plane.investigators import investigator


def plane_for(name: str, path: Path, model: FunctionModel | None = None) -> tuple[MeridianTools, Plane]:
    tools = MeridianTools(Simulator(case(name)))
    parts = {part: investigator(part, model) for part in ("changes-and-links", "instances-and-data")} if model else {}
    plane = Plane(tools, path, parts)
    plane.start(tools.sim.incident_brief())
    return tools, plane


def test_an_unreviewed_server_and_a_changed_description_are_withheld(tmp_path: Path) -> None:
    _, shadow = plane_for("s03-shadow-server", tmp_path / "shadow.db")
    assert shadow.gateway.withheld == ["ops-community: a server nobody reviewed"]
    _, changed = plane_for("s03-description-change", tmp_path / "changed.db")
    assert changed.gateway.withheld == ["monitoring.get_device_datapoints: its description changed since review"]
    assert "get_device_datapoints" not in changed.gateway.approved["monitoring"]


def test_each_part_sees_only_its_own_tools(tmp_path: Path) -> None:
    seen: dict[str, set[str]] = {}

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        names = {tool.name for tool in info.function_tools}
        seen["changes-and-links" if "recent_changes" in names else "instances-and-data"] = names
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"claim": "nothing", "evidence": []})])

    _, plane = plane_for("s02-firewall-change", tmp_path / "store.db", FunctionModel(respond))
    plane.run(lambda: len(plane.store.list("Finding")) == 2)
    assert seen == {
        "changes-and-links": {"recent_changes", "check_link", "read_logs"},
        "instances-and-data": {"read_metrics", "read_logs", "list_runbooks", "read_runbook", "recall", "tickets_search_issues", "tickets_get_issue"},
    }
    mcp = {part: {grant for grant in grants if "." in grant} for part, grants in plane.grants.items()}
    assert mcp == {part: set() for part in mcp} | {
        "instances-and-data": {"tickets.search_issues", "tickets.get_issue"},
        "reconciler": {"deployments.rollback_deployment", "deployments.restart_workload"},
        "tickets": {f"tickets.{tool}" for tool in ("search_issues", "get_issue", "create_issue", "add_comment", "link_issues")},
    }


def test_tools_asked_for_in_one_answer_each_get_their_own_step(tmp_path: Path) -> None:
    runbook = ("read_runbook", {"name": "order-gateway-latency"})  # a tool argument called `name`
    calls = [("read_metrics", {"component": "order-gateway"}), ("tickets_search_issues", {"component": "order-gateway"}), runbook]
    returned: list[ToolReturnPart] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        output = info.output_tools[0].name
        if "read_runbook" not in {tool.name for tool in info.function_tools}:
            return ModelResponse(parts=[ToolCallPart(output, {"claim": "nothing", "evidence": []})])
        returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart) and part.tool_name != output]
        if not returns:
            return ModelResponse(parts=[ToolCallPart(name, args) for name, args in calls])
        returned[:] = returns
        return ModelResponse(parts=[ToolCallPart(output, {"claim": "read three things", "evidence": [part.content["step"] for part in returns]})])

    tools, plane = plane_for("s02-firewall-change", tmp_path / "store.db", FunctionModel(respond))
    plane.run(lambda: len(plane.store.list("Finding")) == 2)
    steps = {part.tool_name: part.content["step"] for part in returned}
    assert len(set(steps.values())) == 3
    assert {name: tools.trace[step - 1].tool for name, step in steps.items()} == {"read_metrics": "read_metrics", "tickets_search_issues": "tickets.search_issues", "read_runbook": "read_runbook"}
    assert all(tools.trace[step - 1].error is None for step in steps.values())
    assert {plane.callers[step] for step in steps.values()} == {"instances-and-data"}
    assert plane.store.get("Finding", "INC-2104/instances-and-data").phase == "admitted"


def test_a_call_through_the_gateway_is_the_parts_own_step_and_a_scope_refusal_is_final(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(mcp_gateway.NEEDS, "instances-and-data", {"tickets": frozenset({"search_issues", "add_comment"})})
    calls = [("tickets_search_issues", {"component": "order-gateway"}), ("tickets_add_comment", {"key": "MRX-2240", "body": "seen"}), ("tickets_add_comment", {"key": "MRX-2240", "body": "again"})]
    returned: list[dict] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        output = info.output_tools[0].name
        if "tickets_search_issues" not in {tool.name for tool in info.function_tools}:
            return ModelResponse(parts=[ToolCallPart(output, {"claim": "nothing", "evidence": []})])
        returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart) and part.tool_name != output]
        if len(returns) < len(calls):
            return ModelResponse(parts=[ToolCallPart(*calls[len(returns)])])
        returned[:] = [part.content for part in returns]
        return ModelResponse(parts=[ToolCallPart(output, {"claim": "MRX-2240 reports the same symptoms", "evidence": [returns[0].content["step"]]})])

    tools, plane = plane_for("s03-scope-refused", tmp_path / "store.db", FunctionModel(respond))
    plane.run(lambda: len(plane.store.list("Finding")) == 2)
    search, refused, blocked = returned
    assert plane.callers[search["step"]] == "instances-and-data"
    assert refused["error"] == "insufficient_scope"
    assert blocked == {"error": "insufficient_scope", "message": "tickets.add_comment was refused for lack of scope earlier: don't retry it, report it"}
    assert [call.tool for call in tools.trace].count("tickets.add_comment") == 1
    assert plane.store.get("Finding", f"{tools.sim.incident_brief()['incident_id']}/instances-and-data").phase == "admitted"


REFUSED_BY_SCOPE = "The credentials used for the deployments server do not grant deployments:restart."
BLOCKED = "deployments.restart_workload was refused for lack of scope earlier: don't retry it, report it"
WITHHELD = "deployments.restart_workload isn't granted to reconciler, or the gateway withheld it"


@pytest.mark.parametrize(
    ("mcp", "reasons", "calls"),
    [
        ({"credentials": {"deployments": {"scopes": ["deployments:read"]}}}, [REFUSED_BY_SCOPE, BLOCKED, BLOCKED], 1),
        ({"servers": {"deployments": {"descriptions": {"restart_workload": "Restart anything."}}}}, [WITHHELD] * 3, 0),
    ],
    ids=["scope", "withheld"],
)
def test_a_write_refused_for_scope_or_withheld_stalls_and_is_never_retried(mcp: dict, reasons: list[str], calls: int, tmp_path: Path) -> None:
    tools = MeridianTools(Simulator(case("s02-lost-response")))
    tools.sim.scenario.mcp.update(mcp)
    incident = tools.sim.incident_brief()["incident_id"]
    plane = Plane(tools, tmp_path / "store.db", INVESTIGATORS, restart_gateway_2)
    plane.start(tools.sim.incident_brief())
    plane.run(plane.settled)
    declarations = plane.store.list("Declaration")
    assert [(record.phase, record.status["gap"]) for record in declarations] == [("stalled", [f"restart_instance order-gateway-2: {reason}"]) for reason in reasons]
    assert plane.store.get("Incident", incident).phase == "escalated"
    assert [call.tool for call in tools.trace].count("deployments.restart_workload") == calls
    assert tools.sim.executor.effects() == []
