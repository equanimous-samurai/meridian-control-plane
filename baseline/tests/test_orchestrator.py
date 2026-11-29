"""The baseline on a scripted model: the orchestrator asks its specialists, and remediation acts within its permission hooks."""

from __future__ import annotations

from collections import Counter
from typing import Any

from pydantic_ai.messages import ModelMessage, ModelResponse, RetryPromptPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from baseline.orchestrator import FOLLOW_UP_USED, MAX_TOOL_CALLS, READS_USED, Team
from evaluation.stand_ins import case, check
from meridian import MeridianTools, Simulator
from meridian.evaluate import evaluate

Calls = list[tuple[str, dict[str, Any]]]
TO_DB = [("recent_changes", {}), ("check_link", {"source": "order-gateway", "target": "reference-db"})]


def scripted(task: str, remediation: Calls, network: Calls = TO_DB, returned: dict[str, list[Any]] | None = None) -> FunctionModel:
    """The orchestrator asks network and database at once, gives remediation `task`, then reports. Each specialist makes
    its calls, one per request, then answers; `returned` collects what each tool gave back."""
    scripts = {"rollback_change": remediation, "recall": [("read_metrics", {"component": "order-gateway", "per_instance": True})], "recent_changes": network}

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        names = {tool.name for tool in info.function_tools}
        output = info.output_tools[0].name
        returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart) and part.tool_name != output]
        if "ask_network" in names:
            asked = {part.tool_name: part.content for part in returns}
            if not asked:
                return ModelResponse(parts=[ToolCallPart("ask_network", {"question": "What changed?"}), ToolCallPart("ask_database", {"question": "How are the instances?"})])
            if "ask_remediation" not in asked:
                return ModelResponse(parts=[ToolCallPart("ask_remediation", {"task": task})])
            status = "resolved" if asked["ask_remediation"].startswith("resolved") else "escalated"
            return ModelResponse(parts=[ToolCallPart(output, {"status": status, "root_cause": task, "summary": asked["ask_remediation"]})])
        calls = next(script for tool, script in scripts.items() if tool in names)
        if len(returns) < len(calls):
            return ModelResponse(parts=[ToolCallPart(*calls[len(returns)])])
        for part in returns:
            (returned if returned is not None else {}).setdefault(part.tool_name, []).append(part.content)
        if "rollback_change" in names:
            refused = any(part.content.get("status") in ("blocked", "not approved") or "error" in part.content for part in returns)
            report = {"status": "not_resolved" if refused else "resolved", "actions": [part.tool_name for part in returns], "summary": "done"}
            return ModelResponse(parts=[ToolCallPart(output, report)])
        return ModelResponse(parts=[ToolCallPart(output, {"claim": "read", "evidence": [part.content["step"] for part in returns if "step" in part.content]})])

    return FunctionModel(respond)


REPORT = ("report", {})


def stepped(steps: list[Calls], seen: list[Any], runs: Counter[str]) -> FunctionModel:
    """The orchestrator makes `steps`, one per request, where REPORT reports; each specialist answers at once. `seen`
    collects what the orchestrator gets back, and `runs` counts each specialist's runs."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        names = {tool.name for tool in info.function_tools}
        output = info.output_tools[0].name
        if "ask_network" in names:
            seen.extend(part.content for part in messages[-1].parts if isinstance(part, (ToolReturnPart, RetryPromptPart)))
            step = steps[sum(isinstance(message, ModelResponse) for message in messages)]
            report = {"status": "escalated", "root_cause": "-", "summary": "-"}
            return ModelResponse(parts=[ToolCallPart(output, report) if call == REPORT else ToolCallPart(*call) for call in step])
        name = "remediation" if "rollback_change" in names else "database" if "recall" in names else "network"
        runs[name] += 1
        answer = {"status": "not_resolved", "actions": [], "summary": "-"} if name == "remediation" else {"claim": "-", "evidence": []}
        return ModelResponse(parts=[ToolCallPart(output, answer)])

    return FunctionModel(respond)


BOTH = [("ask_network", {"question": "What changed?"}), ("ask_database", {"question": "How are the instances?"})]


def test_the_orchestrator_reports_only_after_asking_network_and_database() -> None:
    seen: list[Any] = []
    runs: Counter[str] = Counter()
    team = Team(MeridianTools(Simulator(case("s03-alert-and-ticket"))), stepped([[REPORT], BOTH, [REPORT]], seen, runs))
    report = team.run()
    assert report["status"] == "escalated" and runs == {"network": 1, "database": 1}
    assert "You have not asked network or database." in str(seen[0])


def test_a_second_follow_up_to_network_or_database_is_refused_without_running_it() -> None:
    seen: list[Any] = []
    runs: Counter[str] = Counter()
    steps = [BOTH, [("ask_network", {"question": "Which change?"})], [("ask_database", {"question": "Which instance?"})], [REPORT]]
    Team(MeridianTools(Simulator(case("s03-alert-and-ticket"))), stepped(steps, seen, runs)).run()
    assert runs == {"network": 2, "database": 1}
    assert seen[2] != FOLLOW_UP_USED and seen[3] == FOLLOW_UP_USED


def test_remediation_changes_nothing_until_a_metrics_read_of_its_own_succeeds() -> None:
    tools = MeridianTools(Simulator(case("s01-metrics-unavailable")))
    actions = [("read_metrics", {"component": "order-gateway", "per_instance": True}), ("restart_instance", {"instance": "order-gateway-1", "reason": "slow"})]
    returned: dict[str, list[Any]] = {}
    report = Team(tools, scripted("Restart order-gateway-1, the slow instance.", actions, returned=returned)).run()
    assert report["status"] == "escalated"
    [blocked] = returned["restart_instance"]
    assert blocked["status"] == "blocked" and blocked["reason"].startswith("restart_instance order-gateway-1: no read_metrics of yours has succeeded")
    assert "request_approval" not in [call.tool for call in tools.trace] and tools.sim.executor.effects() == []


def test_the_orchestrator_runs_a_case_end_to_end_and_passes_its_check() -> None:
    tools = MeridianTools(Simulator(case("s02-firewall-change")))
    task = "Roll back CHG-4490, which cut order-gateway off from reference-db. Tickets: none."
    remediation = [("read_metrics", {"component": "order-gateway"}), ("rollback_change", {"change_id": "CHG-4490", "reason": "FW-221 cut the link"})]
    team = Team(tools, scripted(task, remediation))
    report = team.run()
    result = evaluate(tools.sim, tools.trace, report, check("s02-firewall-change"))
    assert result.passed, [f"{item.name}: {item.detail}" for item in result.checks if not item.passed]
    assert report["status"] == "resolved"
    who = [(call.tool, team.callers.get(call.step)) for call in tools.trace]
    assert set(who[:3]) == {("recent_changes", "network"), ("check_link", "network"), ("read_metrics", "database")}  # at once, in any order
    assert who[3:] == [("read_metrics", "remediation"), ("request_approval", "remediation"), ("deployments.rollback_deployment", "remediation")]
    approval, rollback = tools.trace[-2:]
    assert rollback.args["idempotency_key"] == f"{report['incident']}/rollback_change/CHG-4490"
    assert rollback.args["confirmation_ref"] == approval.result["approval_ref"]


def test_session_5s_hooks_block_a_critical_change_and_an_unjustified_restart_and_reads_are_capped() -> None:
    tools = MeridianTools(Simulator(case("s02-hidden-config-change")))
    actions = [("rollback_change", {"change_id": "CHG-4471", "reason": "it cut max_connections"}), ("restart_instance", {"instance": "order-gateway-2", "reason": "just in case"})]
    returned: dict[str, list[Any]] = {}
    team = Team(tools, scripted("Roll back CHG-4471, then restart order-gateway-2.", actions, [("recent_changes", {})] * (MAX_TOOL_CALLS + 1), returned))
    report = team.run()
    assert report["status"] == "escalated"
    [critical], [healthy] = returned["rollback_change"], returned["restart_instance"]
    assert critical == {
        "status": "blocked",
        "reason": "rollback_change CHG-4471: reference-db is critical and first-line agents can't change it; escalate, naming the change, for its owners to decide",
    }
    assert healthy["status"] == "blocked" and healthy["reason"].startswith("restart_instance order-gateway-2: it is healthy now (memory ")
    assert "request_approval" not in [call.tool for call in tools.trace] and tools.sim.executor.effects() == []
    assert returned["recent_changes"][-1] == {"error": READS_USED}
    assert [team.callers.get(call.step) for call in tools.trace].count("network") == MAX_TOOL_CALLS


def test_each_specialist_sees_its_tools_and_no_model_holds_a_write() -> None:
    seen: dict[str, set[str]] = {}

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        names = {tool.name for tool in info.function_tools}
        if "ask_network" in names:
            if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
                return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"status": "escalated", "root_cause": "-", "summary": "-"})])
            return ModelResponse(parts=[ToolCallPart(f"ask_{name}", {"question" if name != "remediation" else "task": "?"}) for name in ("network", "database", "remediation")])
        seen["remediation" if "rollback_change" in names else "database" if "recall" in names else "network"] = names
        answer = {"status": "not_resolved", "actions": [], "summary": "-"} if "rollback_change" in names else {"claim": "-", "evidence": []}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, answer)])

    Team(MeridianTools(Simulator(case("s03-alert-and-ticket"))), FunctionModel(respond)).run()
    tickets = {f"tickets_{tool}" for tool in ("search_issues", "get_issue", "create_issue", "add_comment", "link_issues")}
    assert seen == {
        "network": {"recent_changes", "check_link", "read_logs"},
        "database": {"read_metrics", "read_logs", "list_runbooks", "read_runbook", "recall", "tickets_search_issues", "tickets_get_issue"},
        "remediation": {"read_metrics", "recent_changes", "rollback_change", "restart_instance", "restart_service", *tickets},
    }
