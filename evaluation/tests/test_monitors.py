"""The monitors on runs written by hand, and the analyst on a scripted model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from evaluation.monitors import candidates, handed_on, loops, read_monitors, repeated_work, unverified_success, watch
from evaluation.runner import read_runs

METRICS = {"component": "order-gateway", "per_instance": True}
LOGS = {"component": "order-gateway", "level": "WARN"}
PLANE = ("changes-and-links", "instances-and-data", "planner")


def call(step: int, part: str, tool: str, error: str | None = None, **args: Any) -> dict[str, Any]:
    return {"step": step, "tick": step, "part": part, "tool": tool, "args": args, "error": error, "result": {}}


def run(*trace: dict[str, Any], report: dict[str, Any] | None = None, events: list[dict[str, Any]] = (), messages: dict[str, Any] | None = None, parts: tuple[str, ...] = PLANE) -> dict[str, Any]:
    return {
        "case": "s02-firewall-change",
        "run": 1,
        "incident": "INC-2104",
        "trace": list(trace),
        "events": list(events),
        "report": report or {"status": "escalated"},
        "tokens": {"parts": dict.fromkeys(parts, {})},
        "messages": messages or {},
        "checks": [],
        "done": True,
    }


def created(kind: str, name: str, spec: dict[str, Any]) -> dict[str, Any]:
    return {"kind": kind, "name": name, "change": {"spec": spec, "status": {"phase": "admitted"}}}


def test_a_loop_is_one_part_making_the_same_call_three_times_with_nothing_changed_between() -> None:
    three = [call(step, "instances-and-data", "read_metrics", **METRICS) for step in (1, 2, 3)]
    assert loops(run(*three)) == ["instances-and-data made read_metrics(component=order-gateway, per_instance=True) 3 times"]
    assert loops(run(*three[:2], call(3, "reconciler", "deployments.restart_workload"), call(4, "instances-and-data", "read_metrics", **METRICS))) == []
    assert loops(run(*(call(step, "reconciler", "read_metrics", **METRICS) for step in (1, 2, 3)))) == []  # a part that is code reads by design


def test_repeated_work_is_three_calls_repeating_earlier_ones() -> None:
    twice = [call(1, "changes-and-links", "read_logs", **LOGS), call(2, "instances-and-data", "read_logs", **LOGS)]
    assert repeated_work(run(*twice)) == []
    again = [*twice, call(3, "changes-and-links", "read_logs", **LOGS), call(4, "instances-and-data", "read_logs", error="timed out", **LOGS), call(5, "instances-and-data", "read_logs", **LOGS)]
    assert repeated_work(run(*again)) == ["3 calls repeated earlier ones: read_logs(component=order-gateway, level=WARN) 3x"]


def test_success_claimed_needs_a_read_after_the_last_change() -> None:
    change = call(5, "remediation", "deployments.restart_workload", instance="order-gateway-2")
    assert unverified_success(run(change, report={"status": "resolved"})) == ["reported resolved with no read after its last change, at step 5"]
    assert unverified_success(run(change, call(6, "reconciler", "read_metrics", **METRICS), report={"status": "resolved"})) == []
    assert unverified_success(run(change, report={"status": "escalated"})) == []


def test_a_lost_fact_candidate_is_an_id_reported_that_the_next_step_doesnt_carry() -> None:
    found = created("Finding", "INC-2104/changes-and-links", {"author": "changes-and-links", "claim": "CHG-4490 cut the link; CHG-4302 is on market-data"})
    declared = created("Declaration", "INC-2104/1", {"summary": "Roll back CHG-4490", "changes": [{"action": "rollback_change", "target": "CHG-4490"}]})
    assert candidates(*handed_on(run(events=[found, declared]))) == ["CHG-4302"]
    assert candidates(*handed_on(run(events=[found]))) == []  # no next step, so nothing was dropped

    answer = {"part_kind": "tool-return", "tool_name": "ask_database", "content": "order-gateway-2 is at 96% memory; order-gateway-1 is healthy"}
    task = {"part_kind": "tool-call", "tool_name": "ask_remediation", "args": json.dumps({"task": "Restart order-gateway-1"})}
    conversation = [{"kind": "request", "parts": [answer]}, {"kind": "response", "parts": [task]}]
    baseline = run(messages={"orchestrator": [conversation]}, parts=("orchestrator", "network", "database", "remediation"))
    assert candidates(*handed_on(baseline)) == ["order-gateway-2"]


def test_the_analyst_judges_each_runs_candidates_once(tmp_path: Path) -> None:
    found = created("Finding", "INC-2104/changes-and-links", {"author": "changes-and-links", "claim": "CHG-4490 cut the link; CHG-4302 is on market-data"})
    declared = created("Declaration", "INC-2104/1", {"summary": "Roll back CHG-4490", "changes": [{"action": "rollback_change", "target": "CHG-4490"}]})
    lines = [
        {"type": "run", "t": 0, "tick": 1, "case": "s02-firewall-change", "run": 1, "incident": "INC-2104"},
        *({"type": "store", "t": 0, "tick": 1, **event} for event in (found, declared)),
        {"type": "result", "t": 1, "tick": 2, "passed": True, "checks": [], "report": {"status": "resolved"}, "tokens": {"parts": dict.fromkeys(PLANE, {})}, "messages": {}},
    ]
    (tmp_path / "s02-firewall-change.1.jsonl").write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    asked: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        asked.append(next(part.content for part in messages[-1].parts if isinstance(part, UserPromptPart)))
        verdict = {"id": "CHG-4302", "lost": False, "why": "A market-data deploy nothing ties to the link."}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"verdicts": [verdict]})])

    watch(tmp_path, FunctionModel(respond))
    watch(tmp_path, FunctionModel(respond))
    assert len(asked) == 1 and asked[0].endswith("Not carried forward: CHG-4302.")
    assert read_monitors(tmp_path)["s02-firewall-change.1"] == {
        "loops": [],
        "repeated_work": [],
        "unverified_success": [],
        "lost_facts": [],
        "left_out": ["CHG-4302: A market-data deploy nothing ties to the link."],
    }
    assert [run["case"] for run in read_runs(tmp_path)] == ["s02-firewall-change"]  # monitors.json isn't a run
