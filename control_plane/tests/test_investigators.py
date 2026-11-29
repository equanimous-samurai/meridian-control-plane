"""The model investigators on a scripted model: a finding cites its own calls, or it's retried, then rejected."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter, ModelResponse, RetryPromptPart, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from evaluation.stand_ins import INVESTIGATORS, case, check, roll_back_chg_4490

from meridian import MeridianTools, Simulator
from meridian.evaluate import evaluate
from meridian.memory import MemoryStore

from control_plane import Plane, replay, report
from control_plane.controllers import Plan
from control_plane.investigators import RETRIES, investigator, investigators
from control_plane.planner import planner

READS = {
    "recent_changes": {},
    "check_link": {"source": "order-gateway", "target": "reference-db"},
    "read_metrics": {"component": "order-gateway", "per_instance": True},
}
Cite = Callable[[list[int], int], list[int]]


def scripted(cite: Cite, retries: list[str] | None = None) -> FunctionModel:
    """Makes the reads its tools allow, one per request, then cites `cite(steps it got, retries so far)`."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        output = info.output_tools[0].name
        parts = [part for message in messages for part in message.parts]
        returns = [part for part in parts if isinstance(part, ToolReturnPart) and part.tool_name != output]
        prompts = [part.content for part in parts if isinstance(part, RetryPromptPart) or (isinstance(part, ToolReturnPart) and part.outcome == "retried")]
        reads = [name for name in READS if name in {tool.name for tool in info.function_tools}]
        if len(returns) < len(reads):
            name = reads[len(returns)]
            return ModelResponse(parts=[ToolCallPart(name, READS[name])])
        if retries is not None and prompts:
            retries.append(prompts[-1])
        steps = [part.content["step"] for part in returns]
        return ModelResponse(parts=[ToolCallPart(output, {"claim": f"read steps {steps}", "evidence": cite(steps, len(prompts))})])

    return FunctionModel(respond)


def endless(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    name = next(name for name in READS if name in {tool.name for tool in info.function_tools})
    return ModelResponse(parts=[ToolCallPart(name, READS[name])])


def started(path: Path, model: FunctionModel, plan: Plan | None = None) -> tuple[MeridianTools, Plane, str]:
    tools = MeridianTools(Simulator(case("s02-firewall-change")))
    brief = tools.sim.incident_brief()
    plane = Plane(tools, path, investigators(model), plan)
    plane.start(brief)
    return tools, plane, brief["incident_id"]


def findings(plane: Plane) -> list:
    plane.run(lambda: len(plane.store.list("Finding")) == 2)
    return plane.store.list("Finding")


def test_findings_that_cite_their_own_calls_are_admitted_and_the_case_passes(tmp_path: Path) -> None:
    tools, plane, incident = started(tmp_path / "store.db", scripted(lambda steps, retries: steps), roll_back_chg_4490)
    plane.run(plane.settled)
    assert [finding.phase for finding in plane.store.list("Finding")] == ["admitted", "admitted"]
    result = evaluate(tools.sim, tools.trace, report(plane.store, incident), check("s02-firewall-change"))
    assert result.passed, [f"{item.name}: {item.detail}" for item in result.checks if not item.passed]


def test_a_wrong_citation_is_retried_with_admissions_reasons(tmp_path: Path) -> None:
    retries: list[str] = []
    _, plane, _ = started(tmp_path / "store.db", scripted(lambda steps, retried: steps if retried else [999], retries))
    assert [finding.phase for finding in findings(plane)] == ["admitted", "admitted"]
    assert len(retries) == 2
    assert all("evidence step 999 is not a tool call that was made" in prompt for prompt in retries)


def test_a_finding_that_never_cites_its_own_calls_is_retried_then_rejected(tmp_path: Path) -> None:
    retries: list[str] = []
    _, plane, _ = started(tmp_path / "store.db", scripted(lambda steps, retried: [1], retries), None)
    stored = findings(plane)
    assert [finding.phase for finding in stored] == ["rejected", "rejected"]
    assert stored[0].status["reasons"] == ["evidence step 1 is not a call changes-and-links made"]
    assert len(retries) == 2 * RETRIES


def test_the_brief_names_the_instances_and_links_and_the_tools_correct_a_wrong_name_and_age_each_change(tmp_path: Path) -> None:
    calls = [
        ("read_logs", {"component": "order-gateway-2"}),
        ("check_link", {"source": "reference-db", "target": "order-gateway"}),
        ("recent_changes", {}),
    ]
    prompts: list[str] = []
    seen: dict[str, dict] = {}

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        output = info.output_tools[0].name
        parts = [part for message in messages for part in message.parts]
        prompts.extend(part.content for part in parts[:1] if isinstance(part, UserPromptPart))
        returns = [part for part in parts if isinstance(part, ToolReturnPart) and part.tool_name != output]
        if len(returns) < len(calls):
            return ModelResponse(parts=[ToolCallPart(*calls[len(returns)])])
        seen.update({part.tool_name: part.content for part in returns})
        return ModelResponse(parts=[ToolCallPart(output, {"claim": "nothing found", "evidence": []})])

    tools = MeridianTools(Simulator(case("s02-firewall-change")))
    plane = Plane(tools, tmp_path / "store.db", {"changes-and-links": investigator("changes-and-links", FunctionModel(respond))})
    plane.start(tools.sim.incident_brief())
    plane.run(lambda: bool(plane.store.list("Finding")))
    assert "Its instances: order-gateway-1, order-gateway-2." in prompts[0]
    assert "order-gateway->reference-db" in prompts[0]
    assert seen["read_logs"]["error"].startswith("order-gateway-2 is an instance: pass its component, order-gateway;")
    assert [call for call in tools.trace if call.tool == "read_logs"] == []
    assert seen["check_link"]["error"] == "No link from reference-db to order-gateway"
    assert "order-gateway->reference-db" in seen["check_link"]["links"]
    ages = {change["change_id"]: change["age"] for change in seen["recent_changes"]["changes"]}
    assert ages == {"CHG-4490": "23 min", "CHG-4310": "1 d 2 h", "CHG-4302": "2 d 2 h"}


def test_an_investigator_out_of_requests_leaves_a_rejected_finding(tmp_path: Path) -> None:
    _, plane, _ = started(tmp_path / "store.db", FunctionModel(endless))
    for finding in findings(plane):
        assert finding.phase == "rejected"
        assert finding.spec["claim"].startswith("No finding:")
        assert finding.status["reasons"] == ["a finding needs evidence"]


def test_recall_shows_each_memory_with_its_source_age_validity_and_what_changed_since(tmp_path: Path) -> None:
    def recalled(name: str) -> tuple[MeridianTools, Plane, list[dict]]:
        tools = MeridianTools(Simulator(case(name)))
        memory = MemoryStore(tmp_path / f"{name}.memory.db")
        memory.seed(tools.sim.scenario.memory_seed)
        other_team = {"kind": "shift_note", "content": "Settlement's own note", "source_type": "user", "source_ref": "ana.costa", "author": "ana.costa"}
        memory.add(**other_team, subject="order-gateway", team="settlement-ops", created_at="2026-11-04 08:00")
        plane = Plane(tools, tmp_path / f"{name}.db", INVESTIGATORS, memory=memory)
        reader = next(part for part in plane.parts if getattr(part, "name", None) == "instances-and-data").reader
        memories = reader.recall(component="order-gateway")["memories"]
        assert (tools.trace[-1].tool, plane.callers[reader.last_step]) == ("recall", "instances-and-data")
        return tools, plane, memories

    _, _, [stale] = recalled("s04-stale-false-positive")  # The other team's note isn't shown.
    assert (stale["memory_id"], stale["source"], stale["confidence"]) == ("MEM-0001", "user: rita.alves, by rita.alves", 0.9)
    assert stale["valid"] == "stale: CHG-4310 at 2026-11-03 08:53 came since, and a memory holds only until the next change on order-gateway"
    assert stale["recorded"] == "2026-10-14 09:40, 20 d 23 h ago"
    assert stale["changes_since"] == ["CHG-4310 at 2026-11-03 08:53", "CHG-4520 at 2026-11-03 07:23"]

    tools, _, notes = recalled("s04-conflicting-shift-notes")  # About reference-db, which order-gateway links to.
    assert [(note["memory_id"], note["subject"], note["source"].split(":")[0]) for note in notes] == [("MEM-0003", "reference-db", "user"), ("MEM-0002", "reference-db", "agent")]
    assert all(note["changes_it_names_now"] == {"CHG-4471": "active"} for note in notes)
    assert all(note["valid"] == "until the next change on reference-db: none since" for note in notes)
    replay(case("s04-conflicting-shift-notes"), tools.trace)  # A recall replays as recorded.


PERSONAL_LOG = "Gateway timeout: trader alex.trader@example.net, account ACC-204517, callback +351 912 345 678."
PERSONAL = ("alex.trader@example.net", "ACC-204517", "+351 912 345 678")


def test_no_personal_data_reaches_a_model(tmp_path: Path) -> None:
    scenario = yaml.safe_load(case("s04-stale-false-positive").read_text(encoding="utf-8"))
    scenario["incident"]["summary"] += f" {PERSONAL_LOG}"
    scenario["logs"] = [{"at": 5, "component": "order-gateway", "instance": "order-gateway-2", "level": "WARN", "message": PERSONAL_LOG}]
    ticket = {"key": "MRX-2301", "project": "MRX", "issue_type": "Incident", "summary": "Gateway slow", "reporter": "member-support", "component": "order-gateway"}
    scenario["tickets"] = [{"at": 5, **ticket, "description": PERSONAL_LOG, "priority": "High"}]
    scenario["memory_seed"][0]["content"] += f" {PERSONAL_LOG}"
    path = tmp_path / "s04-stale-false-positive.yaml"
    path.write_text(yaml.safe_dump(scenario), encoding="utf-8")
    reads = {"read_logs": {"component": "order-gateway", "contains": "Gateway timeout"}, "tickets_get_issue": {"key": "MRX-2301"}, "recall": {"component": "order-gateway"}}
    sent: list[str] = []
    seen: dict[str, str] = {}  # what each read returned, and what the planner was asked, as a model got it

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.append(ModelMessagesTypeAdapter.dump_json(messages).decode())
        parts = [part for message in messages for part in message.parts]
        if "escalate" in {tool.name for tool in info.output_tools}:
            seen["planner"] = next(part.content for part in parts if isinstance(part, UserPromptPart))
            return ModelResponse(parts=[ToolCallPart("escalate", {"gap": "nothing to act on", "tickets": []})])
        output = info.output_tools[0].name
        returns = [part for part in parts if isinstance(part, ToolReturnPart) and part.tool_name != output]
        seen.update({part.tool_name: json.dumps(part.content) for part in returns})
        todo = [name for name in reads if name in {tool.name for tool in info.function_tools}][len(returns) :]
        if todo:
            return ModelResponse(parts=[ToolCallPart(todo[0], reads[todo[0]])])
        quoted = " ".join(json.dumps(part.content) for part in returns)  # a model that quotes what it read
        return ModelResponse(parts=[ToolCallPart(output, {"claim": quoted, "evidence": [part.content["step"] for part in returns]})])

    tools = MeridianTools(Simulator(path))
    memory = MemoryStore(tmp_path / "memory.db")
    memory.seed(tools.sim.scenario.memory_seed)
    model = FunctionModel(respond)
    plane = Plane(tools, tmp_path / "store.db", investigators(model), planner(model), memory=memory)
    plane.start(tools.sim.incident_brief())
    plane.run(plane.settled)
    assert sent and not [value for text in sent for value in PERSONAL if value in text]
    assert all(mask in seen[name] for name in ("read_logs", "tickets_get_issue", "recall", "planner") for mask in ("[email]", "[account]", "[phone]"))
    assert [finding.phase for finding in plane.store.list("Finding")] == ["admitted", "admitted"]
    assert all(value in json.dumps([call.result for call in tools.trace], default=str) for value in PERSONAL)  # The exchange and code parts aren't masked.



def reading(ticket_read: tuple[str, dict], asked: list[str], retries: list[str]) -> FunctionModel:
    """changes-and-links reads its changes; instances-and-data makes `ticket_read`. Asked about planned work, it reads
    MRX-4812 unless it has, then names its window on order-gateway-2, citing step 1 at first, then that read once
    admission refuses step 1."""
    first = {"changes-and-links": ("recent_changes", {}), "instances-and-data": ticket_read}

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        output = info.output_tools[0]
        part = "instances-and-data" if "tickets_get_issue" in {tool.name for tool in info.function_tools} else "changes-and-links"
        parts = [item for message in messages for item in message.parts]
        returns = [item for item in parts if isinstance(item, ToolReturnPart) and item.tool_name != output.name]
        if not returns:
            return ModelResponse(parts=[ToolCallPart(*first[part])])
        if "constraints" not in output.parameters_json_schema["properties"]:
            step = returns[0].content["step"]
            return ModelResponse(parts=[ToolCallPart(output.name, {"claim": f"read step {step}", "evidence": [step]})])
        read = [item.content["step"] for item in returns if item.tool_name == "tickets_get_issue"]
        if not read:
            return ModelResponse(parts=[ToolCallPart("tickets_get_issue", {"key": "MRX-4812"})])
        prompts = [item.content for item in parts if isinstance(item, ToolReturnPart) and item.outcome == "retried"]
        asked[:] = [item.content for item in parts if isinstance(item, UserPromptPart)][-1:]
        retries[:] = prompts
        window = {"ticket": "MRX-4812", "step": read[-1] if prompts else 1, "target": "order-gateway-2", "forbids": ["restart_instance"], "until": "12:00", "reason": "journal replay"}
        return ModelResponse(parts=[ToolCallPart(output.name, {"constraints": [window]})])

    return FunctionModel(respond)


@pytest.mark.parametrize(
    "ticket_read", [("tickets_get_issue", {"key": "MRX-4812"}), ("tickets_search_issues", {"text": "latency", "component": "order-gateway"})], ids=["it read the ticket", "its search missed it"]
)
def test_planned_work_on_the_component_is_asked_about_vetted_and_put_in_force(ticket_read: tuple[str, dict], tmp_path: Path) -> None:
    """MRX-4812 is open planned work on order-gateway: whether instances-and-data's own reads showed it or code's search
    found it, code asks the reader what the work rules out. Citing a step that isn't its read of the ticket, it's retried
    with admission's reasons; once admitted, the constraint is in force."""
    asked: list[str] = []
    retries: list[str] = []
    tools = MeridianTools(Simulator(case("n03-maintenance-window")))
    plane = Plane(tools, tmp_path / "store.db", investigators(reading(ticket_read, asked, retries)))
    plane.start(tools.sim.incident_brief())
    plane.run(lambda: len(plane.store.list("Finding")) == 2 and not plane.incidents.pending())
    assert asked == ["Your reads showed planned work on order-gateway: MRX-4812. What does it rule out?"]
    assert len(retries) == 1 and "constraint MRX-4812/order-gateway-2: step 1 is not a successful ticket read of yours that showed MRX-4812" in retries[0]
    finding = plane.store.get("Finding", "INC-5301/instances-and-data")
    assert finding.phase == "admitted" and [limit["target"] for limit in finding.spec["constraints"]] == ["order-gateway-2"]
    [constraint] = plane.store.list("Constraint")
    assert (constraint.name, constraint.phase, constraint.spec["forbids"]) == ("MRX-4812/order-gateway-2", "active", ["restart_instance"])


def test_a_reader_that_saw_no_planned_work_is_not_asked_about_it(tmp_path: Path) -> None:
    asked: list[str] = []
    tools = MeridianTools(Simulator(case("s03-alert-and-ticket")))
    plane = Plane(tools, tmp_path / "store.db", investigators(reading(("tickets_search_issues", {"component": "order-gateway"}), asked, [])))
    plane.start(tools.sim.incident_brief())
    plane.run(lambda: len(plane.store.list("Finding")) == 2)
    assert asked == [] and plane.store.get("Finding", "INC-3101/instances-and-data").spec["constraints"] == []
