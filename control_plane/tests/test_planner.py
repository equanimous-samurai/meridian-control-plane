"""The model planner on a scripted model: it declares a fix, asks a follow-up through the store, or escalates with the gap."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import pytest
from evaluation import stand_ins
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    ModelResponsePart,
    RetryPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from evaluation.stand_ins import INVESTIGATORS, LINK_UP_AND_NO_ERRORS, case, check

from meridian import MeridianTools, Simulator
from meridian.evaluate import evaluate

from control_plane import Plane, Record, report
from control_plane.controllers import Investigate, Vet
from control_plane.planner import INSTRUCTIONS, RECURRENCE, RETRIES, planner
from control_plane.views import View

Script = Callable[[str, list[str]], ModelResponsePart]
Seen = list[tuple[str, list[str]]]


def scripted(script: Script, seen: Seen) -> FunctionModel:
    """Answers each request with `script(the run's prompt, admission's reasons so far)`, and records both."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        parts = [part for message in messages for part in message.parts]
        prompt = next(part.content for part in parts if isinstance(part, UserPromptPart))
        retries = [part.content for part in parts if isinstance(part, RetryPromptPart) or (isinstance(part, ToolReturnPart) and part.outcome == "retried")]
        seen.append((prompt, retries))
        return ModelResponse(parts=[script(prompt, retries)])

    return FunctionModel(respond)


def cited(prompt: str) -> list[int]:
    """The steps the admitted findings cite, as the planner's prompt lists them."""
    return [int(step) for steps in re.findall(r"\(steps ([\d, ]+)\)", prompt) for step in steps.split(", ")]


def declare(evidence: list[int], target: str = "CHG-4490") -> ToolCallPart:
    fix = {"changes": [{"action": "rollback_change", "target": target}], "holds": LINK_UP_AND_NO_ERRORS.model_dump(), "evidence": evidence}
    return ToolCallPart("declare", {**fix, "summary": f"Roll back {target}, which cut order-gateway off from reference-db", "tickets": []})


def started(path: Path, script: Script, seen: Seen, investigators: dict[str, Investigate] = INVESTIGATORS) -> tuple[MeridianTools, Plane, str]:
    tools = MeridianTools(Simulator(case("s02-firewall-change")))
    brief = tools.sim.incident_brief()
    plane = Plane(tools, path, investigators, planner(scripted(script, seen)))
    plane.start(brief)
    plane.run(plane.settled)
    return tools, plane, brief["incident_id"]


def passes(tools: MeridianTools, plane: Plane, incident: str) -> bool:
    result = evaluate(tools.sim, tools.trace, report(plane.store, incident), check("s02-firewall-change"))
    return result.passed


def test_a_declaration_that_cites_the_findings_is_admitted_and_the_case_passes(tmp_path: Path) -> None:
    seen: Seen = []
    tools, plane, incident = started(tmp_path / "store.db", lambda prompt, retries: declare(cited(prompt)), seen)
    assert [retries for _, retries in seen] == [[]]
    assert plane.store.get("Declaration", f"{incident}/1").phase == "converged"
    assert passes(tools, plane, incident)


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_each_planner_version_sends_its_own_instructions_which_differ_only_in_when_a_fault_counts_as_back(version: str, tmp_path: Path) -> None:
    assert INSTRUCTIONS["v1"].replace(RECURRENCE["v1"], "") == INSTRUCTIONS["v2"].replace(RECURRENCE["v2"], "")
    told: list[str | None] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        told.append(info.instructions)
        prompt = next(part.content for message in messages for part in message.parts if isinstance(part, UserPromptPart))
        return ModelResponse(parts=[declare(cited(prompt))])

    tools = MeridianTools(Simulator(case("s02-firewall-change")))
    plane = Plane(tools, tmp_path / "store.db", INVESTIGATORS, planner(FunctionModel(respond), version=version))
    plane.start(tools.sim.incident_brief())
    plane.run(plane.settled)
    assert told == [INSTRUCTIONS[version]]


def test_a_declaration_admission_refuses_is_retried_with_its_reasons(tmp_path: Path) -> None:
    seen: Seen = []
    _, plane, incident = started(tmp_path / "store.db", lambda prompt, retries: declare(cited(prompt) if retries else [1]), seen)
    refused = (
        f"Admission refuses this declaration: evidence step 1 is not cited by an admitted finding of {incident}; "
        "rollback_change CHG-4490: the target is neither in the catalog nor in a change the evidence shows."
    )
    assert [retries for _, retries in seen] == [[], [refused]]
    assert plane.store.get("Declaration", f"{incident}/1").phase == "converged"


def test_keep_reaches_admission_and_a_kept_rollback_is_retried_without_it(tmp_path: Path) -> None:
    seen: Seen = []
    _, plane, incident = started(tmp_path / "store.db", lambda prompt, retries: ToolCallPart("declare", {**declare(cited(prompt)).args, "keep": not retries}), seen)
    refused = "Admission refuses this declaration: keep: only a fix that restarts one instance can be kept, since the standing declaration restarts its component's instances."
    assert [retries for _, retries in seen] == [[], [refused]]
    declaration = plane.store.get("Declaration", f"{incident}/1")
    assert (declaration.phase, declaration.spec["keep"]) == ("converged", False)


def test_three_failed_declarations_escalate_with_the_gap_and_nothing_changes(tmp_path: Path) -> None:
    seen: Seen = []
    tools, plane, incident = started(tmp_path / "store.db", lambda prompt, retries: declare(cited(prompt), target="CHG-9999"), seen)
    assert [record.phase for record in plane.store.list("Declaration")] == ["rejected"] * 3
    assert len(seen) == 3 * (RETRIES + 1)
    assert f"- {incident}/2, rollback_change CHG-9999: rejected, rollback_change CHG-9999: the target" in seen[-1][0]
    escalated = plane.store.get("Incident", incident)
    assert escalated.phase == "escalated"
    assert escalated.status["gap"].startswith(f"3 declarations failed. {incident}/1 rejected: rollback_change CHG-9999")
    assert tools.sim.executor.effects() == []


@pytest.mark.parametrize(
    ("answer", "gap"),
    [
        (ToolCallPart("escalate", {"gap": "CHG-4490 is a firewall change: the network team owns it", "tickets": []}), "CHG-4490 is a firewall change"),
        (TextPart("I can't tell."), "No plan:"),
    ],
)
def test_the_planner_escalates_and_nothing_changes(answer: ModelResponsePart, gap: str, tmp_path: Path) -> None:
    tools, plane, incident = started(tmp_path / "store.db", lambda prompt, retries: answer, [])
    escalated = plane.store.get("Incident", incident)
    assert escalated.phase == "escalated"
    assert escalated.status["gap"].startswith(gap)
    assert plane.store.list("Declaration") == []
    assert tools.sim.executor.effects() == []


def test_a_follow_up_goes_through_the_store_and_its_answer_reaches_the_planner(tmp_path: Path) -> None:
    asked: list[str | None] = []

    def changes_and_links(reader: View, incident: Record, vet: Vet, question: str | None) -> tuple[str, list[int]]:
        asked.append(question)
        return stand_ins.changes_and_links(reader, incident, vet, question)

    def script(prompt: str, retries: list[str]) -> ToolCallPart:
        if "answering" in prompt:
            return declare(cited(prompt))
        return ToolCallPart("ask", {"to": "changes-and-links", "text": "Is CHG-4490 still active?", "tickets": []})

    seen: Seen = []
    tools, plane, incident = started(tmp_path / "store.db", script, seen, {**INVESTIGATORS, "changes-and-links": changes_and_links})
    question = plane.store.get("Question", f"{incident}/question-1")
    assert question.phase == "answered"
    assert asked == [None, "Is CHG-4490 still active?"]
    assert plane.store.get("Finding", question.status["finding"]).phase == "admitted"
    assert 'changes-and-links, answering "Is CHG-4490 still active?" (steps' in seen[-1][0]
    assert plane.store.get("Declaration", f"{incident}/1").phase == "converged"
    assert passes(tools, plane, incident)


def test_a_second_follow_up_escalates_with_the_question(tmp_path: Path) -> None:
    seen: Seen = []
    ask = ToolCallPart("ask", {"to": "instances-and-data", "text": "Which instance is unhealthy?", "tickets": []})
    _, plane, incident = started(tmp_path / "store.db", lambda prompt, retries: ask, seen)
    assert [record.phase for record in plane.store.list("Question")] == ["answered"]
    escalated = plane.store.get("Incident", incident)
    assert (escalated.phase, escalated.status["gap"]) == ("escalated", "Still unknown: Which instance is unhealthy?")
    assert seen[-1][0].endswith("You have no questions left: declare or escalate.")


def test_an_answer_whose_fields_ran_together_is_retried_with_why(tmp_path: Path) -> None:
    """Haiku once wrote the tickets field into the summary, and resent the same call when told only that tickets was missing."""
    seen: Seen = []

    def script(prompt: str, retries: list[str]) -> ToolCallPart:
        fix = declare(cited(prompt))
        if retries:
            return fix
        garbled = {key: value for key, value in fix.args.items() if key != "tickets"}
        return ToolCallPart("declare", {**garbled, "summary": f'{garbled["summary"]}</summary>\n<parameter name="tickets">[]'})

    tools, plane, incident = started(tmp_path / "store.db", script, seen)
    [(_, []), (_, [errors])] = seen
    assert "your answer's fields ran together; end this text where it ends and give each field on its own" in str(errors)
    assert "Field required" in str(errors)
    assert plane.store.get("Declaration", f"{incident}/1").phase == "converged"
    assert passes(tools, plane, incident)
