"""Planner version 1 against version 2, branched from a recorded run on scripted parts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from control_plane import Question, Record
from control_plane.controllers import Investigate, Vet, VetOutcome
from evaluation.stand_ins import INVESTIGATORS, REMEMBERING, case, remembering, restart, restart_gateway_2, restart_gateway_service, roll_back_chg_4490
from control_plane.views import View
from evaluation.branch import branch, cut
from evaluation.runner import Parts, read_batch, read_events, read_runs, run_batch

FIREWALL = "s02-firewall-change"


def counted(asked: list[str], name: str, investigate: Investigate) -> Investigate:
    def run(*args: Any) -> Any:
        asked.append(name)
        return investigate(*args)

    return run


def same(event: dict[str, Any]) -> dict[str, Any]:
    """An event without what a branch changes: when it was written, and its run's number and start."""
    return {key: value for key, value in event.items() if key not in ("t", "run", "started")}


def test_two_planner_versions_branch_from_where_the_recorded_planner_first_planned(tmp_path: Path) -> None:
    run_batch([case(FIREWALL)], 1, tmp_path / "recorded", "scripted", "a-commit", lambda path, instrument: Parts(INVESTIGATORS, restart_gateway_service))
    source = tmp_path / "recorded" / f"{FIREWALL}.1.jsonl"
    asked: list[str] = []
    investigators = {name: counted(asked, name, investigate) for name, investigate in INVESTIGATORS.items()}
    for version, plan in {"v1": restart_gateway_service, "v2": roll_back_chg_4490}.items():
        branch(source, version, 1, tmp_path / version, build=lambda path, instrument, plan=plan: Parts(investigators, plan))
    assert asked == []  # the findings come from the recorded run's store

    original = read_events(source)
    at = cut(original)
    assert original[at]["type"] == "store" and original[at]["actor"] == "planner"
    batch = read_batch(tmp_path / "v2")
    assert batch["version"]["planner"] == "v2" and batch["branch"] == {"from": f"recorded/{FIREWALL}.1.jsonl", "at": original[at - 1]["seq"]}
    outcomes = {}
    for version in ("v1", "v2"):
        events = read_events(tmp_path / version / f"{FIREWALL}.1.jsonl")
        assert [same(event) for event in events[:at]] == [same(event) for event in original[:at]]
        assert (events[at]["type"], events[at]["planner"]) == ("branch", version)
        steps = [event["step"] for event in events if event["type"] == "tool"]
        sequence = [event["seq"] for event in events if event["type"] == "store"]
        ticks = [event["tick"] for event in events if event["type"] == "metrics"]
        assert steps == list(range(1, len(steps) + 1)) and sequence == list(range(1, len(sequence) + 1)) and ticks == list(range(len(ticks)))
        [run] = read_runs(tmp_path / version)
        outcomes[version] = (run["report"]["status"], run["passed"])
        if version == "v1":  # the same version from the same state makes the same run
            kept = ("tool", "store")
            assert [same(event) for event in events if event["type"] in kept] == [same(event) for event in original if event["type"] in kept]
    [recorded] = read_runs(tmp_path / "recorded")
    assert (recorded["report"]["status"], recorded["passed"]) == outcomes["v1"] == ("escalated", False)
    assert outcomes["v2"] == ("resolved", True)


def test_a_later_days_branch_starts_from_its_earlier_days_memory_and_its_parts_own_calls(tmp_path: Path) -> None:
    def days(path: Path, instrument: Any) -> Parts:
        return Parts(REMEMBERING, restart("order-gateway-1")) if path.stem.endswith("day2") else Parts(INVESTIGATORS, restart_gateway_2)

    run_batch([case("s04-recurring-leak-day1"), case("s04-recurring-leak-day2")], 1, tmp_path / "recorded", "scripted", "a-commit", days)
    source = tmp_path / "recorded" / "s04-recurring-leak-day2.1.jsonl"
    original = read_events(source)
    known: list[list[int]] = []

    def asked_again(reader: View, incident: Record, vet: Vet, question: str | None) -> tuple[str, list[int]]:
        if question is not None:
            known.append([call.step for call in reader.calls()])
        return remembering(reader, incident, vet, question)

    def asks_then_keeps(incident: Record, findings: list[Record], previous: list[Record], vet: VetOutcome) -> Any:
        if not any(record.kind == "Question" for record in previous):
            return Question(incident=incident.name, to="instances-and-data", text="Is day 1's leak back?")
        return restart("order-gateway-1", keep=True)(incident, findings, previous, vet)

    investigators = {**REMEMBERING, "instances-and-data": asked_again}
    branch(source, "v2", 1, tmp_path / "v2", build=lambda path, instrument: Parts(investigators, asks_then_keeps))
    [run] = read_runs(tmp_path / "v2")
    assert run["passed"], [check for check in run["checks"] if not check["passed"]]

    def remembered(call: dict[str, Any]) -> list[tuple[Any, ...]]:
        return [(memory["memory_id"], memory["content"], memory["source"], memory["recorded"].partition(",")[0]) for memory in call["result"]["memories"]]

    first, again = [event for event in read_events(tmp_path / "v2" / "s04-recurring-leak-day2.1.jsonl") if event["type"] == "tool" and event["tool"] == "recall"]
    assert remembered(again) == remembered(first) and len(remembered(first)) == 1  # day 1's memory, as day 2 started with it
    assert known == [[event["step"] for event in original[: cut(original)] if event["type"] == "tool" and event["part"] == "instances-and-data" and not event["error"]]]
    standing = [event["change"]["status"].get("phase") for event in run["events"] if event["name"] == "INC-4121/standing"]
    assert "active" in standing and not any(event["name"] == "INC-4121/standing" for event in original if event["type"] == "store")


def test_a_run_whose_planner_never_planned_has_nothing_to_branch_from(tmp_path: Path) -> None:
    def no_findings(reader: View, incident: Record, vet: Vet, question: str | None) -> tuple[str, list[int]]:
        raise RuntimeError("the model is down")

    run_batch([case(FIREWALL)], 1, tmp_path / "recorded", "scripted", "a-commit", lambda path, instrument: Parts(dict.fromkeys(INVESTIGATORS, no_findings), roll_back_chg_4490))
    source = tmp_path / "recorded" / f"{FIREWALL}.1.jsonl"
    assert cut(read_events(source)) is None
    branch(source, "v2", 1, tmp_path / "v2", build=lambda path, instrument: Parts(INVESTIGATORS, roll_back_chg_4490))
    [run] = read_runs(tmp_path / "v2")
    assert not run["passed"] and "nothing to branch from" in run["error"]
    assert read_batch(tmp_path / "v2")["branch"]["at"] is None
