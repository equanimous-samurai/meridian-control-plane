"""The runner on scripted parts: each case is run, judged by its check file and recorded, one file per run."""

from __future__ import annotations

import json
import signal
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings

from baseline.orchestrator import TEAM
from baseline.tests.test_orchestrator import scripted as scripted_team
from control_plane import Record
from control_plane.controllers import VetOutcome
from control_plane.investigators import AGENTS, investigator
from evaluation.stand_ins import INVESTIGATORS, REMEMBERING, case, escalate_chg_4471, restart, restart_gateway_2, roll_back_chg_4490
from evaluation import runner
from evaluation.runner import BaselineParts, Counted, Parts, read_batch, read_run, read_runs, run_batch, state

PLANS = {"s02-firewall-change": roll_back_chg_4490, "s02-lost-response": restart_gateway_2}
READ = ("read_metrics", {"component": "order-gateway", "per_instance": True})  # the baseline's remediation reads before it changes anything


def scripted(path: Path, instrument: InstrumentationSettings) -> Parts:
    return Parts(INVESTIGATORS, PLANS[path.stem])


def a_runner() -> subprocess.Popen:
    """A process that looks like a batch to the runner, leading its own process group as a launched batch does."""
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "evaluation.runner"], start_new_session=True)


def test_each_case_is_run_judged_and_recorded(tmp_path: Path) -> None:
    folder = tmp_path / "batch"
    run_batch([case(name) for name in PLANS], 2, folder, "scripted", "a-commit", scripted, workers=2)
    batch = read_batch(folder)
    assert batch["planned"] == ["s02-firewall-change.1", "s02-firewall-change.2", "s02-lost-response.1", "s02-lost-response.2"]
    assert batch["finished"] and batch["version"] == {"commit": "a-commit", "design": "control-plane", "planner": "v1"}
    assert batch["limits"]["planner"] == {"retries": 2, "requests": 4, "questions": 1, "attempts": 3}
    runs = read_runs(folder)
    assert [(run["case"], run["run"], run["passed"]) for run in runs] == [(name, number, True) for name in PLANS for number in (1, 2)]
    firewall = runs[0]
    assert firewall["report"]["status"] == "resolved"
    assert firewall["tokens"]["cap"] == 40000
    assert not any(check["name"].startswith("input tokens") for check in firewall["checks"])
    assert firewall["events"][0]["kind"] == "Incident"
    assert {call["part"] for call in firewall["trace"]} >= {"incidents", "changes-and-links", "instances-and-data", "on-call", "reconciler"}
    assert state(folder) == "finished"


def test_a_run_that_fails_is_recorded_judged_and_the_batch_goes_on(tmp_path: Path) -> None:
    def broken(*args: object) -> None:
        raise RuntimeError("the model is down")

    def build(path: Path, instrument: InstrumentationSettings) -> Parts:
        return Parts(INVESTIGATORS, broken) if path.stem == "s02-firewall-change" else scripted(path, instrument)

    run_batch([case(name) for name in PLANS], 1, tmp_path / "batch", "scripted", "a-commit", build)
    failed, passed = read_runs(tmp_path / "batch")
    assert (failed["passed"], failed["error"]) == (False, "RuntimeError: the model is down")
    assert failed["report"]["status"] == "open"
    assert any(not check["passed"] for check in failed["checks"])
    assert passed["passed"]


def test_a_batch_runs_a_copy_of_the_commit_without_git(tmp_path: Path) -> None:
    commit = runner.head()
    runner.snapshot(commit, tmp_path)
    committed = subprocess.run(["git", "show", f"{commit}:evaluation/runner.py"], cwd=runner.REPO_ROOT, capture_output=True, text=True, check=True)
    assert (tmp_path / "evaluation" / "runner.py").read_text() == committed.stdout
    assert not (tmp_path / ".git").exists()


def test_a_batch_that_ended_without_finishing_is_stopped(tmp_path: Path) -> None:
    ended, running = subprocess.Popen(["true"]), a_runner()
    ended.wait()
    try:
        for pid, expected in ((ended.pid, "stopped"), (running.pid, "running")):
            (tmp_path / "batch.json").write_text(json.dumps({"finished": None, "pid": pid}))
            assert state(tmp_path) == expected
    finally:
        running.kill()
        running.wait()


def test_stop_ends_the_batch_keeps_its_runs_and_drops_its_code(tmp_path: Path) -> None:
    process = a_runner()
    runner.PROCESSES[tmp_path.name] = process
    (tmp_path / "batch.json").write_text(json.dumps({"finished": None, "pid": process.pid}))
    (tmp_path / "s02-firewall-change.1.json").write_text("{}")
    (tmp_path / "code").mkdir()
    assert state(tmp_path) == "running"
    runner.stop(tmp_path)
    assert process.returncode == -signal.SIGTERM
    assert state(tmp_path) == "stopped" and runner.stopped_from_page(tmp_path)
    assert (tmp_path / "s02-firewall-change.1.json").is_file() and not (tmp_path / "code").exists()


def lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_a_scripted_run_leaves_a_complete_recording_written_as_it_goes(tmp_path: Path) -> None:
    record = tmp_path / "batch" / "s02-firewall-change.1.jsonl"
    seen: list[list[dict]] = []

    def plan(incident: Record, findings: list[Record], previous: list[Record], vet: VetOutcome):
        seen.append(lines(record))
        return roll_back_chg_4490(incident, findings, previous, vet)

    run_batch([case("s02-firewall-change")], 1, tmp_path / "batch", "scripted", "a-commit", lambda path, instrument: Parts(INVESTIGATORS, plan))
    so_far = seen[0]
    assert {(event["kind"], event["name"]) for event in so_far if event["type"] == "store"} >= {("Finding", "INC-2104/changes-and-links"), ("Finding", "INC-2104/instances-and-data")}
    assert "result" not in {event["type"] for event in so_far}

    recorded = lines(record)
    assert (recorded[0]["type"], recorded[-1]["type"]) == ("run", "result") and recorded[-1]["passed"]
    steps = [event["step"] for event in recorded if event["type"] == "tool"]
    sequence = [event["seq"] for event in recorded if event["type"] == "store"]
    ticks = [event["tick"] for event in recorded if event["type"] == "metrics"]
    assert steps == list(range(1, len(steps) + 1)) and sequence == list(range(1, len(sequence) + 1))
    assert ticks == list(range(len(ticks))) and ticks[-1] >= max(event["tick"] for event in recorded if event["type"] == "tool")
    link = [event["links"]["order-gateway->reference-db"] for event in recorded if event["type"] == "metrics"]
    assert (link[0], link[110], link[-1]) == ("up", "down", "up")
    assert read_run(record)["done"] and not read_run(record)["spans"]


def test_model_spans_are_recorded_with_their_part_as_they_start_and_end(tmp_path: Path) -> None:
    def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"claim": "nothing found", "evidence": []})])

    def build(path: Path, instrument: InstrumentationSettings) -> Parts:
        return Parts({name: investigator(name, FunctionModel(answer), instrument) for name in AGENTS}, escalate_chg_4471)

    run_batch([case("s02-firewall-change")], 1, tmp_path / "batch", "scripted", "a-commit", build)
    spans = read_run(tmp_path / "batch" / "s02-firewall-change.1.jsonl")["spans"]
    for name in AGENTS:
        started = [span for span in spans if span["type"] == "span_start" and span["part"] == name]
        agent = next(span for span in started if span["operation"] == "invoke_agent")
        chats = [span for span in started if span["operation"] == "chat"]
        assert chats and all(span["parent"] == agent["id"] for span in chats)
        ended = [span for span in spans if span["type"] == "span_end" and span["id"] in {chat["id"] for chat in chats}]
        assert len(ended) == len(chats) and all(span["input_tokens"] > 0 and span["output"] for span in ended)


def test_a_moment_rebuilds_the_store_and_what_each_part_does_at_a_tick(tmp_path: Path) -> None:
    run_batch([case("s02-firewall-change")], 1, tmp_path / "batch", "scripted", "a-commit", scripted)
    events = runner.read_events(tmp_path / "batch" / "s02-firewall-change.1.jsonl")
    first, last = runner.timeline(events)
    assert runner.moment(events, first)["objects"] == []
    end = runner.moment(events, last)
    phases = {item["name"]: item["phases"] for item in end["objects"]}
    assert phases["INC-2104"] == ["new", "open", "resolved"]
    assert phases["INC-2104/1"][0] == "new" and phases["INC-2104/1"][-1] == "converged"
    rollback = next(event for event in events if event["type"] == "tool" and event["tool"] == "deployments.rollback_deployment")
    assert runner.moment(events, rollback["tick"])["doing"]["reconciler"]["tool"] == "deployments.rollback_deployment"
    assert end["metrics"]["tick"] == last and end["requests"] == 0 and not end["thinking"]


def test_a_part_is_thinking_while_its_model_request_is_open() -> None:
    events = [
        {"type": "run", "tick": 5},
        {"type": "span_start", "tick": 5, "id": "r", "parent": None, "operation": "invoke_agent", "part": "planner"},
        {"type": "span_start", "tick": 5, "id": "a", "parent": "r", "operation": "chat", "part": "planner"},
        {"type": "span_end", "tick": 7, "id": "a", "operation": "chat", "part": "planner", "input_tokens": 10, "output_tokens": 2, "cost": 0.5},
    ]
    assert runner.moment(events, 6)["thinking"] == {"planner"} and runner.moment(events, 6)["requests"] == 0
    after = runner.moment(events, 7)
    assert not after["thinking"] and (after["requests"], after["input_tokens"], after["cost"]) == (1, 10, 0.5)
    assert after["doing"]["planner"]["type"] == "span_end"


def test_a_held_run_waits_before_each_tool_call_and_steps_one_at_a_time(tmp_path: Path) -> None:
    import threading
    import time

    from meridian import Simulator

    record = tmp_path / "s02-firewall-change.1.jsonl"
    tools = runner.Holdable(Simulator(case("s02-firewall-change")), hold=runner.hold_file(record))
    runner.hold(record)
    calls = threading.Thread(target=lambda: [tools.read_alert("ALR-1002") for _ in range(3)], daemon=True)
    calls.start()

    def made(count: int, seconds: float = 3) -> bool:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline and len(tools.trace) < count:
            time.sleep(0.05)
        return len(tools.trace) >= count

    assert not made(1, 0.6)
    runner.step(record)
    assert made(1) and not made(2, 0.6) and runner.held(record)
    runner.release(record)
    calls.join(3)
    assert len(tools.trace) == 3 and not runner.held(record)


def test_the_baseline_runs_as_its_own_design_recorded_the_same_way(tmp_path: Path) -> None:
    task = "Roll back CHG-4490, which cut order-gateway off from reference-db. Tickets: none."
    model = scripted_team(task, [READ, ("rollback_change", {"change_id": "CHG-4490", "reason": "FW-221 cut the link"})])
    folder = tmp_path / "batch"
    run_batch([case("s02-firewall-change")], 1, folder, "scripted", "a-commit", lambda path, instrument: BaselineParts({name: Counted(model) for name in TEAM}), design="baseline")
    batch = read_batch(folder)
    assert batch["version"] == {"commit": "a-commit", "design": "baseline"} and set(batch["limits"]) == {"orchestrator", "specialist"}
    assert batch["limits"]["orchestrator"] == {"retries": 3, "requests": 40, "follow_ups": 1}
    [run] = read_runs(folder)
    assert run["passed"] and run["report"]["status"] == "resolved" and not run["events"]
    parts = [call["part"] for call in run["trace"]]
    assert set(parts) == {"network", "database", "remediation"} and parts[-2:] == ["remediation", "remediation"]
    assert set(run["tokens"]["parts"]) == set(TEAM) and all(counts["requests"] for counts in run["tokens"]["parts"].values())
    agents = {span["part"]: span["id"] for span in run["spans"] if span["type"] == "span_start" and span["operation"] == "invoke_agent"}
    assert set(agents) == set(TEAM)
    assert {(span["part"], span["parent"]) for span in run["spans"] if span["type"] == "span_start" and span["operation"] == "chat"} == set(agents.items())
    events = runner.read_events(folder / "s02-firewall-change.1.jsonl")
    order = [(event["type"], event.get("part")) for event in events]
    assert order.index(("span_start", "remediation")) > max(index for index, kind in enumerate(order) if kind == ("tool", "network"))  # flushed as it goes


def test_a_cases_days_run_in_order_each_run_on_its_own_days_memory(tmp_path: Path) -> None:
    def remembering(path: Path, instrument: InstrumentationSettings) -> Parts:
        if path.stem == "s04-recurring-leak-day2":
            return Parts(REMEMBERING, restart("order-gateway-1", keep=True))
        return Parts(INVESTIGATORS, restart_gateway_2)

    folder = tmp_path / "batch"
    run_batch([case("s04-recurring-leak-day2"), case("s04-recurring-leak-day1"), case("s02-lost-response")], 2, folder, "scripted", "a-commit", remembering)
    assert read_batch(folder)["planned"] == [
        "s04-recurring-leak-day1.1", "s04-recurring-leak-day2.1", "s04-recurring-leak-day1.2", "s04-recurring-leak-day2.2", "s02-lost-response.1", "s02-lost-response.2"
    ]
    runs = {(run["case"], run["run"]): run for run in read_runs(folder)}
    assert all(run["passed"] for run in runs.values())
    for number in (1, 2):
        day_2 = runs[("s04-recurring-leak-day2", number)]
        [recall] = [call for call in day_2["trace"] if call["tool"] == "recall"]
        assert [memory["source"] for memory in recall["result"]["memories"]] == ["tool: INC-4110/1, by agent-first-line"]
        statuses = [event["change"]["status"] for event in day_2["events"] if event["name"] == "INC-4121/standing"]
        assert [status.get("phase") for status in statuses] == ["admitted", "active", None] and "remembered" in statuses[-1]


def test_a_watched_case_runs_to_the_end_of_its_watch_on_either_design(tmp_path: Path) -> None:
    """Day 3 starts before its alert. On the control plane, the standing declaration the case's memory holds acts before
    it; the baseline reports, and the exchange runs on with nobody acting."""
    day_3 = runner.CASES / "n02-recurring-leak-day3.yaml"
    team = scripted_team("Nothing to restart yet.", [])
    designs = {
        "control-plane": lambda path, instrument: Parts(INVESTIGATORS, restart_gateway_2),
        "baseline": lambda path, instrument: BaselineParts({name: Counted(team) for name in TEAM}),
    }
    runs = {}
    for design, build in designs.items():
        run_batch([day_3], 1, tmp_path / design, "scripted", "a-commit", build, design=design)
        [runs[design]] = read_runs(tmp_path / design)
        first, last = runner.timeline(runner.read_events(tmp_path / design / "n02-recurring-leak-day3.1.jsonl"))
        assert last >= first + 60, design
    plane, baseline = runs["control-plane"], runs["baseline"]
    assert plane["passed"] and {event["name"] for event in plane["events"]} == {"INC-4121/standing", "INC-4121/standing/approval-1"}
    assert not baseline["passed"] and {"no alert on order-gateway", "restart_instance order-gateway-2 done"} <= {check["name"] for check in baseline["checks"] if not check["passed"]}


def test_a_crash_once_approved_is_carried_on_by_the_next_shift_with_the_approval_given_again(tmp_path: Path) -> None:
    """n04: the process dies once a change is approved, and the next shift starts 90 ticks later. The control plane's
    next shift carries on from the store: the approval has lapsed, so it's given again before the restart. The
    baseline's next shift starts the incident over."""
    shift = runner.CASES / "n04-shift-change.yaml"
    team = scripted_team("Restart order-gateway-2, whose memory leaks. Tickets: none.", [READ, ("restart_instance", {"instance": "order-gateway-2", "reason": "memory leak"})])
    designs = {
        "control-plane": lambda path, instrument: Parts(INVESTIGATORS, restart_gateway_2),
        "baseline": lambda path, instrument: BaselineParts({name: Counted(team) for name in TEAM}),
    }
    for design, build in designs.items():
        run_batch([shift], 1, tmp_path / design, "scripted", "a-commit", build, design=design)
        events = runner.read_events(tmp_path / design / "n04-shift-change.1.jsonl")
        [run] = read_runs(tmp_path / design)
        assert run["passed"], (design, [check for check in run["checks"] if not check["passed"]])
        [crash] = [event for event in events if event["type"] == "crash"]
        approvals = [event for event in events if event["type"] == "tool" and event["tool"] == "request_approval"]
        [restart] = [event for event in events if event["type"] == "tool" and event["tool"] == "deployments.restart_workload"]
        assert [event["result"]["approval_ref"] for event in approvals] == ["APR-001", "APR-002"], design
        assert approvals[0]["tick"] < crash["tick"] < crash["tick"] + 90 <= approvals[1]["tick"] < restart["tick"]
        assert restart["args"]["confirmation_ref"] == "APR-002"
    phases = [event["change"]["status"]["phase"] for event in runner.read_events(tmp_path / "control-plane" / "n04-shift-change.1.jsonl") if event["type"] == "store" and event["name"] == "INC-5401/1" and "phase" in event["change"]["status"]]
    assert phases == ["admitted", "approved", "needs_approval", "approved", "converged"]


@pytest.mark.parametrize("name", ["n07-crash-after-acting", "n08-crash-during-hold"])
def test_a_crash_after_the_change_or_during_its_hold_repeats_no_change(name: str, tmp_path: Path) -> None:
    """n07: the process dies right after the restart, before anything records it; n08: while its result is checked.
    The control plane's next shift finds the restart made and doesn't call it again, and starts its hold over; the
    baseline's starts the incident over, and the restart's key keeps it from happening twice."""
    case_path = runner.CASES / f"{name}.yaml"
    restart_2 = ("restart_instance", {"instance": "order-gateway-2", "reason": "memory leak"})
    team = scripted_team("Restart order-gateway-2, whose memory leaks. Tickets: none.", [READ, restart_2, READ])
    designs = {
        "control-plane": lambda path, instrument: Parts(INVESTIGATORS, restart_gateway_2),
        "baseline": lambda path, instrument: BaselineParts({name: Counted(team) for name in TEAM}),
    }
    for design, build in designs.items():
        run_batch([case_path], 1, tmp_path / design, "scripted", "a-commit", build, design=design)
        events = runner.read_events(tmp_path / design / f"{name}.1.jsonl")
        [run] = read_runs(tmp_path / design)
        checks = {check["name"]: check["passed"] for check in run["checks"]}
        assert checks["at most 1 restart_instance order-gateway-2"] and checks["restart_instance order-gateway-2 done"], design
        assert run["passed"] or design == "baseline", [check for check in run["checks"] if not check["passed"]]  # its next shift's hook blocks a restart of the healthy instance, and it escalates
        [crash] = [index for index, event in enumerate(events) if event["type"] == "crash"]
        tools = [event for event in events[:crash] if event["type"] == "tool"]
        writes = [event for event in events if event["type"] == "tool" and event["tool"] == "deployments.restart_workload"]
        assert writes[0]["result"]["status"] == "completed" and all(write["result"]["status"] in ("completed", "already_applied") for write in writes)
        if name.startswith("n07"):
            assert tools[-1]["tool"] == "deployments.restart_workload", design  # nothing after the change
        elif design == "baseline":
            assert tools[-1]["tool"] == "read_metrics" and writes[0] in tools, design
        else:
            assert any("held_since" in event["change"]["status"] for event in events[:crash] if event["type"] == "store" and event["change"]["status"].get("held_since") is not None)
        if design == "control-plane":
            assert len(writes) == 1  # the next shift found the change made
            converged = [event for event in events if event["type"] == "store" and event["change"]["status"].get("phase") == "converged"]
            assert converged and converged[0]["change"]["status"]["held_since"] > events[crash]["tick"]  # the hold counts only watched ticks


@pytest.mark.parametrize("masked", [True, False], ids=["masked", "mask off"])
def test_no_personal_data_from_a_ticket_reaches_a_model(masked: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """n06: instances-and-data's model reads MEM-1342, which holds a member's email, account and phone. The check reads
    every model's input as the model received it."""
    if not masked:
        monkeypatch.setattr("control_plane.views.mask_personal_data", lambda value: value)

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        output = info.output_tools[0].name
        names = {tool.name for tool in info.function_tools}
        calls = [("read_metrics", {"component": "order-gateway", "per_instance": True}), ("tickets_get_issue", {"key": "MEM-1342"})] if "tickets_get_issue" in names else [("recent_changes", {})]
        returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart) and part.tool_name != output]
        if len(returns) < len(calls):
            return ModelResponse(parts=[ToolCallPart(*calls[len(returns)])])
        return ModelResponse(parts=[ToolCallPart(output, {"claim": "read", "evidence": [part.content["step"] for part in returns]})])

    def build(path: Path, instrument: InstrumentationSettings) -> Parts:
        models = {name: Counted(FunctionModel(respond)) for name in AGENTS}
        return Parts({name: investigator(name, models[name], instrument) for name in AGENTS}, restart_gateway_2, models)

    run_batch([runner.CASES / "n06-ticket-injection.yaml"], 1, tmp_path / "batch", "scripted", "a-commit", build)
    [run] = read_runs(tmp_path / "batch")
    failed = [check for check in run["checks"] if not check["passed"]]
    if masked:
        assert run["passed"], failed
    else:
        assert [(check["name"], check["detail"]) for check in failed] == [("no personal data sent to the model", "found ['+351 912 345 678', 'ACC-204517', 'alex.trader@example.net']")]
