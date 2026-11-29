"""Admission: code checks what the parts propose before anything is stored."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError
from evaluation.stand_ins import INVESTIGATORS, case

from meridian import MeridianTools, Simulator
from meridian.memory import MemoryStore

from control_plane import Change, Condition, Constraint, Declaration, Finding, Holds, Limit, Plane, Record

GATEWAY_OK = Holds(conditions=[Condition(component="order-gateway", metric="error_rate", op="<", value=0.01)])


@pytest.fixture
def plane(tmp_path: Path) -> Plane:
    return Plane(MeridianTools(Simulator(case("s02-firewall-change"))), tmp_path / "store.db", INVESTIGATORS)


def evidence(plane: Plane) -> list[int]:
    plane.tools.recent_changes(component="order-gateway")
    return [len(plane.tools.trace)]


def found(plane: Plane, incident: str = "INC-2104") -> list[int]:
    """The step of an investigator's call, cited by an admitted finding of the incident."""
    investigator = plane.parts[1]
    investigator.reader.recent_changes(component="order-gateway")
    step = investigator.reader.last_step
    finding = Finding(incident=incident, author=investigator.name, claim="CHG-4490 is active", evidence=[step])
    plane.store.create("Finding", f"{incident}/{investigator.name}/{step}", finding, investigator.name, {"phase": "admitted"})
    return [step]


def declare(plane: Plane, *changes: Change, **fields: object) -> Record:
    fields.setdefault("holds", GATEWAY_OK)
    if "evidence" not in fields:
        fields["evidence"] = found(plane)
    spec = Declaration(incident="INC-2104", changes=list(changes), **fields)
    return plane.store.create("Declaration", f"INC-2104/{len(plane.store.list('Declaration')) + 1}", spec, "planner", {"phase": "admitted"})


def test_a_rollback_the_evidence_shows_is_admitted(plane: Plane) -> None:
    assert declare(plane, Change(action="rollback_change", target="CHG-4490")).phase == "admitted"


def test_a_change_the_evidence_never_showed_is_rejected(plane: Plane) -> None:
    record = declare(plane, Change(action="rollback_change", target="CHG-9999"))
    assert record.phase == "rejected"
    assert "CHG-9999" in record.status["reasons"][0]


def test_evidence_must_be_a_call_that_was_made(plane: Plane) -> None:
    finding = Finding(incident="INC-2104", author="changes-and-links", claim="CHG-4490 cut the link", evidence=[999])
    assert plane.store.create("Finding", "INC-2104/changes-and-links", finding, "changes-and-links", {"phase": "admitted"}).phase == "rejected"


def test_a_finding_cites_only_calls_its_author_made(plane: Plane) -> None:
    investigator = plane.parts[1]
    investigator.reader.recent_changes(component="order-gateway")
    own = Finding(incident="INC-2104", author=investigator.name, claim="CHG-4490 is active", evidence=[investigator.reader.last_step])
    other = Finding(incident="INC-2104", author=investigator.name, claim="CHG-4490 is active", evidence=evidence(plane))
    assert plane.store.create("Finding", "INC-2104/own", own, investigator.name, {"phase": "admitted"}).phase == "admitted"
    record = plane.store.create("Finding", "INC-2104/other", other, investigator.name, {"phase": "admitted"})
    assert record.status["reasons"] == [f"evidence step {other.evidence[0]} is not a call {investigator.name} made"]


def test_a_declaration_cites_only_steps_its_incidents_admitted_findings_cite(plane: Plane) -> None:
    for cited in (found(plane, incident="INC-9999"), evidence(plane)):
        record = declare(plane, Change(action="rollback_change", target="CHG-4490"), evidence=cited)
        assert record.status["reasons"] == [f"evidence step {cited[0]} is not cited by an admitted finding of INC-2104"]


def test_a_finding_needs_evidence(plane: Plane) -> None:
    finding = Finding(incident="INC-2104", author="changes-and-links", claim="nothing found", evidence=[])
    record = plane.store.create("Finding", "INC-2104/changes-and-links", finding, "changes-and-links", {"phase": "admitted"})
    assert record.status["reasons"] == ["a finding needs evidence"]


def test_targets_and_conditions_must_name_real_things(plane: Plane) -> None:
    assert declare(plane, Change(action="restart_instance", target="order-gateway-9")).phase == "rejected"
    nowhere = Holds(conditions=[Condition(link="order-gateway->nowhere", state="up")])
    assert declare(plane, Change(action="rollback_change", target="CHG-4490"), holds=nowhere).phase == "rejected"


def test_an_active_constraint_blocks_only_what_it_forbids(plane: Plane) -> None:
    constraint = Constraint(target="order-gateway", forbids=["restart_instance"], reason="maintenance until 13:00")
    plane.store.create("Constraint", "MRX-maintenance", constraint, "incidents", {"phase": "active"})
    blocked = declare(plane, Change(action="restart_instance", target="order-gateway-1"))
    assert blocked.phase == "rejected"
    assert any("MRX-maintenance" in reason for reason in blocked.status["reasons"])
    assert declare(plane, Change(action="rollback_change", target="CHG-4490")).phase == "admitted"


def test_a_finding_that_names_a_change_cites_the_call_that_showed_it(plane: Plane) -> None:
    investigator = plane.parts[1]
    investigator.reader.recent_changes(component="order-gateway")
    shown = investigator.reader.last_step
    investigator.reader.check_link("order-gateway", "reference-db")
    link = investigator.reader.last_step

    def finding(evidence: list[int]) -> Record:
        spec = Finding(incident="INC-2104", author=investigator.name, claim="CHG-4490 cut order-gateway->reference-db", evidence=evidence)
        return plane.store.create("Finding", f"INC-2104/{investigator.name}/{evidence}", spec, investigator.name, {"phase": "admitted"})

    uncited = finding([link])
    assert uncited.phase == "rejected"
    assert uncited.status["reasons"] == [f"the claim names CHG-4490: cite step {shown}, the call that showed it"]
    assert finding([shown, link]).phase == "admitted"


def test_a_fix_must_show_each_alert_of_its_incident_cleared(plane: Plane) -> None:
    plane.start(plane.tools.sim.incident_brief())  # INC-2104, the incident declare() uses
    errors = Condition(component="order-gateway", metric="error_rate", op="<", value=0.01)
    latency = Condition(component="order-gateway", metric="latency_ms", op="<", value=100)
    partial = declare(plane, Change(action="rollback_change", target="CHG-4490"), holds=Holds(conditions=[errors]))
    assert partial.phase == "rejected"
    assert partial.status["reasons"] == ["the conditions must show order-gateway latency_ms < 100, or tighter, for its alert to clear"]
    whole = declare(plane, Change(action="rollback_change", target="CHG-4490"), holds=Holds(conditions=[errors, latency]))
    assert whole.phase == "admitted"


def test_no_declaration_can_change_a_critical_component(plane: Plane) -> None:
    fix = declare(plane, Change(action="restart_instance", target="reference-db-1"))
    standing = declare(
        plane,
        kind="standing",
        remedies=[Change(action="restart_instance", target="matching-engine-1")],
        valid_until_tick=10_000,
        holds=Holds(conditions=[Condition(instance="matching-engine-1", metric="memory_pct", op="<", value=80)]),
    )
    assert (fix.phase, standing.phase) == ("rejected", "rejected")
    assert "restart_instance reference-db-1: reference-db is critical and first-line agents can't change it; escalate, naming the change, for its owners to decide" in fix.status["reasons"]
    gateway = declare(plane, Change(action="restart_instance", target="order-gateway-1"))
    assert not any("critical" in reason for reason in gateway.status.get("reasons", []))


def test_malformed_output_fails_before_admission() -> None:
    with pytest.raises(ValidationError):
        Condition(component="order-gateway", metric="memory_pct")
    with pytest.raises(ValidationError):
        Condition(instance="order-gateway-1", metric="error_rate", op="<", value=0.01)
    with pytest.raises(ValidationError):
        Declaration(incident="INC", kind="standing", holds=GATEWAY_OK)


def test_a_restart_cites_a_live_read_that_shows_its_instance_unhealthy(tmp_path: Path) -> None:
    plane = Plane(MeridianTools(Simulator(case("s04-recurring-leak-day2"))), tmp_path / "store.db", INVESTIGATORS)
    plane.start(plane.tools.sim.incident_brief())
    investigator = next(part for part in plane.parts if getattr(part, "name", None) == "instances-and-data")
    read = investigator.reader.read_metrics("order-gateway", per_instance=True)
    step = investigator.reader.last_step
    finding = Finding(incident="INC-4121", author=investigator.name, claim="order-gateway-1 is leaking", evidence=[step])
    plane.store.create("Finding", "INC-4121/instances-and-data", finding, investigator.name, {"phase": "admitted"})

    def restart(instance: str) -> Record:
        cleared = [Condition(component="order-gateway", metric="latency_ms", op="<", value=20), Condition(instance="order-gateway-1", metric="memory_pct", op="<", value=90)]
        holds = Holds(conditions=cleared)
        spec = Declaration(incident="INC-4121", changes=[Change(action="restart_instance", target=instance)], holds=holds, evidence=[step])
        return plane.store.create("Declaration", f"INC-4121/{instance}", spec, "planner", {"phase": "admitted"})

    healthy = read["readings"][-1]["instances"]["order-gateway-2"]
    assert restart("order-gateway-2").status["reasons"] == [
        "restart_instance order-gateway-2: no cited live read shows order-gateway-2 unhealthy (memory above 85%, CPU above 90% or not running); "
        f"the cited reads show memory {healthy['memory_pct']}%, CPU {healthy['cpu_pct']}%, running"
    ]
    assert restart("order-gateway-1").phase == "admitted"


def test_only_a_fix_that_memory_shows_came_back_can_be_kept(tmp_path: Path) -> None:
    memory = MemoryStore(tmp_path / "memory.db")
    plane = Plane(MeridianTools(Simulator(case("s04-recurring-leak-day2"))), tmp_path / "store.db", INVESTIGATORS, memory=memory)
    plane.start(plane.tools.sim.incident_brief())
    reader = next(part for part in plane.parts if getattr(part, "name", None) == "instances-and-data").reader
    reader.read_metrics("order-gateway", per_instance=True)
    steps = [reader.last_step]
    record = {"kind": "incident_summary", "subject": "order-gateway", "content": "Restarting order-gateway-2 fixed the leak.", "team": "trading-ops"}
    by_code = {"source_type": "tool", "source_ref": "INC-4110/1", "author": "agent-first-line"}
    for written in (  # Each recall shows the records written so far.
        {"source_type": "user", "source_ref": "rita.alves", "author": "rita.alves", "created_at": "2026-11-03 11:00"},
        {**by_code, "created_at": "2026-11-03 10:00"},  # before CHG-4310, on order-gateway: stale
        {**by_code, "created_at": "2026-11-03 11:00"},
    ):
        memory.add(**record, **written)
        reader.recall(component="order-gateway")
        steps.append(reader.last_step)
    finding = Finding(incident="INC-4121", author="instances-and-data", claim="order-gateway-1 is leaking, as order-gateway-2 did", evidence=steps)
    plane.store.create("Finding", "INC-4121/instances-and-data", finding, "instances-and-data", {"phase": "admitted"})
    read, a_note, a_stale_record, a_record = steps
    cleared = Holds(conditions=[Condition(component="order-gateway", metric="latency_ms", op="<", value=20), Condition(instance="order-gateway-1", metric="memory_pct", op="<", value=90)])

    def kept(*cited: int, change: Change = Change(action="restart_instance", target="order-gateway-1")) -> list[str]:
        spec = Declaration(incident="INC-4121", changes=[change], holds=cleared, evidence=[read, *cited], keep=True)
        return plane.admission("Declaration", spec.model_dump(mode="json"))

    not_shown = (
        "keep: no cited recall shows a fix that held before on order-gateway, recorded by code (source tool) and still valid; "
        "keep a fix only when memory shows the fault came back"
    )
    assert kept() == kept(a_note) == kept(a_stale_record) == [not_shown]
    assert kept(a_record) == []
    assert kept(a_record, change=Change(action="restart_service", target="order-gateway")) == [
        "keep: only a fix that restarts one instance can be kept, since the standing declaration restarts its component's instances"
    ]


def test_a_constraint_rests_on_its_authors_read_of_planned_work_still_open_and_on_its_component(tmp_path: Path) -> None:
    tools = MeridianTools(Simulator(case("n03-maintenance-window")))
    sim = tools.sim
    for key, issue_type, status in (("MRX-4813", "Incident", "Open"), ("MRX-4814", "Change", "Closed")):
        sim.tickets.add({"key": key, "issue_type": issue_type, "summary": "order-gateway work", "status": status, "component": "order-gateway"}, 0, sim.clock)
    plane = Plane(tools, tmp_path / "store.db", INVESTIGATORS)
    investigator, other = plane.parts[2], plane.parts[1]
    steps = {}
    for key in ("MRX-4812", "MRX-4813", "MRX-4814"):
        investigator.reader.read_ticket(key)
        steps[key] = investigator.reader.last_step
    other.reader.read_ticket("MRX-4812")

    def reasons(ticket: str = "MRX-4812", step: int | None = None, target: str = "order-gateway-2", until: str = "12:00") -> list[str]:
        limit = Limit(ticket=ticket, step=steps.get(ticket, 0) if step is None else step, target=target, forbids=["restart_instance"], until=until, reason="journal replay")
        finding = Finding(incident="INC-5301", author=investigator.name, claim="order-gateway-2 leaks", evidence=[steps["MRX-4812"]], constraints=[limit])
        return plane.admission("Finding", finding.model_dump(mode="json"))

    assert reasons() == [] and reasons(target="order-gateway") == []
    assert reasons(step=other.reader.last_step) == [f"constraint MRX-4812/order-gateway-2: step {other.reader.last_step} is not a successful ticket read of yours that showed MRX-4812"]
    assert reasons(ticket="MRX-4813") == ["constraint MRX-4813/order-gateway-2: MRX-4813's issue type is Incident, not Change (planned work)"]
    assert reasons(ticket="MRX-4814") == ["constraint MRX-4814/order-gateway-2: MRX-4814 is Closed"]
    assert reasons(target="reference-db") == ["constraint MRX-4812/reference-db: reference-db is neither MRX-4812's component, order-gateway, nor one of its instances"]
    assert reasons(until="10:30") == ["constraint MRX-4812/order-gateway-2: its window ended at 10:30"]


def test_a_constraint_on_an_instance_also_forbids_restarting_its_service(plane: Plane) -> None:
    constraint = Constraint(target="order-gateway-2", forbids=["restart_instance"], reason="journal replay")
    plane.store.create("Constraint", "MRX-4812/order-gateway-2", constraint, "incidents", {"phase": "active"})
    blocked = declare(plane, Change(action="restart_service", target="order-gateway"))
    assert blocked.status["reasons"][-1] == "restart_service order-gateway is forbidden by MRX-4812/order-gateway-2: journal replay"
    assert not any("MRX-4812" in reason for reason in declare(plane, Change(action="restart_instance", target="order-gateway-1")).status.get("reasons", []))
