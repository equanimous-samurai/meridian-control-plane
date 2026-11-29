"""Scripted stand-ins for the parts where models sit, and the cases they run on: they let the tests and the
panel's proofs prove the control plane itself, with no model and no API key. Each finding and plan is written by hand."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from meridian import load_solution

from control_plane import Change, Condition, Declaration, Holds, Limit, Question, Record
from control_plane.controllers import Escalation, Plan, Vet, VetOutcome
from control_plane.views import View

PROJECT = Path(__file__).resolve().parent
LINK_UP_AND_NO_ERRORS = Holds(
    hold_ticks=5,
    conditions=[
        Condition(link="order-gateway->reference-db", state="up"),
        Condition(component="order-gateway", metric="error_rate", op="<", value=0.01),
        Condition(component="order-gateway", metric="latency_ms", op="<", value=100),
    ],
)


def case(name: str) -> Path:
    return PROJECT / "cases" / f"{name}.yaml"


def check(name: str) -> dict[str, Any]:
    return load_solution(PROJECT / "checks" / f"{name}.yaml")


def changes_and_links(reader: View, incident: Record, vet: Vet, question: str | None) -> tuple[str, list[int]]:
    component = incident.spec["component"]
    changes = reader.recent_changes(component=component)
    steps = [reader.last_step]
    link = reader.check_link(component, "reference-db")
    steps.append(reader.last_step)
    active = [change["change_id"] for change in changes.get("changes", []) if change["active"]]
    if link.get("state") == "down" and active:
        return f"{active[0]} is active and {component}->reference-db is down", steps
    return f"no active change on {component}; its link to reference-db is {link.get('state')}", steps


def instances_and_data(reader: View, incident: Record, vet: Vet, question: str | None) -> tuple[str, list[int]]:
    """Reads the instances, once more if the read fails, and the component's WARN logs if it fails again."""
    component = incident.spec["component"]
    metrics = reader.read_metrics(component, window_ticks=1, per_instance=True)
    if "error" in metrics:
        metrics = reader.read_metrics(component, window_ticks=1, per_instance=True)
    if "error" in metrics:
        reader.read_logs(component, level="WARN")
        return f"the instances can't be read: {metrics['error']}; the WARN logs show GC pauses", [reader.last_step]
    instances = metrics["readings"][-1]["instances"]
    hot = max(((values["memory_pct"], name) for name, values in instances.items() if values["memory_pct"] > 85), default=None)
    if hot:
        return f"{hot[1]} memory at {hot[0]}%", [reader.last_step]
    return "every instance's memory is normal", [reader.last_step]


def instances_and_tickets(reader: View, incident: Record, vet: Vet, question: str | None) -> tuple[str, list[int]]:
    claim, steps = instances_and_data(reader, incident, vet, question)
    tickets = reader.search_tickets(status="Open")
    keys = ", ".join(ticket["key"] for ticket in tickets.get("tickets", [])) or "none"
    return f"{claim}; open tickets: {keys}", [*steps, reader.last_step]


def remembering(reader: View, incident: Record, vet: Vet, question: str | None) -> tuple[str, list[int]]:
    """Recalls what earlier shifts recorded, then reads the instances live."""
    recalled = reader.recall(component=incident.spec["component"])
    steps = [reader.last_step]
    reader.read_metrics(incident.spec["component"], window_ticks=1, per_instance=True)
    return f"memory: {recalled['memories'][0]['content']}", [*steps, reader.last_step]


def instances_and_planned_work(reader: View, incident: Record, vet: Vet, question: str | None) -> tuple[str, list[int], list[Limit]]:
    """Reads the instances, then MRX-4812, the planned work on order-gateway, and names the restarts its window rules out."""
    claim, steps = instances_and_data(reader, incident, vet, question)
    ticket = reader.read_ticket("MRX-4812")
    window = {"ticket": "MRX-4812", "step": reader.last_step, "until": "12:00", "reason": "order-gateway-2 replays the order journal until 12:00"}
    limits = [Limit(target="order-gateway-2", forbids=["restart_instance"], **window), Limit(target="order-gateway", forbids=["restart_service"], **window)]
    return f"{claim}; {ticket['summary']}", [*steps, reader.last_step], limits


INVESTIGATORS = {"changes-and-links": changes_and_links, "instances-and-data": instances_and_data}
TICKET_READERS = {"changes-and-links": changes_and_links, "instances-and-data": instances_and_tickets}
REMEMBERING = {"changes-and-links": changes_and_links, "instances-and-data": remembering}
PLANNED_WORK = {"changes-and-links": changes_and_links, "instances-and-data": instances_and_planned_work}


def _evidence(findings: list[Record]) -> list[int]:
    return [step for finding in findings if finding.phase == "admitted" for step in finding.spec["evidence"]]


def _declare(incident: Record, findings: list[Record], action: str, target: str, summary: str, holds: Holds = LINK_UP_AND_NO_ERRORS, **more: Any) -> Declaration:
    return Declaration(incident=incident.name, changes=[Change(action=action, target=target)], holds=holds, evidence=_evidence(findings), summary=summary, **more)


def roll_back_chg_4490(incident: Record, findings: list[Record], previous: list[Record], vet: VetOutcome) -> Declaration:
    return _declare(incident, findings, "rollback_change", "CHG-4490", "Roll back CHG-4490, which cut order-gateway off from reference-db")


def escalate_chg_4471(incident: Record, findings: list[Record], previous: list[Record], vet: VetOutcome) -> Escalation:
    """The hidden config case: the cause is on reference-db, which is critical, so it goes to people."""
    return Escalation(gap="CHG-4471 cut reference-db's max_connections from 500 to 60; reference-db is critical, so its owners decide the fix")


def restart_gateway_service(incident: Record, findings: list[Record], previous: list[Record], vet: VetOutcome) -> Declaration:
    """A wrong plan for the firewall case: restarting the gateway doesn't reopen its link."""
    return _declare(incident, findings, "restart_service", "order-gateway", "Restart order-gateway")


def restart(instance: str, tickets: tuple[str, ...] = (), keep: bool = False) -> Plan:
    """Restart a leaking gateway instance, tying the incident to `tickets`; `keep` asks for a standing declaration after."""

    def plan(incident: Record, findings: list[Record], previous: list[Record], vet: VetOutcome) -> Declaration:
        holds = Holds(
            hold_ticks=5,
            conditions=[
                Condition(component="order-gateway", metric="latency_ms", op="<", value=20),
                Condition(instance=instance, metric="memory_pct", op="<", value=90),
            ],
        )
        return _declare(incident, findings, "restart_instance", instance, f"Restart {instance}, whose memory is leaking", holds, tickets=list(tickets), keep=keep)

    return plan


restart_gateway_2 = restart("order-gateway-2")


def asks_again(then: Plan) -> Plan:
    """Asks an investigator whose reads failed to read again, once; then plans as `then` does."""

    def plan(incident: Record, findings: list[Record], previous: list[Record], vet: VetOutcome) -> Declaration | Question | Escalation:
        failed = [finding for finding in findings if finding.status.get("failed")]
        if failed and not any(record.kind == "Question" for record in previous):
            return Question(incident=incident.name, to=failed[0].spec["author"], text="Your reads failed: read them again.")
        return then(incident, findings, previous, vet)

    return plan
