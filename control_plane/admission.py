"""Admission: the rules every finding and declaration must pass before it is stored, like Kubernetes' admission control.

Each rule is one check, registered with @rule in the order it runs; its docstring states the rule, so the panel lists the rules from the code.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from meridian.model import load_topology
from meridian.rules import CPU_LATENCY_THRESHOLD, MEMORY_LATENCY_THRESHOLD
from meridian.tools import ToolCall

from control_plane.objects import Change, Condition, Constraint, Declaration, Finding, Incident, Tickets
from control_plane.store import Store

Check = Callable[..., Iterator[str]]
RULES: list[tuple[tuple[type[BaseModel], ...], Check]] = []
PROPOSALS: dict[str, type[BaseModel]] = {"Finding": Finding, "Declaration": Declaration, "Tickets": Tickets}


def unhealthy(reading: dict[str, Any]) -> bool:
    """By the exchange's own thresholds, where an instance starts to slow the service."""
    return reading["status"] != "running" or reading["memory_pct"] > MEMORY_LATENCY_THRESHOLD or reading["cpu_pct"] > CPU_LATENCY_THRESHOLD


TICKET_READS = {"tickets.search_issues": "issues", "search_tickets": "tickets", "tickets.get_issue": None, "read_ticket": None}
CLOSED = ("Resolved", "Closed")


def tickets_in(call: ToolCall) -> list[dict[str, Any]]:
    """The tickets a successful ticket read showed, as it showed them."""
    if call.tool not in TICKET_READS or call.error is not None or not isinstance(call.result, dict):
        return []
    listed = TICKET_READS[call.tool]
    return call.result.get(listed, []) if listed else [call.result]


def rule(*applies_to: type[BaseModel]) -> Callable[[Check], Check]:
    """Register a check for the kinds of proposal it applies to."""

    def register(check: Check) -> Check:
        RULES.append((applies_to, check))
        return check

    return register


@dataclass(frozen=True)
class Catalog:
    """The service catalog: the components, instances and links that exist, and which components are critical."""

    components: frozenset[str]
    critical: frozenset[str]
    instances: dict[str, str]
    links: frozenset[str]

    @classmethod
    def load(cls, overrides: dict[str, Any] | None = None) -> Catalog:
        state = load_topology(overrides=overrides)
        return cls(
            components=frozenset(state.components),
            critical=frozenset(name for name, component in state.components.items() if component.critical),
            instances={instance.instance_id: name for name, component in state.components.items() for instance in component.instances},
            links=frozenset(f"{source}->{target}" for source, target in state.links),
        )

    def context(self, component: str) -> dict[str, list[str]]:
        """A component's instances and the links it's on: the names its incident's readers need."""
        return {
            "instances": sorted(instance for instance, owner in self.instances.items() if owner == component),
            "links": sorted(link for link in self.links if component in link.split("->")),
        }


class Admission:
    def __init__(
        self, store: Store, trace: list[ToolCall], callers: dict[int, str], catalog: Catalog, now: Callable[[], int], today: Callable[[str], int] | None = None
    ) -> None:
        """`today` gives a time of day ("12:00") on the exchange's date now as a tick."""
        self.store = store
        self.trace = trace
        self.callers = callers
        self.catalog = catalog
        self.now = now
        self.today = today

    def __call__(self, kind: str, spec: dict[str, Any]) -> list[str]:
        """The reasons to refuse a proposal; none means it is admitted."""
        model = PROPOSALS.get(kind)
        if model is None:
            return []
        proposal = model.model_validate(spec)
        return [reason for applies_to, check in RULES if model in applies_to for reason in check(self, proposal)]

    @rule(Declaration)
    def changes_cite_evidence(self, declaration: Declaration) -> Iterator[str]:
        """A declaration that changes something cites evidence."""
        if declaration.changes and not declaration.evidence:
            yield "a declaration that changes something needs evidence"

    @rule(Finding)
    def findings_cite_evidence(self, finding: Finding) -> Iterator[str]:
        """A finding cites evidence."""
        if not finding.evidence:
            yield "a finding needs evidence"

    @rule(Finding, Declaration)
    def cited_steps_succeeded(self, proposal: Finding | Declaration) -> Iterator[str]:
        """Every cited step is a tool call that was made and succeeded."""
        for step in proposal.evidence:
            call = self._call(step)
            if call is None:
                yield f"evidence step {step} is not a tool call that was made"
            elif call.error is not None:
                yield f"evidence step {step} failed: {call.error}"

    @rule(Declaration)
    def declarations_cite_admitted_findings(self, declaration: Declaration) -> Iterator[str]:
        """A declaration cites only steps that its incident's admitted findings cite."""
        cited = {
            step
            for record in self.store.list("Finding", phase="admitted")
            if record.spec["incident"] == declaration.incident
            for step in record.spec["evidence"]
        }
        for step in declaration.evidence:
            if 0 < step <= len(self.trace) and step not in cited:
                yield f"evidence step {step} is not cited by an admitted finding of {declaration.incident}"

    @rule(Finding)
    def findings_cite_their_own_calls(self, finding: Finding) -> Iterator[str]:
        """A finding cites only calls its author made."""
        for step in finding.evidence:
            if 0 < step <= len(self.trace) and self.callers.get(step) != finding.author:
                yield f"evidence step {step} is not a call {finding.author} made"

    @rule(Finding)
    def findings_cite_the_changes_they_name(self, finding: Finding) -> Iterator[str]:
        """A finding that names a change cites its author's call that showed it, so a rollback can rest on that step."""
        shown = {seen["change_id"] for seen in self._changes_seen(finding.evidence)}
        for step, call in enumerate(self.trace, start=1):
            if call.tool != "recent_changes" or call.error is not None or self.callers.get(step) != finding.author:
                continue
            for seen in call.result.get("changes", []):
                if seen["change_id"] in finding.claim and seen["change_id"] not in shown:
                    shown.add(seen["change_id"])
                    yield f"the claim names {seen['change_id']}: cite step {step}, the call that showed it"

    @rule(Finding)
    def constraints_come_from_planned_work(self, finding: Finding) -> Iterator[str]:
        """Each constraint a finding names rests on its author's read of a planned-work ticket (issue type Change) still
        open, protects that ticket's component or one of its instances, and has a window not over yet."""
        for limit in finding.constraints:
            ticket = self._ticket_shown(limit.step, limit.ticket) if self.callers.get(limit.step) == finding.author else None
            if ticket is None:
                yield f"constraint {limit.name()}: step {limit.step} is not a successful ticket read of yours that showed {limit.ticket}"
                continue
            if ticket["issue_type"] != "Change":
                yield f"constraint {limit.name()}: {limit.ticket}'s issue type is {ticket['issue_type']}, not Change (planned work)"
            if ticket["status"] in CLOSED:
                yield f"constraint {limit.name()}: {limit.ticket} is {ticket['status']}"
            if ticket["component"] is None or self.catalog.instances.get(limit.target, limit.target) != ticket["component"]:
                yield f"constraint {limit.name()}: {limit.target} is neither {limit.ticket}'s component, {ticket['component']}, nor one of its instances"
            if limit.until is not None and self.today is not None and self.today(limit.until) <= self.now():
                yield f"constraint {limit.name()}: its window ended at {limit.until}"

    @rule(Declaration)
    def targets_exist(self, declaration: Declaration) -> Iterator[str]:
        """Each target is in the catalog, or is a change the cited evidence shows."""
        for change in declaration.actions():
            if self.component_of(change, declaration.evidence) is None:
                yield f"{change.label()}: the target is neither in the catalog nor in a change the evidence shows"

    @rule(Declaration)
    def restarts_cite_the_instance_unhealthy(self, declaration: Declaration) -> Iterator[str]:
        """A restart cites a live read that shows its instance unhealthy: memory or CPU high enough to slow it, or not
        running. What an earlier shift remembers never stands in for one, nor does a read older than the reconciler's
        finding an earlier fix's conditions already holding."""
        held = self._held_before(declaration.incident)
        for change in declaration.changes:
            if change.action != "restart_instance" or change.target not in self.catalog.instances:
                continue
            shown = [(step, reading) for step in declaration.evidence if (reading := self._instance_reading(step, change.target))]
            sick = [step for step, reading in shown if unhealthy(reading)]
            if held and sick and max(sick) <= held[1]:
                yield (
                    f"{change.label()}: {held[0]} found its conditions already holding at step {held[1]}, after the cited reads "
                    f"that show {change.target} unhealthy; cite a newer read that shows it unhealthy, ask for one, or declare no changes"
                )
            elif not sick:
                seen = "; ".join(f"memory {reading['memory_pct']}%, CPU {reading['cpu_pct']}%, {reading['status']}" for _, reading in shown)
                yield (
                    f"{change.label()}: no cited live read shows {change.target} unhealthy (memory above {MEMORY_LATENCY_THRESHOLD:g}%, "
                    f"CPU above {CPU_LATENCY_THRESHOLD:g}% or not running); the cited reads show {seen or 'nothing of it'}"
                )

    @rule(Declaration)
    def kept_fixes_recur(self, declaration: Declaration) -> Iterator[str]:
        """A kept fix restarts one instance and cites a recall that showed a fix that held before on its component,
        recorded by code and still valid: the fault came back. Nobody's note stands in for that record."""
        if not declaration.keep:
            return
        restarts = [change for change in declaration.changes if change.action == "restart_instance"]
        if declaration.kind != "fix" or len(restarts) != 1:
            yield "keep: only a fix that restarts one instance can be kept, since the standing declaration restarts its component's instances"
            return
        component = self.catalog.instances.get(restarts[0].target)
        if not any(self._fixed_before(step, component) for step in declaration.evidence):
            yield (
                f"keep: no cited recall shows a fix that held before on {component}, recorded by code (source tool) and still "
                "valid; keep a fix only when memory shows the fault came back"
            )

    @rule(Declaration)
    def no_constraint_forbids(self, declaration: Declaration) -> Iterator[str]:
        """No constraint in force forbids a change, on its target or on the target's component; restarting a service
        restarts each of its instances."""
        for change, component in self._known_targets(declaration):
            for name, constraint in self._constraints_in_force():
                forbidden = change.action in constraint.forbids and constraint.target in (change.target, component)
                restarts = change.action == "restart_service" and "restart_instance" in constraint.forbids and self.catalog.instances.get(constraint.target) == component
                if forbidden or restarts:
                    yield f"{change.label()} is forbidden by {name}: {constraint.reason}"

    @rule(Declaration)
    def spares_critical_components(self, declaration: Declaration) -> Iterator[str]:
        """No change acts on a critical component: first-line agents can't change one, so its owners decide."""
        for change, component in self._known_targets(declaration):
            if component in self.catalog.critical:
                yield f"{change.label()}: {component} is critical and first-line agents can't change it; escalate, naming the change, for its owners to decide"

    @rule(Declaration)
    def conditions_show_alerts_cleared(self, declaration: Declaration) -> Iterator[str]:
        """A fix's conditions show each of its incident's alerts cleared: the metric that opened it, under its threshold."""
        incident = self.store.get("Incident", declaration.incident)
        if declaration.kind != "fix" or incident is None:
            return
        for symptom in Incident.model_validate(incident.spec).symptoms:
            if not any(condition.shows(symptom) for condition in declaration.holds.conditions):
                yield f"the conditions must show {symptom.describe()}, or tighter, for its alert to clear"

    @rule(Declaration)
    def conditions_name_real_things(self, declaration: Declaration) -> Iterator[str]:
        """Each condition names a link, instance or component that exists."""
        for condition in declaration.holds.conditions:
            if not self._exists(condition):
                yield f"{condition.describe()}: names something that doesn't exist"

    @rule(Tickets)
    def tickets_were_read_open(self, tickets: Tickets) -> Iterator[str]:
        """Each ticket tied to an incident is one a successful ticket read showed, and it was open."""
        seen = self._tickets_seen()
        for key in tickets.keys:
            if key not in seen:
                yield f"{key} is not a ticket any ticket read showed"
            elif seen[key] in CLOSED:
                yield f"{key} is {seen[key]}: tie only open tickets"

    def component_of(self, change: Change, evidence: list[int]) -> str | None:
        """The component a change acts on: from the catalog, or for a rollback from the changes the evidence showed."""
        if change.action == "rollback_change":
            return next((seen["component"] for seen in self._changes_seen(evidence) if seen["change_id"] == change.target), None)
        if change.action == "restart_instance":
            return self.catalog.instances.get(change.target)
        return change.target if change.target in self.catalog.components else None

    def _known_targets(self, declaration: Declaration) -> Iterator[tuple[Change, str]]:
        for change in declaration.actions():
            component = self.component_of(change, declaration.evidence)
            if component is not None:
                yield change, component

    def _held_before(self, incident: str) -> tuple[str, int] | None:
        """The incident's last declaration the reconciler stalled because its conditions already held before any change, and the step of its last read then."""
        held = [(record.name, max(record.status["held_before"])) for record in self.store.list("Declaration") if record.spec["incident"] == incident and record.status.get("held_before")]
        return max(held, key=lambda item: item[1]) if held else None

    def _constraints_in_force(self) -> Iterator[tuple[str, Constraint]]:
        for record in self.store.list("Constraint", phase="active"):
            constraint = Constraint.model_validate(record.spec)
            if constraint.until_tick is None or self.now() < constraint.until_tick:
                yield record.name, constraint

    def _call(self, step: int) -> ToolCall | None:
        """The call at a cited step, if one was made."""
        return self.trace[step - 1] if 0 < step <= len(self.trace) else None

    def _succeeded(self, step: int, tool: str) -> ToolCall | None:
        """The call at a cited step, if it was a successful call to `tool`."""
        call = self._call(step)
        return call if call is not None and call.tool == tool and call.error is None else None

    def _changes_seen(self, evidence: list[int]) -> list[dict[str, Any]]:
        return [seen for step in evidence if (call := self._succeeded(step, "recent_changes")) for seen in call.result.get("changes", [])]

    def _instance_reading(self, step: int, instance: str) -> dict[str, Any] | None:
        """An instance's latest reading in a cited per-instance metrics read."""
        call = self._succeeded(step, "read_metrics")
        return call.result["readings"][-1].get("instances", {}).get(instance) if call else None

    def _fixed_before(self, step: int, component: str | None) -> bool:
        """Whether a cited recall showed a record of a fix that held on the component, written by code and still valid."""
        call = self._succeeded(step, "recall")
        return call is not None and any(
            memory["kind"] == "incident_summary" and memory["subject"] == component and memory["source"].startswith("tool:") and not memory["valid"].startswith(("stale", "expired"))
            for memory in call.result.get("memories", [])
        )

    def _ticket_shown(self, step: int, key: str) -> dict[str, Any] | None:
        """The ticket a successful ticket read at `step` showed, as it showed it."""
        call = self._call(step)
        return next((ticket for ticket in tickets_in(call) if ticket.get("key") == key), None) if call else None

    def _tickets_seen(self) -> dict[str, str]:
        """Each ticket a successful read showed, with its status at the latest read."""
        seen: dict[str, str] = {}
        for call in self.trace:
            for ticket in tickets_in(call):
                seen[ticket["key"]] = ticket.get("status", "")
        return seen

    def _exists(self, condition: Condition) -> bool:
        if condition.link is not None:
            return condition.link in self.catalog.links
        if condition.instance is not None:
            return condition.instance in self.catalog.instances
        return condition.component in self.catalog.components
