"""The parts: each watches the store, does one job and writes the next object or status; no part calls another.

Investigators and the planner take any function of the right shape; the model ones are in investigators.py and planner.py.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from pydantic import BaseModel, Field

from meridian.memory import MemoryRecord
from meridian.rules import CPU_LATENCY_THRESHOLD, MEMORY_LATENCY_THRESHOLD
from meridian.signals import ERROR_ALERT_RATE, LATENCY_ALERT_MS, MEMORY_ALERT_PCT, QUEUE_ALERT_DEPTH

from control_plane.admission import Catalog
from control_plane.mcp_gateway import REFUSED
from control_plane.objects import Approval, Change, Condition, Constraint, Declaration, Finding, Holds, Incident, Limit, Question, Text, Tickets
from control_plane.store import Record, Store
from control_plane.views import View


class Escalation(BaseModel):
    """Hand the incident to people, with the gap: what's missing, or out of reach."""

    gap: Text = Field(min_length=1, description="What stands in the way of a fix, with ids quoted exactly.")
    tickets: list[str] = Field(default_factory=list)


Vet = Callable[[str, list[int], list[Limit]], list[str]]
Outcome = Declaration | Question | Escalation
VetOutcome = Callable[[Outcome], list[str]]
Investigate = Callable[[View, Record, Vet, str | None], tuple[str, list[int]] | tuple[str, list[int], list[Limit]]]  # a claim, its evidence, and any constraints found
Plan = Callable[[Record, list[Record], list[Record], VetOutcome], Outcome]

IN_PROGRESS = ("admitted", "approved", "needs_approval")
DONE = ("completed", "already_applied")
OPS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge, "==": operator.eq}
QUESTIONS = 1
ATTEMPTS = 3
STANDING_TICKS = 24 * 60  # A day.


def records_for(store: Store, kind: str, incident: str) -> list[Record]:
    return [record for record in store.list(kind) if record.spec["incident"] == incident]


def declarations_for(store: Store, incident: str, kind: str = "fix") -> list[Record]:
    return [record for record in records_for(store, "Declaration", incident) if record.spec["kind"] == kind]


def unwritten(store: Store, findings: list[Record]) -> list[Limit]:
    """The constraints admitted findings name that the store doesn't hold yet."""
    limits = [Limit.model_validate(limit) for finding in findings if finding.phase == "admitted" for limit in finding.spec.get("constraints", [])]
    return [limit for limit in limits if store.get("Constraint", limit.name()) is None]


def reasons_of(record: Record) -> str:
    """Why a proposal failed: admission's or the approver's reasons, or the reconciler's gap."""
    return "; ".join(record.status.get("reasons") or record.status.get("gap") or [])


def valid_approval(store: Store, declaration: str, now: int) -> Record | None:
    approvals = [record for record in store.list("Approval", phase="valid") if record.spec["declaration"] == declaration and record.spec["valid_until_tick"] >= now]
    return approvals[-1] if approvals else None


CLEARS = {
    "latency_high": ("latency_ms", LATENCY_ALERT_MS),
    "error_rate_high": ("error_rate", ERROR_ALERT_RATE),
    "queue_backlog": ("queue_depth", QUEUE_ALERT_DEPTH),
    "memory_pressure": ("memory_pct", MEMORY_ALERT_PCT),
}


def symptoms(alerts: list[dict[str, Any]]) -> list[Condition]:
    """What must hold for each alert to clear: the metric that opened it, back under the exchange's threshold."""
    found: list[Condition] = []
    for alert in alerts:
        if alert["rule"] in CLEARS:
            metric, threshold = CLEARS[alert["rule"]]
            subject = {"instance": alert["instance"]} if alert.get("instance") else {"component": alert["component"]}
            condition = Condition(**subject, metric=metric, op="<", value=threshold)
            if condition not in found:
                found.append(condition)
    return found


def standing(incident: Record, fix: Record) -> Declaration:
    """A day of restarting any of the component's instances that turns unhealthy, before it slows the service: a fault that came back can return on any."""
    spec = Declaration.model_validate(fix.spec)
    restart = next(change for change in spec.changes if change.action == "restart_instance")
    instances = incident.spec["instances"]
    limits = (("memory_pct", MEMORY_LATENCY_THRESHOLD), ("cpu_pct", CPU_LATENCY_THRESHOLD))
    healthy = [Condition(instance=instance, metric=metric, op="<=", value=value) for instance in instances for metric, value in limits]
    return Declaration(
        incident=spec.incident,
        kind="standing",
        remedies=[Change(action="restart_instance", target=instance) for instance in instances],
        holds=Holds(hold_ticks=1, conditions=healthy),
        valid_until_tick=fix.status["held_since"] + STANDING_TICKS,
        evidence=spec.evidence,
        summary=f"Restart any of {', '.join(instances)} that turns unhealthy, as {fix.name} restarted {restart.target}: memory shows the fault came back",
    )


def apply_change(call: Callable[..., dict[str, Any]], catalog: Catalog, change: Change, key: str, ref: str | None) -> dict[str, Any]:
    """Make one change through the deployments server; `call` is a part's gateway call to one of its tools."""
    if change.action == "rollback_change":
        return call("rollback_deployment", deployment_id=change.target, idempotency_key=key, confirmation_ref=ref)
    instance = change.target if change.action == "restart_instance" else None
    return call("restart_workload", service=catalog.instances.get(change.target, change.target), instance=instance, idempotency_key=key, confirmation_ref=ref)


def intent_key(declaration: str, change: Change) -> str:
    """Derived from the intent, so a retry after a crash or a lost reply sends the same key."""
    return f"{declaration}/{change.action}/{change.target}"


@dataclass
class Observation:
    holds: bool = True
    tick: int = 0
    steps: list[int] = field(default_factory=list)
    values: dict[str, Any] = field(default_factory=dict)
    failing: list[str] = field(default_factory=list)
    failed: list[Condition] = field(default_factory=list)  # read, and not holding
    unreadable: list[str] = field(default_factory=list)


def observe(reader: View, catalog: Catalog, conditions: list[Condition], now: Callable[[], int]) -> Observation:
    """Read each condition's subject once and compare. Every read is a tool call, so it moves simulated time."""
    observation = Observation()
    readings: dict[tuple[str, bool], dict[str, Any]] = {}
    for condition in conditions:
        if condition.link is not None:
            source, _, target = condition.link.partition("->")
            result = reader.check_link(source, target)
            observation.steps.append(reader.last_step)
            actual = result.get("state")
            holds = actual == condition.state
        else:
            component = condition.component or catalog.instances[condition.instance]
            key = (component, condition.instance is not None)
            if key not in readings:
                readings[key] = reader.read_metrics(component, window_ticks=1, per_instance=key[1])
                observation.steps.append(reader.last_step)
            result = readings[key]
            actual = _value(result, condition)
            holds = actual is not None and OPS[condition.op](actual, condition.value)
        if "error" in result:
            observation.unreadable.append(f"{condition.describe()}: {result['error']}")
        observation.values[condition.describe()] = actual
        if not holds:
            observation.holds = False
            observation.failing.append(f"{condition.describe()} (read {actual})")
            if actual is not None:
                observation.failed.append(condition)
    observation.tick = now()
    return observation


def _value(result: dict[str, Any], condition: Condition) -> Any:
    if "error" in result:
        return None
    reading = result["readings"][-1]
    if condition.instance is not None:
        return reading["instances"][condition.instance][condition.metric]
    return reading[condition.metric]


class Incidents:
    """Opens incidents, puts the constraints findings name in force, resolves incidents whose fix converged, and has the
    team's memory record held fixes and standing declarations for later shifts. `today` turns a time of day into a tick."""

    name = "incidents"

    def __init__(
        self, store: Store, reader: View, catalog: Catalog, remember: Callable[[Record, Record], str] | None = None, today: Callable[[str], int] | None = None
    ) -> None:
        self.store = store
        self.reader = reader
        self.catalog = catalog
        self.remember = remember
        self.today = today

    def open_from_brief(self, brief: dict[str, Any]) -> None:
        if brief["alert_id"] is None or self.store.get("Incident", brief["incident_id"]) is not None:  # Nothing paged, or already open.
            return
        alert = self.reader.read_alert(brief["alert_id"])
        same_component = self.reader.list_alerts(component=alert["component"], limit=200)["alerts"]
        alerts = [item["alert_id"] for item in same_component if item["rule"] == alert["rule"]]
        incident = Incident(
            component=alert["component"],
            summary=brief["summary"],
            alerts=alerts,
            symptoms=symptoms([alert, *same_component]),
            **self.catalog.context(alert["component"]),
        )
        self.store.create("Incident", brief["incident_id"], incident, self.name, {"phase": "open"})

    def run_once(self) -> bool:
        for limit in unwritten(self.store, self.store.list("Finding")):
            until = self.today(limit.until) if limit.until and self.today else None
            constraint = Constraint(target=limit.target, forbids=limit.forbids, reason=limit.reason, until_tick=until)
            self.store.create("Constraint", limit.name(), constraint, self.name, {"phase": "active"})
            return True
        for incident in self.store.list("Incident", phase="open"):
            resolved_by = next((record for record in declarations_for(self.store, incident.name) if record.phase == "converged"), None)
            if resolved_by is not None:
                self.store.update(incident, self.name, phase="resolved", resolved_by=resolved_by.name, evidence=resolved_by.status.get("evidence", []))
                return True
        for incident in self._unremembered("Incident", "resolved"):
            declaration = self.store.get("Declaration", incident.status["resolved_by"])
            self.store.update(incident, self.name, remembered=self.remember(incident, declaration))
            return True
        for declaration in self._unremembered("Declaration", "active"):
            incident = self.store.get("Incident", declaration.spec["incident"])
            self.store.update(declaration, self.name, remembered=self.remember(incident, declaration))
            return True
        for declaration in self.store.list("Declaration", phase="active"):
            name = f"{declaration.name}/escalation"
            if declaration.status.get("escalated") and self.store.get("Incident", name) is None:
                spec = Declaration.model_validate(declaration.spec)
                component = self.catalog.instances[spec.remedies[0].target]
                incident = Incident(component=component, summary=declaration.status["escalation"], source=declaration.name, **self.catalog.context(component))
                self.store.create("Incident", name, incident, self.name, {"phase": "open"})
                return True
        return False

    def pending(self) -> bool:
        return bool(self._unremembered("Incident", "resolved") or self._unremembered("Declaration", "active") or unwritten(self.store, self.store.list("Finding")))

    def _unremembered(self, kind: str, phase: str) -> list[Record]:
        if self.remember is None:
            return []
        return [record for record in self.store.list(kind, phase=phase) if "remembered" not in record.status]


class Investigator:
    """Writes a finding per open incident and one per question put to it; `investigate` may vet a draft first, which stores nothing."""

    def __init__(self, name: str, store: Store, reader: View, investigate: Investigate) -> None:
        self.name = name
        self.store = store
        self.reader = reader
        self.investigate = investigate

    def run_once(self) -> bool:
        for incident in self.store.list("Incident", phase="open"):
            finding = f"{incident.name}/{self.name}"
            if self.store.get("Finding", finding) is None:
                self._find(finding, incident)
                return True
        for question in self.store.list("Question", phase="open"):
            incident = self.store.get("Incident", question.spec["incident"])
            if question.spec["to"] != self.name or incident.phase != "open":
                continue
            finding = f"{question.name}/{self.name}"
            if self.store.get("Finding", finding) is None:
                self._find(finding, incident, question.spec["text"])
            self.store.update(question, self.name, phase="answered", finding=finding)
            return True
        return False

    def _find(self, name: str, incident: Record, question: str | None = None) -> None:
        """Store the finding with the calls that failed: code records them, whatever the claim says."""
        since = self.reader.latest()
        claim, evidence, *found = self.investigate(self.reader, incident, partial(self._vet, incident.name), question)
        failed = self.reader.failures(since)
        self.store.create("Finding", name, self._draft(incident.name, claim, evidence, *found), self.name, {"phase": "admitted", **({"failed": failed} if failed else {})})

    def _draft(self, incident: str, claim: str, evidence: list[int], constraints: list[Limit] = ()) -> Finding:
        return Finding(incident=incident, author=self.name, claim=claim, evidence=evidence, constraints=list(constraints))

    def _vet(self, incident: str, claim: str, evidence: list[int], constraints: list[Limit] = ()) -> list[str]:
        return self.store.admit("Finding", self._draft(incident, claim, evidence, constraints).model_dump(mode="json"))


class Planner:
    """Declares a fix, asks a follow-up or escalates, once all investigators reported and after each failed declaration or
    answered question; past `questions` follow-ups or `attempts` failed declarations, code escalates. Also declares a kept
    fix's standing declaration, and again those the team's memory holds in force (`restore`) for this store's on-call to approve."""

    name = "planner"

    def __init__(
        self,
        store: Store,
        plan: Plan,
        investigators: list[str],
        attempts: int = ATTEMPTS,
        questions: int = QUESTIONS,
        restore: Callable[[], list[tuple[MemoryRecord, Declaration]]] | None = None,
    ) -> None:
        self.store = store
        self.plan = plan
        self.investigators = investigators
        self.attempts = attempts
        self.questions = questions
        self.restore = restore or list

    def run_once(self) -> bool:
        for record, declaration in self._unrestored():
            self.store.create("Declaration", record.source_ref, declaration, self.name, {"phase": "admitted", "remembered": record.memory_id})
            return True
        for fix in self._unkept():
            incident = self.store.get("Incident", fix.spec["incident"])
            self.store.create("Declaration", f"{incident.name}/standing", standing(incident, fix), self.name, {"phase": "admitted"})
            return True
        for incident in self.store.list("Incident", phase="open"):
            fixes = declarations_for(self.store, incident.name)
            if any(record.phase in (*IN_PROGRESS, "converged") for record in fixes):
                continue
            findings = records_for(self.store, "Finding", incident.name)
            if not {f"{incident.name}/{name}" for name in self.investigators} <= {record.name for record in findings} or unwritten(self.store, findings):
                continue
            questions = records_for(self.store, "Question", incident.name)
            if any(record.phase == "open" for record in questions):
                continue
            if len(fixes) >= self.attempts:
                failed = " ".join(f"{record.name} {record.phase}: {reasons_of(record)}." for record in fixes)
                self.store.update(incident, self.name, phase="escalated", gap=f"{len(fixes)} declarations failed. {failed}")
                return True
            outcome = self.plan(incident, findings, [*fixes, *questions], partial(self._vet, incident.name))
            incident = self._tie(incident, outcome.tickets)
            if isinstance(outcome, Declaration):
                self.store.create("Declaration", f"{incident.name}/{len(fixes) + 1}", outcome, self.name, {"phase": "admitted"})
            elif isinstance(outcome, Question) and outcome.to in self.investigators and len(questions) < self.questions:
                self.store.create("Question", f"{incident.name}/question-{len(questions) + 1}", outcome, self.name, {"phase": "open"})
            else:
                gap = outcome.gap if isinstance(outcome, Escalation) else f"Still unknown: {outcome.text}"
                self.store.update(incident, self.name, phase="escalated", gap=gap)
            return True
        return False

    def pending(self) -> bool:
        return bool(self._unkept() or self._unrestored())

    def _unrestored(self) -> list[tuple[MemoryRecord, Declaration]]:
        return [(record, declaration) for record, declaration in self.restore() if self.store.get("Declaration", record.source_ref) is None]

    def _unkept(self) -> list[Record]:
        """Kept fixes that converged, with no standing declaration yet."""
        fixes = [self.store.get("Declaration", incident.status["resolved_by"]) for incident in self.store.list("Incident", phase="resolved")]
        return [fix for fix in fixes if fix.spec.get("keep") and self.store.get("Declaration", f"{fix.spec['incident']}/standing") is None]

    def _vet(self, incident: str, outcome: Outcome) -> list[str]:
        reasons = self.store.admit("Declaration", outcome.model_dump(mode="json")) if isinstance(outcome, Declaration) else []
        return reasons + self.store.admit("Tickets", Tickets(incident=incident, keys=outcome.tickets).model_dump())

    def _tie(self, incident: Record, keys: list[str]) -> Record:
        """Tie the incident to the tickets the planner named that admission lets through; the first answer ties it even to none."""
        tied, refused = [], []
        for key in dict.fromkeys(keys):
            reasons = self.store.admit("Tickets", {"incident": incident.name, "keys": [key]})
            refused += reasons
            if not reasons:
                tied.append(key)
        if incident.status.get("tickets") == tied and not refused:
            return incident
        return self.store.update(incident, self.name, tickets=tied, **({"tickets_refused": refused} if refused else {}))


class OnCall:
    """Stands in for the on-call engineer: one decision per declaration, asked of the scenario's simulated approver."""

    name = "on-call"

    def __init__(self, store: Store, approver: View, now: Callable[[], int], ttl_ticks: int = 60) -> None:
        self.store = store
        self.approver = approver
        self.now = now
        self.ttl_ticks = ttl_ticks

    def run_once(self) -> bool:
        for declaration in self.store.list("Declaration", phase=("admitted", "needs_approval")):
            spec = Declaration.model_validate(declaration.spec)
            approved = "approved" if spec.kind == "fix" else "active"
            if not spec.actions() or valid_approval(self.store, declaration.name, self.now()) is not None:
                self.store.update(declaration, self.name, phase=approved)
                return True
            refs = {}
            for change in spec.actions():
                answer = self.approver.request_approval(change.action, change.target, reason=spec.summary or declaration.name, approver_role=self.name)
                if answer.get("status") != "approved":
                    self.store.update(declaration, self.name, phase="denied", reasons=[f"{change.label()} was denied"])
                    return True
                refs[change.label()] = answer["approval_ref"]
            until = spec.valid_until_tick if spec.kind == "standing" else self.now() + self.ttl_ticks
            count = len([record for record in self.store.list("Approval") if record.spec["declaration"] == declaration.name])
            approval = Approval(declaration=declaration.name, role=self.name, refs=refs, valid_until_tick=until)
            self.store.create("Approval", f"{declaration.name}/approval-{count + 1}", approval, self.name, {"phase": "valid"})
            self.store.update(declaration, self.name, phase=approved)
            return True
        return False


class Reconciler:
    """The only part that changes the exchange: it acts on the difference between declared and actual state through
    `deploy`, the deployments server's tools behind the MCP gateway. Before acting it checks again
    that the conditions don't already hold and that no constraint in force `forbids` the change. A hold counts only the
    ticks this reconciler watched, so one under way before a crash starts over."""

    name = "reconciler"

    def __init__(
        self,
        store: Store,
        reader: View,
        deploy: Callable[..., dict[str, Any]],
        catalog: Catalog,
        now: Callable[[], int],
        stall_ticks: int = 30,
        forbids: Callable[[Declaration], Iterable[str]] | None = None,
    ) -> None:
        self.store = store
        self.reader = reader
        self.deploy = deploy
        self.catalog = catalog
        self.now = now
        self.stall_ticks = stall_ticks
        self.forbids = forbids or (lambda declaration: [])
        self.watching: set[str] = set()  # the declarations whose hold this reconciler has seen

    def run_once(self) -> bool:
        worked = False
        for declaration in self.store.list("Declaration", phase=("approved", "active")):
            spec = Declaration.model_validate(declaration.spec)
            step = self._fix if spec.kind == "fix" else self._standing
            worked = step(declaration, spec) or worked
        return worked

    @staticmethod
    def _refusal(change: Change, result: dict[str, Any]) -> str | None:
        """Why an action was refused, so it won't be tried again; a lost reply isn't a refusal: it's checked next round."""
        if result.get("status") in ("rejected", "conflict"):
            return f"{change.label()}: {result.get('detail')}"
        if result.get("error") in REFUSED:
            return f"{change.label()}: {result.get('message')}"
        return None

    def _in_effect(self, declaration: str, change: Change) -> bool:
        if change.action == "rollback_change":
            changes = self.reader.recent_changes(limit=50).get("changes", [])
            return any(seen["change_id"] == change.target and not seen["active"] for seen in changes)
        return self.reader.action_status(intent_key(declaration, change)).get("status") in DONE

    def _fix(self, declaration: Record, spec: Declaration) -> bool:
        pending = [change for change in spec.changes if not self._in_effect(declaration.name, change)]
        if pending:
            approval = valid_approval(self.store, declaration.name, self.now())
            if approval is None:
                self.store.update(declaration, self.name, phase="needs_approval")
                return True
            if "acting" not in declaration.status:
                before = observe(self.reader, self.catalog, spec.holds.conditions, self.now)
                if before.unreadable:  # A change whose result can't be checked isn't made.
                    self.store.update(declaration, self.name, phase="stalled", gap=[f"can't check before acting: {reason}" for reason in before.unreadable])
                    return True
                if before.holds:  # Nothing to fix now: the planner decides again.
                    held = ", ".join(f"{condition} read {value}" for condition, value in before.values.items())
                    self.store.update(declaration, self.name, phase="stalled", gap=[f"its conditions already held before any change, so nothing was changed: {held}"], held_before=before.steps)
                    return True
            if forbidden := list(self.forbids(spec.model_copy(update={"changes": pending[:1]}))):
                self.store.update(declaration, self.name, phase="stalled", gap=forbidden)
                return True
            change, key = pending[0], intent_key(declaration.name, pending[0])
            declaration = self.store.update(declaration, self.name, acting=change.label(), key=key)
            self._apply(declaration, change, key, approval)
            return True
        observation = observe(self.reader, self.catalog, spec.holds.conditions, self.now)
        status = declaration.status
        if observation.holds:
            watched = declaration.name in self.watching
            self.watching.add(declaration.name)
            since = status["held_since"] if watched and status.get("held_since") is not None else observation.tick  # unwatched ticks don't count
            if observation.tick - since >= spec.holds.hold_ticks:
                self.store.update(declaration, self.name, phase="converged", held_since=since, evidence=observation.steps, readings=observation.values)
                return True
            if status.get("held_since") != since:
                self.store.update(declaration, self.name, held_since=since)
                return True
            return False
        applied_at = status.get("applied_at", observation.tick)
        if observation.tick - applied_at >= self.stall_ticks:
            self.store.update(declaration, self.name, phase="stalled", gap=observation.failing)
            return True
        if "applied_at" not in status or status.get("held_since") is not None:
            self.store.update(declaration, self.name, applied_at=applied_at, held_since=None)
            return True
        return False

    def _standing(self, declaration: Record, spec: Declaration) -> bool:
        now = self.now()
        if now > spec.valid_until_tick:
            self.store.update(declaration, self.name, phase="expired")
            return True
        approval = valid_approval(self.store, declaration.name, now)
        if approval is None:
            self.store.update(declaration, self.name, phase="needs_approval")
            return True
        remedies = declaration.status.get("remedies", [])
        if remedies and not remedies[-1]["confirmed"]:
            last = remedies[-1]
            if self.reader.action_status(last["key"]).get("status") in DONE:
                self.store.update(declaration, self.name, remedies=[*remedies[:-1], {**last, "confirmed": True}])
            else:
                self._apply(declaration, Change.model_validate(last["change"]), last["key"], approval)
            return True
        recent = [remedy for remedy in remedies if now - remedy["tick"] <= spec.window_ticks]
        if len(recent) >= spec.max_remedies and not declaration.status.get("escalated"):
            restarted = ", ".join(dict.fromkeys(Change.model_validate(remedy["change"]).label() for remedy in recent))
            escalation = f"{restarted} ran {len(recent)} times in {spec.window_ticks} ticks: a patch, not a fix"
            self.store.update(declaration, self.name, escalated=True, escalation=escalation)
            return True
        observation = observe(self.reader, self.catalog, spec.holds.conditions, self.now)
        failed = {condition.instance for condition in observation.failed}
        change = next((remedy for remedy in spec.remedies if remedy.target in failed), None)
        if change is None:  # Holding, or failing only for want of a reading: no restart on missing evidence.
            return False
        if forbidden := list(self.forbids(spec.model_copy(update={"remedies": [change]}))):
            self.store.update(declaration, self.name, phase="stalled", gap=forbidden)
            return True
        key = f"{declaration.name}/remedy-{len(remedies) + 1}"
        remedy = {"key": key, "tick": observation.tick, "change": change.model_dump(), "confirmed": False, "because": observation.failing}
        declaration = self.store.update(declaration, self.name, remedies=[*remedies, remedy])
        self._apply(declaration, change, key, approval)
        return True

    def _apply(self, declaration: Record, change: Change, key: str, approval: Record) -> None:
        """Make one change with its approval's ref; a refusal stalls the declaration."""
        refusal = self._refusal(change, apply_change(self.deploy, self.catalog, change, key, approval.spec["refs"].get(change.label())))
        if refusal is not None:
            self.store.update(declaration, self.name, phase="stalled", gap=[refusal])


@dataclass(frozen=True)
class TicketWrite:
    """One change to a ticket, with the read that shows whether it's already there."""

    name: str
    tool: str
    args: dict[str, Any]
    check: tuple[str, dict[str, Any]]
    found: Callable[[dict[str, Any]], dict[str, Any] | None]


def first_in(listed: str, match: Callable[[dict[str, Any]], bool]) -> Callable[[dict[str, Any]], dict[str, Any] | None]:
    """A TicketWrite's `found`: the first of a read's `listed` items that matches."""
    return lambda shown: next((item for item in shown.get(listed, []) if match(item)), None)


class TicketWriter:
    """Ties each incident to the tickets the planner named, through the tickets server, and reports the outcome there.
    Each write is checked on the ticket first, so a crash repeats none; one refused for lack of scope is final."""

    name = "tickets"

    def __init__(self, store: Store, call: Callable[..., dict[str, Any]]) -> None:
        self.store = store
        self.call = call

    def run_once(self) -> bool:
        for incident in self.store.list("Incident"):
            write = next(self._pending(incident), None)
            if write is not None:
                self._write(incident, write)
                return True
        return False

    def pending(self) -> bool:
        return any(next(self._pending(incident), None) for incident in self.store.list("Incident"))

    def _pending(self, incident: Record) -> Iterator[TicketWrite]:
        status = incident.status
        if "tickets" not in status:  # Not tied yet: the planner hasn't answered.
            return
        named = status["tickets"]
        ours = [key for key in named if key.startswith("MRX-")] or ([status["ticket"]] if status.get("ticket") else [])
        settled = {*status.get("ticket_writes", []), *(item["write"] for item in status.get("ticket_refusals", []))}
        opened = [name.split()[1] for name in status.get("ticket_writes", []) if name.startswith("open ")]
        writes = [] if ours else [self._create(incident)]
        writes += [self._comment(incident, "open", key) for key in ours if key in named]
        writes += [self._link(incident, ours[0], key) for key in named if key not in ours and ours]
        writes += [self._comment(incident, "dropped", key) for key in opened if key not in named]
        if incident.phase in ("resolved", "escalated"):
            writes += [self._comment(incident, incident.phase, key) for key in ours]
        yield from (write for write in writes if write.name not in settled)

    def _create(self, incident: Record) -> TicketWrite:
        title = f"{incident.name}: {incident.spec['summary']}"
        fields = {"project": "MRX", "issue_type": "Incident", "summary": title, "description": self._text(incident, "open"), "component": incident.spec["component"]}
        found = first_in("issues", lambda issue: issue["summary"] == title)
        return TicketWrite("create", "create_issue", fields, ("search_issues", {"text": incident.name, "project": "MRX"}), found)

    def _comment(self, incident: Record, moment: str, key: str) -> TicketWrite:
        tag = f"[{incident.name} {moment}]"
        body = f"{tag} {self._text(incident, moment)}"
        found = first_in("comments", lambda comment: comment["body"].startswith(tag))
        return TicketWrite(f"{moment} {key}", "add_comment", {"key": key, "body": body}, ("get_issue", {"key": key}), found)

    def _link(self, incident: Record, main: str, key: str) -> TicketWrite:
        args = {"key": main, "other_key": key, "link_type": "relates to"}
        found = first_in("links", lambda link: link["key"] == key)
        return TicketWrite(f"link {key}", "link_issues", args, ("get_issue", {"key": main}), found)

    def _text(self, incident: Record, moment: str) -> str:
        if moment == "open":
            return f"{incident.spec['summary']} The control plane handles it as {incident.name}, on {incident.spec['component']}."
        if moment == "dropped":
            return f"{incident.name} turned out to be a different problem from this ticket."
        if moment == "escalated":
            return f"Handed to people: {incident.status.get('gap', '')}"
        declaration = self.store.get("Declaration", incident.status.get("resolved_by", ""))
        readings = ", ".join(f"{name} read {value}" for name, value in (declaration.status.get("readings") or {}).items()) if declaration else ""
        return f"Resolved: {declaration.spec['summary'] if declaration else ''} Held: {readings}."

    def _write(self, incident: Record, write: TicketWrite) -> None:
        refusals = incident.status.get("ticket_refusals", [])
        if any(item["tool"] == write.tool and item["scope"] for item in refusals):  # Final, across restarts too.
            self._refuse(incident, write, f"tickets.{write.tool} was refused for lack of scope earlier", scope=True)
            return
        tool, args = write.check
        found = write.found(self.call(tool, **args))
        if found is None:
            result = self.call(write.tool, **write.args)
            if "error" in result:
                self._refuse(incident, write, result.get("message") or result["error"], scope=result["error"] in REFUSED)
                return
            found = result
        done = [*incident.status.get("ticket_writes", []), write.name]
        self.store.update(incident, self.name, ticket_writes=done, **({"ticket": found["key"]} if write.name == "create" else {}))

    def _refuse(self, incident: Record, write: TicketWrite, reason: str, scope: bool) -> None:
        refusal = {"write": write.name, "tool": write.tool, "reason": reason, "scope": scope}
        self.store.update(incident, self.name, ticket_refusals=[*incident.status.get("ticket_refusals", []), refusal])
