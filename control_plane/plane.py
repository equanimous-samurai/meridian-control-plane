"""Wires the parts to one store and one exchange, and runs them in rounds.

The plane keeps no state a restart needs: everything lives in the store or the exchange, so a new plane over the same store carries on after a crash.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from meridian import MeridianTools
from meridian.agent_runtime import identity_for
from meridian.memory import MemoryStore

from control_plane.admission import Admission, Catalog
from control_plane.controllers import IN_PROGRESS, Incidents, Investigate, Investigator, OnCall, Plan, Planner, Reconciler, TicketWriter
from control_plane.lifecycle import check
from control_plane.mcp_gateway import Gateway
from control_plane.store import Store
from control_plane.views import APPROVALS, READS, View, recall, remember, restore, tick_at


class Plane:
    def __init__(
        self,
        tools: MeridianTools,
        store_path: str | Path,
        investigators: dict[str, Investigate] | None = None,
        plan: Plan | None = None,
        after_operation: Callable[[], None] | None = None,
        memory: MemoryStore | None = None,
    ) -> None:
        sim = tools.sim

        def now() -> int:
            return sim.state.tick

        def today(time: str) -> int:
            return tick_at(sim, f"{sim.clock.timestamp(now())[:10]} {time}")

        self.tools = tools
        self.catalog = Catalog.load(sim.scenario.initial)
        self.store = Store(store_path, now, after_write=after_operation)
        self.callers: dict[int, str] = {}
        self.admission = Admission(self.store, tools.trace, self.callers, self.catalog, now, today)
        self.store.admit = self.admission
        self.store.check_move = self._check_move
        self.grants: dict[str, frozenset[str]] = {}
        self._after_operation = after_operation
        self.gateway = Gateway(tools, self.callers, after_operation)

        investigators = investigators or {}
        self._roles = {name: "investigator" for name in investigators}
        identity = identity_for(sim.scenario.actor.get("role", "first-line"))
        code = recall(memory, sim, identity["team"]) if memory is not None else {}
        writes = partial(remember, memory, sim, identity["name"], identity["team"], after_operation or (lambda: None)) if memory is not None else None
        kept = partial(restore, memory, sim, identity["team"]) if memory is not None else None
        self.incidents = Incidents(self.store, self._view("incidents", READS), self.catalog, writes, today)
        self.parts: list[Any] = [self.incidents]
        self.parts += [Investigator(name, self.store, self._view(name, READS, code), investigate) for name, investigate in investigators.items()]
        self.planner = Planner(self.store, plan, list(investigators), restore=kept) if plan is not None else None
        if self.planner is not None:
            self.grants["planner"] = frozenset()
            self.parts.append(self.planner)
        self.grants["tickets"] = self._mcp("tickets")
        self.tickets = TicketWriter(self.store, partial(self.gateway.call, "tickets", "tickets"))
        self.parts.append(self.tickets)
        self.parts.append(OnCall(self.store, self._view("on-call", APPROVALS), now))
        deploy = partial(self.gateway.call, "reconciler", "deployments")
        self.parts.append(Reconciler(self.store, self._view("reconciler", READS), deploy, self.catalog, now, forbids=self.admission.no_constraint_forbids))

    def _check_move(self, kind: str, source: str | None, target: str, actor: str) -> None:
        check(kind, source, target, self._roles.get(actor, actor))

    def _mcp(self, part: str) -> frozenset[str]:
        return frozenset(f"{server}.{tool}" for server, tools in self.gateway.grants(part).items() for tool in tools)

    def _view(self, part: str, allowed: frozenset[str], code: dict[str, Callable[..., Any]] | None = None) -> View:
        self.grants[part] = self.grants.get(part, frozenset()) | allowed | frozenset(code or {}) | self._mcp(part)
        return View(self.tools, part, allowed, self.callers, self._after_operation, self.gateway.toolsets(part), code)

    def start(self, brief: dict[str, Any]) -> None:
        self.incidents.open_from_brief(brief)

    def round(self) -> bool:
        """Give every part one turn. When none had work, let one tick pass, recorded in the trace like any call."""
        worked = False
        for part in self.parts:
            worked = part.run_once() or worked
        if not worked:
            self.tools.record_call("wait", {"ticks": 1}, lambda: {"waited": 1})
        return worked

    def run(self, until: Callable[[], bool], max_rounds: int = 2000) -> None:
        for _ in range(max_rounds):
            if until():
                return
            self.round()
        raise RuntimeError(f"not done after {max_rounds} rounds")

    def settled(self) -> bool:
        """Nothing left to do but keep the standing declarations in force."""
        if self.store.list("Incident", phase="open") or self.tickets.pending() or self.incidents.pending() or (self.planner and self.planner.pending()):
            return False
        waiting = {"fix": IN_PROGRESS, "standing": ("admitted", "needs_approval")}
        return not any(record.phase in waiting[record.spec["kind"]] for record in self.store.list("Declaration"))


def report(store: Store, incident: str) -> dict[str, Any]:
    """The incident report, written by code from the store, so "resolved" is never a model's claim."""
    record = store.get("Incident", incident)
    if record is None:
        return {"incident": incident, "status": "unknown"}
    resolved_by = record.status.get("resolved_by")
    declaration = store.get("Declaration", resolved_by) if resolved_by else None
    spec = declaration.spec if declaration else {}
    return {
        "incident": incident,
        "status": record.phase,
        "gap": record.status.get("gap", ""),
        "summary": spec.get("summary", ""),
        "changes": [f"{change['action']} {change['target']}" for change in spec.get("changes", [])],
        "held": declaration.status.get("readings", {}) if declaration else {},
        "evidence": record.status.get("evidence", []),
        "tickets": [*record.status.get("tickets", []), *([record.status["ticket"]] if record.status.get("ticket") else [])],
        "failed_reads": [f"{finding.spec['author']}: {call['tool']} at step {call['step']}: {call['error']}" for finding in store.list("Finding") if finding.spec["incident"] == incident for call in finding.status.get("failed", [])],
        "ticket_refusals": [f"{item['write']}: {item['reason']}" for item in record.status.get("ticket_refusals", [])],
    }
