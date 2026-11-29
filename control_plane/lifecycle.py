"""Lifecycle: every phase change an object can make, which part makes it, and when; "new" stands for an object being created.

The store refuses any phase change this table doesn't list, so the table governs the parts rather than describing them.
"""

from __future__ import annotations

from dataclasses import dataclass


class IllegalMove(Exception):
    """A part tried a phase change the lifecycle doesn't list."""


@dataclass(frozen=True)
class Move:
    kind: str
    source: str | tuple[str, ...]
    target: str
    by: str
    when: str

    @property
    def sources(self) -> tuple[str, ...]:
        return (self.source,) if isinstance(self.source, str) else self.source


MOVES = (
    Move("Incident", "new", "open", "incidents", "An alert pages, or a standing declaration escalates."),
    Move("Incident", "open", "resolved", "incidents", "A fix declared for it has converged."),
    Move("Incident", "open", "escalated", "planner", "No fix the planner can stand behind, or three declarations failed: it names the gap."),
    Move("Finding", "new", "admitted", "investigator", "Admission finds nothing wrong with it."),
    Move("Finding", "new", "rejected", "investigator", "Admission refuses it."),
    Move("Question", "new", "open", "planner", "The findings leave the cause open: one follow-up to one investigator, once per incident."),
    Move("Question", "open", "answered", "investigator", "The investigator stored a finding that answers it."),
    Move("Declaration", "new", "admitted", "planner", "Admission finds nothing wrong with it."),
    Move("Declaration", "new", "rejected", "planner", "Admission refuses it."),
    Move("Declaration", ("admitted", "needs_approval"), "approved", "on-call", "A fix with nothing to approve, a valid approval, or a yes for every action."),
    Move("Declaration", ("admitted", "needs_approval"), "active", "on-call", "A standing declaration with a valid approval, or a yes for its remedy."),
    Move("Declaration", ("admitted", "needs_approval"), "denied", "on-call", "The approver says no to one of its actions."),
    Move("Declaration", "approved", "needs_approval", "reconciler", "A change is still pending and its approval has lapsed."),
    Move("Declaration", ("approved", "active"), "stalled", "reconciler", "Its conditions can't be read before the first change, an action is rejected, in conflict or refused for lack of scope, or the conditions still fail after the stall limit."),
    Move("Declaration", "approved", "converged", "reconciler", "The conditions held for the declared number of ticks."),
    Move("Declaration", "active", "needs_approval", "reconciler", "Its approval has lapsed."),
    Move("Declaration", "active", "expired", "reconciler", "Its end tick has passed."),
    Move("Approval", "new", "valid", "on-call", "The approver says yes to every action of a declaration."),
    Move("Constraint", "new", "active", "incidents", "An admitted finding names planned work that forbids some actions on a target until its window ends."),
)


def check(kind: str, source: str | None, target: str, role: str) -> None:
    """Refuse a phase change that no row allows."""
    if not any((move.kind, move.target, move.by) == (kind, target, role) and source in move.sources for move in MOVES):
        raise IllegalMove(f"{role} may not move a {kind} from {source} to {target}")
