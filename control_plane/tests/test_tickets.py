"""The tickets part: ties an incident to the tickets the planner named, reports the outcome there, each change once."""

from __future__ import annotations

from pathlib import Path

import pytest
from evaluation.stand_ins import TICKET_READERS, case, check, restart

from meridian import MeridianTools, Simulator
from meridian.evaluate import evaluate

from control_plane import Crash, Fuse, Plane, Question, Record, report
from control_plane.controllers import Outcome, Plan, VetOutcome

TIE_MRX_2210 = restart("order-gateway-2", ("MRX-2210", "MEM-1187"))


def run(name: str, path: Path, plan: Plan, after_operation: Fuse | None = None) -> tuple[MeridianTools, Plane, str]:
    tools = MeridianTools(Simulator(case(name)))
    brief = tools.sim.incident_brief()
    plane = Plane(tools, path, TICKET_READERS, plan, after_operation)
    plane.start(brief)
    plane.run(plane.settled)
    return tools, plane, brief["incident_id"]


def passes(name: str, tools: MeridianTools, plane: Plane, incident: str) -> list[str]:
    result = evaluate(tools.sim, tools.trace, report(plane.store, incident), check(name))
    return [f"{item.name}: {item.detail}" for item in result.checks if not item.passed]


def tags(tools: MeridianTools, key: str) -> list[str]:
    return [comment["body"].split("]")[0] + "]" for comment in tools.sim.tickets.get(key).comments]


def created(tools: MeridianTools) -> list[str]:
    return [ticket.key for ticket in tools.sim.tickets.tickets if ticket.created_by_agent]


def test_admission_ties_only_tickets_a_read_showed_open(tmp_path: Path) -> None:
    tools = MeridianTools(Simulator(case("s03-similar-but-different")))
    plane = Plane(tools, tmp_path / "store.db")
    tie = lambda *keys: plane.store.admit("Tickets", {"incident": "INC-3102", "keys": list(keys)})  # noqa: E731
    assert tie("MRX-2231") == ["MRX-2231 is not a ticket any ticket read showed"]
    tools.search_tickets(component="market-data")
    assert tie("MRX-2231") == []
    tools.sim.tickets.transition("MRX-2231", "Resolved", "network-team")
    tools.read_ticket("MRX-2231")
    assert tie("MRX-2231") == ["MRX-2231 is Resolved: tie only open tickets"]


def test_an_incident_tied_to_an_open_ticket_reports_there_at_open_and_at_the_end(tmp_path: Path) -> None:
    tools, plane, incident = run("s03-alert-and-ticket", tmp_path / "store.db", TIE_MRX_2210)
    assert tags(tools, "MRX-2210") == [f"[{incident} open]", f"[{incident} resolved]"]
    assert tools.sim.tickets.get("MRX-2210").links == [{"type": "relates to", "key": "MEM-1187"}]  # Linked already: not again.
    assert created(tools) == []
    assert report(plane.store, incident)["tickets"] == ["MRX-2210", "MEM-1187"]
    assert passes("s03-alert-and-ticket", tools, plane, incident) == []


def test_a_crash_after_any_operation_repeats_no_ticket_change(tmp_path: Path) -> None:
    name = "s03-alert-and-ticket"
    counter = Fuse()
    run(name, tmp_path / "reference.db", TIE_MRX_2210, counter)
    for at in range(1, counter.count + 1):
        tools = MeridianTools(Simulator(case(name)))
        brief = tools.sim.incident_brief()
        path = tmp_path / f"crash-{at}.db"
        crashed = Plane(tools, path, TICKET_READERS, TIE_MRX_2210, Fuse(at))
        with pytest.raises(Crash):
            crashed.start(brief)
            crashed.run(crashed.settled)
        crashed.store.close()
        restarted = Plane(tools, path, TICKET_READERS, TIE_MRX_2210)
        restarted.start(brief)
        restarted.run(restarted.settled)
        incident = brief["incident_id"]
        assert tags(tools, "MRX-2210") == [f"[{incident} open]", f"[{incident} resolved]"], f"crash after operation {at}"
        assert len(tools.sim.tickets.get("MRX-2210").links) == 1 and created(tools) == [], f"crash after operation {at}"
        assert passes(name, tools, restarted, incident) == [], f"crash after operation {at}"


def test_a_ticket_write_refused_for_lack_of_scope_is_final(tmp_path: Path) -> None:
    name = "s03-scope-refused"
    tools, plane, incident = run(name, tmp_path / "store.db", restart("order-gateway-1", ("MRX-2240",)))
    assert [call.tool for call in tools.trace].count("tickets.add_comment") == 1
    assert tags(tools, "MRX-2240") == [] and created(tools) == []
    assert report(plane.store, incident)["ticket_refusals"] == [
        "open MRX-2240: The credentials used for the tickets server do not grant tickets:comment.",
        "resolved MRX-2240: tickets.add_comment was refused for lack of scope earlier",
    ]
    assert passes(name, tools, plane, incident) == []


def test_a_ticket_dropped_later_is_told_and_the_incident_gets_its_own(tmp_path: Path) -> None:
    """Converge, then diverge: the first answer ties MRX-2231, a market-data ticket; the declaration drops it."""
    name = "s03-similar-but-different"
    fix = restart("order-gateway-1")

    def plan(incident: Record, findings: list[Record], previous: list[Record], vet: VetOutcome) -> Outcome:
        if not previous:
            return Question(incident=incident.name, to="instances-and-data", text="Is MRX-2231 about order-gateway?", tickets=["MRX-2231"])
        return fix(incident, findings, previous, vet)

    tools, plane, incident = run(name, tmp_path / "store.db", plan)
    assert tags(tools, "MRX-2231") == [f"[{incident} open]", f"[{incident} dropped]"]
    [own] = created(tools)
    assert tags(tools, own) == [f"[{incident} resolved]"]
    assert tools.sim.tickets.get(own).summary.startswith(f"{incident}: ")
    assert report(plane.store, incident)["tickets"] == [own]
    assert passes(name, tools, plane, incident) == []
