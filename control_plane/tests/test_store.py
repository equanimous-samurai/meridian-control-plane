"""The store: versioned writes, an event log, and nothing lost when the process restarts."""

from __future__ import annotations

from pathlib import Path

import pytest

from control_plane import Conflict, Finding, Incident, Store

SLOW_GATEWAY = Incident(component="order-gateway", summary="Alert latency_high on order-gateway.")


def open_store(path: Path, clock: list[int]) -> Store:
    return Store(path, now=lambda: clock[0])


def test_every_update_names_the_version_it_read(tmp_path: Path) -> None:
    store = open_store(tmp_path / "store.db", [10])
    created = store.create("Incident", "INC-1", SLOW_GATEWAY, "incidents", {"phase": "open"})
    resolved = store.update(created, "incidents", phase="resolved")
    assert resolved.version == 2
    with pytest.raises(Conflict):
        store.update(created, "someone-else", phase="open")
    assert store.get("Incident", "INC-1").phase == "resolved"


def test_an_object_is_created_once(tmp_path: Path) -> None:
    store = open_store(tmp_path / "store.db", [10])
    store.create("Incident", "INC-1", SLOW_GATEWAY, "incidents", {"phase": "open"})
    with pytest.raises(Conflict):
        store.create("Incident", "INC-1", SLOW_GATEWAY, "incidents", {"phase": "open"})


def test_the_event_log_records_who_wrote_what_and_when(tmp_path: Path) -> None:
    clock = [10]
    store = open_store(tmp_path / "store.db", clock)
    created = store.create("Incident", "INC-1", SLOW_GATEWAY, "incidents", {"phase": "open"})
    clock[0] = 12
    store.update(created, "incidents", phase="resolved")
    events = store.events()
    assert [(event["tick"], event["actor"], event["version"]) for event in events] == [(10, "incidents", 1), (12, "incidents", 2)]
    assert events[1]["change"] == {"status": {"phase": "resolved"}}


def test_a_rejected_object_is_stored_with_its_reasons(tmp_path: Path) -> None:
    store = open_store(tmp_path / "store.db", [10])
    store.admit = lambda kind, spec: ["no evidence"]
    record = store.create("Incident", "INC-1", SLOW_GATEWAY, "incidents", {"phase": "open"})
    assert record.phase == "rejected"
    assert record.status["reasons"] == ["no evidence"]


def test_the_store_survives_a_restart_and_copies_exactly(tmp_path: Path) -> None:
    clock = [10]
    store = open_store(tmp_path / "store.db", clock)
    store.create("Incident", "INC-1", SLOW_GATEWAY, "incidents", {"phase": "open"})
    store.close()
    reopened = open_store(tmp_path / "store.db", clock)
    assert reopened.get("Incident", "INC-1").phase == "open"
    reopened.copy_to(tmp_path / "copy.db")
    copy = open_store(tmp_path / "copy.db", clock)
    assert copy.list("Incident") == reopened.list("Incident")
    assert copy.events() == reopened.events()


def test_a_rejected_object_keeps_the_status_its_part_gave_it(tmp_path: Path) -> None:
    store = Store(tmp_path / "store.db", lambda: 0)
    store.admit = lambda kind, spec: ["no evidence"]
    record = store.create("Finding", "INC-1/a", Finding(incident="INC-1", author="a", claim="x", evidence=[]), "a", {"phase": "admitted", "failed": [{"step": 1}]})
    assert record.status == {"phase": "rejected", "reasons": ["no evidence"], "failed": [{"step": 1}]}


def test_a_store_is_rebuilt_from_its_event_log_as_it_stood_after_one_event(tmp_path: Path) -> None:
    clock = [10]
    store = open_store(tmp_path / "store.db", clock)
    first = store.create("Incident", "INC-1", SLOW_GATEWAY, "incidents", {"phase": "open"})
    store.create("Incident", "INC-2", SLOW_GATEWAY, "incidents", {"phase": "open"})
    clock[0] = 12
    store.update(first, "planner", phase="escalated", gap="no cause found")
    after_three = {kind_name: store.get(*kind_name) for kind_name in (("Incident", "INC-1"), ("Incident", "INC-2"))}
    store.update(store.get("Incident", "INC-1"), "incidents", tickets=["MRX-1"])
    events = store.events()

    Store.rebuild(tmp_path / "rebuilt.db", events, upto=3)
    rebuilt = open_store(tmp_path / "rebuilt.db", clock)
    assert {key: rebuilt.get(*key) for key in after_three} == after_three
    assert rebuilt.events() == events[:3]
    assert [record.name for record in rebuilt.list("Incident")] == ["INC-1", "INC-2"]
    rebuilt.update(rebuilt.get("Incident", "INC-2"), "incidents", phase="resolved")
    assert rebuilt.events()[-1]["seq"] == 4  # the log goes on from the event it was rebuilt to
