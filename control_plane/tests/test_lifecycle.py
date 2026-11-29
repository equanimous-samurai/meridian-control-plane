"""Lifecycle: the store refuses any phase change the table doesn't list, or made by the wrong part."""

from __future__ import annotations

from pathlib import Path

import pytest
from evaluation.stand_ins import case

from meridian import MeridianTools, Simulator

from control_plane import Condition, Declaration, Holds, IllegalMove, Plane


def test_a_move_the_table_does_not_list_is_refused_and_writes_nothing(tmp_path: Path) -> None:
    plane = Plane(MeridianTools(Simulator(case("s02-firewall-change"))), tmp_path / "store.db")
    nothing_to_change = Declaration(
        incident="INC-2104",
        holds=Holds(conditions=[Condition(component="order-gateway", metric="error_rate", op="<", value=0.01)]),
    )
    admitted = plane.store.create("Declaration", "INC-2104/1", nothing_to_change, "planner", {"phase": "admitted"})
    with pytest.raises(IllegalMove):
        plane.store.update(admitted, "planner", phase="converged")
    with pytest.raises(IllegalMove):
        plane.store.update(admitted, "reconciler", phase="approved")
    assert plane.store.get("Declaration", "INC-2104/1") == admitted
    assert len(plane.store.events()) == 1
    assert plane.store.update(admitted, "on-call", phase="approved").phase == "approved"
