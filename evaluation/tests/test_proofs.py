"""The proofs, as the Proofs page runs them: each records its runs as a batch, and its verdict reads what they show."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation import proofs
from evaluation.runner import read_batch, records


@pytest.fixture(scope="module")
def proved(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    out = tmp_path_factory.mktemp("results")
    folders = {proof: out / f"20261126-210000-proof-{proof}" for proof in proofs.RUNS}
    for proof, folder in folders.items():
        proofs.RUNS[proof](folder, "a-commit")
    return folders


def names(checks: list[dict]) -> dict[str, bool | None]:
    return {item["name"]: item["passed"] for item in checks}


def test_each_proof_records_its_runs_as_a_batch_and_passes(proved: dict[str, Path]) -> None:
    for proof, folder in proved.items():
        batch = read_batch(folder)
        assert (batch["proof"], batch["model"], bool(batch["finished"])) == (proof, "scripted", True)
        assert {path.stem for path in records(folder)} == set(batch["planned"])
        assert all(names(batch["verdict"]).values()), batch["verdict"]
    crashed = [path.stem for path in records(proved["crash"])]
    assert len(crashed) > 20 and crashed[:3] == ["s02-firewall-change.0", "s02-firewall-change.1", "s02-firewall-change.2"]
    for version in proofs.VERSIONS:
        branched = read_batch(proofs.sibling(proved["branch"], version))
        assert (branched["proof"], branched["version"]["planner"], branched["branch"]["from"]) == ("branch", version, "20261126-210000-proof-branch/s02-firewall-change.1.jsonl")
    assert [path.stem for path in records(proved["standing"])] == ["n02-recurring-leak-day3.1", "s04-recurring-leak-day1.1", "s04-recurring-leak-day2.1"]


def without_line(path: Path, kind: str) -> None:
    lines = path.read_text().splitlines()
    path.write_text("\n".join(line for line in lines if json.loads(line)["type"] != kind) + "\n")


def test_the_crash_verdict_reads_each_recording(proved: dict[str, Path], tmp_path: Path) -> None:
    folder = tmp_path / proved["crash"].name
    folder.mkdir()
    for path in records(proved["crash"]):
        (folder / path.name).write_text(path.read_text())
    operations = len(records(folder)) - 1
    without_line(folder / "s02-firewall-change.5.jsonl", "crash")
    lines = (folder / "s02-firewall-change.30.jsonl").read_text().splitlines()
    write = next(line for line in lines if json.loads(line).get("tool") == "deployments.rollback_deployment")
    (folder / "s02-firewall-change.30.jsonl").write_text("\n".join([*lines[:-1], write, lines[-1]]) + "\n")  # sent twice
    (folder / f"s02-firewall-change.{operations}.jsonl").unlink()
    verdict = {item["name"]: item for item in proofs.judge_crash(folder, operations)}
    assert verdict["Each run crashed right after its own operation"]["detail"] == f"run {operations}: not recorded; run 5: no crash"
    assert verdict["No change was repeated, or even sent twice"]["detail"] == "run 30: completed, completed"
    assert verdict["Every run passed the case's check file"]["passed"]


def test_the_branch_verdict_fails_when_both_versions_plan_alike(tmp_path: Path) -> None:
    out = tmp_path / "20261126-210000-proof-branch"
    plans = dict(proofs.VERSIONS)
    proofs.VERSIONS["v2"] = proofs.VERSIONS["v1"]
    try:
        proofs.prove_branch(out, "a-commit")
    finally:
        proofs.VERSIONS.update(plans)
    assert names(read_batch(out)["verdict"]) == {
        "Both branches start from the recorded run's state": True,
        "v1, the recorded run's planner, makes the same run again": True,
        "From the same state, the planner's version decides the outcome": False,
    }


def test_who_can_write_reads_the_grants_and_every_change_recorded(proved: dict[str, Path], tmp_path: Path) -> None:
    granted = proofs.grants()
    recorded = [proved["crash"], proved["branch"], *(proofs.sibling(proved["branch"], version) for version in proofs.VERSIONS), proved["standing"]]
    assert all(names(proofs.writers(granted, recorded)).values())
    assert names(proofs.writers(granted, [])) == {
        "Only the reconciler is granted a change to the exchange": True,
        "It changes the exchange only through the MCP gateway": True,
        "Every change in the proofs' recordings was the reconciler's": None,
    }

    planner = {**granted, "planner": ["deployments.restart_workload"], "reconciler": [*granted["reconciler"], "restart_instance"]}
    assert names(proofs.writers(planner, [])) == {
        "Only the reconciler is granted a change to the exchange": False,
        "It changes the exchange only through the MCP gateway": False,
        "Every change in the proofs' recordings was the reconciler's": None,
    }

    folder = tmp_path / "batch"
    folder.mkdir()
    lines = (proved["standing"] / "n02-recurring-leak-day3.1.jsonl").read_text().splitlines()
    (folder / "n02-recurring-leak-day3.1.jsonl").write_text("\n".join(line.replace('"part": "reconciler"', '"part": "planner"') for line in lines) + "\n")
    [*_, last] = proofs.writers(granted, [folder])
    assert (last["passed"], last["detail"]) == (False, "planner: deployments.restart_workload")
