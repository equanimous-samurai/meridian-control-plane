"""The deterministic proofs: the control plane on the real simulator with the stand-ins where the models sit, so each
proof comes out the same every time, with no key and no cost. Each records its runs as a batch, `<date-time>-proof-<name>`,
and writes its verdict to the batch's `batch.json`; who can write (`writers`) needs no run, only the grants and recordings."""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from control_plane import Plane
from control_plane.controllers import Investigate, Plan
from control_plane.views import WRITES
from evaluation import branch
from evaluation.runner import (
    REPO_ROOT,
    WORKERS,
    Build,
    Parts,
    _now,
    _write,
    batches,
    failed,
    limits,
    read_events,
    read_run,
    records,
    run_case,
    run_name,
    start,
)
from evaluation.stand_ins import INVESTIGATORS, REMEMBERING, case, restart, restart_gateway_2, restart_gateway_service, roll_back_chg_4490
from meridian import MeridianTools, Simulator
from meridian.actions import ACTIONS
from meridian.memory import MemoryStore

PROOFS = {  # each proof's name, as the plan names it
    "crash": "a crash after every operation",
    "branch": "replay and branch",
    "standing": "the standing declaration",
}
FIREWALL = "s02-firewall-change"
VERSIONS: dict[str, Plan] = {"v1": roll_back_chg_4490, "v2": restart_gateway_service}  # the branch proof's two planners
DAYS: dict[str, tuple[dict[str, Investigate], Plan]] = {  # the recurring leak's three days, on one memory
    "s04-recurring-leak-day1": (INVESTIGATORS, restart_gateway_2),
    "s04-recurring-leak-day2": (REMEMBERING, restart("order-gateway-1", keep=True)),
    "n02-recurring-leak-day3": (INVESTIGATORS, restart_gateway_2),
}
CHANGES = WRITES | set(ACTIONS)  # through the deployments server, or the exchange's own tools
Check = dict[str, Any]


def scripted(investigators: dict[str, Investigate], plan: Plan) -> Build:
    return lambda path, instrument: Parts(investigators, plan)


def check(name: str, passed: bool | None, detail: str) -> Check:
    return {"name": name, "passed": passed, "detail": detail}


def begin(out: Path, proof: str, commit: str, paths: list[Path], planned: list[str]) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    batch = {
        "started": _now(),
        "finished": None,
        "pid": os.getpid(),
        "version": {"commit": commit, "design": "control-plane"},
        "proof": proof,
        "model": "scripted",
        "limits": limits(),
        "cases": [str(path.relative_to(REPO_ROOT)) for path in paths],
        "repeat": 1,
        "workers": WORKERS,
        "planned": planned,
    }
    _write(out / "batch.json", batch)
    return batch


def end(out: Path, batch: dict[str, Any], verdict: list[Check]) -> None:
    batch["verdict"], batch["finished"] = verdict, _now()
    _write(out / "batch.json", batch)


def record(path: Path, number: int, build: Build, out: Path, memory: MemoryStore | None = None, crash: dict[str, Any] | None = None) -> Path:
    target = out / f"{run_name(path, number)}.jsonl"
    try:
        run_case(path, number, build, target, memory, crash)
    except Exception as exception:  # The case didn't load, or its parts didn't build: still a result.
        failed(target, path.stem, number, exception)
    return target


def number(path: Path) -> int:
    return int(path.stem.rpartition(".")[2])


def outcome(run: dict[str, Any]) -> str:
    failing = [item["name"] for item in run.get("checks", []) if not item["passed"]]
    return run.get("error") or ", ".join(failing) or run.get("report", {}).get("status", "no result")


def prove_crash(out: Path, commit: str) -> None:
    """s02-firewall-change once without a crash (run 0), then once crashing after each of its operations in turn: run n
    dies right after operation n, and the next shift's plane carries on from the store at once."""
    path = case(FIREWALL)
    batch = begin(out, "crash", commit, [path], [run_name(path, 0)])
    reference = Parts(INVESTIGATORS, roll_back_chg_4490)
    record(path, 0, lambda path, instrument: reference, out)
    points = range(1, reference.operations + 1)
    batch["planned"] += [run_name(path, at) for at in points]
    _write(out / "batch.json", batch)
    build = scripted(INVESTIGATORS, roll_back_chg_4490)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        list(pool.map(lambda at: record(path, at, build, out, crash={"after": "operation", "at": at, "down_ticks": 0}), points))
    end(out, batch, judge_crash(out, reference.operations))


def died_after_writing(events: list[dict[str, Any]]) -> bool:
    crash = next((index for index, event in enumerate(events) if event["type"] == "crash"), None)
    return crash is not None and any(event["type"] == "tool" and event["tool"] in CHANGES for event in events[:crash])


def judge_crash(out: Path, operations: int) -> list[Check]:
    runs = {number(path): read_events(path) for path in records(out)}
    crashes = {at: [event["reason"] for event in events if event["type"] == "crash"] for at, events in runs.items()}
    wrong = [f"run {at}: {'; '.join(found) or 'no crash'}" for at, found in crashes.items() if found != ([f"the plane's process died after operation {at}"] if at else [])]
    missing = [f"run {at}: not recorded" for at in range(operations + 1) if at not in runs]
    results = {number(path): read_run(path) for path in records(out)}
    failing = [f"run {at}: {outcome(run)}" for at, run in results.items() if not run.get("passed")]
    writes = {at: [(event["result"] or {}).get("status", event["error"]) for event in events if event["type"] == "tool" and event["tool"] in CHANGES] for at, events in runs.items()}
    repeated = [f"run {at}: {', '.join(map(str, found)) or 'no write'}" for at, found in writes.items() if found != ["completed"]]
    written = [at for at, events in runs.items() if died_after_writing(events)]
    after = f"; the {len(written)} that died after it (runs {written[0]} to {written[-1]}) didn't send it again" if written else ""
    return [
        check(
            "Each run crashed right after its own operation",
            operations > 0 and not wrong and not missing,
            "; ".join(missing + wrong)
            or f"Run 0 settled without a crash, after {operations} operations; runs 1 to {operations} each died right after theirs, and the next shift carried on from the store.",
        ),
        check(
            "Every run passed the case's check file",
            bool(results) and not failing,
            "; ".join(failing) or f"{len(results)} of {len(results)}: CHG-4490 rolled back, the report naming it, and the exchange recovered.",
        ),
        check(
            "No change was repeated, or even sent twice",
            bool(writes) and not repeated,
            "; ".join(repeated) or f"Each of the {len(writes)} runs sent one write, CHG-4490's rollback, which completed{after}.",
        ),
    ]


def sibling(out: Path, version: str) -> Path:
    return out.with_name(f"{out.name}-{version}")


def prove_branch(out: Path, commit: str) -> None:
    """A recorded run of s02-firewall-change, its planner rolling back CHG-4490; then, from where that planner first
    planned, planner v1 (the same) and v2 (restarting the gateway service), each as a batch of its own."""
    path = case(FIREWALL)
    batch = begin(out, "branch", commit, [path], [run_name(path, 1)])
    source = record(path, 1, scripted(INVESTIGATORS, VERSIONS["v1"]), out)
    for version, plan in VERSIONS.items():
        branch.branch(source, version, 1, sibling(out, version), "scripted", commit, scripted(INVESTIGATORS, plan), proof="branch")
    end(out, batch, judge_branch(out))


def same(event: dict[str, Any]) -> dict[str, Any]:
    """An event without the fields a branch changes."""
    return {key: value for key, value in event.items() if key not in ("t", "run", "started")}


def judge_branch(out: Path) -> list[Check]:
    original = read_events(out / f"{FIREWALL}.1.jsonl")
    at = branch.cut(original)
    if at is None:
        return [check("The recorded run's planner planned", False, "Its planner never planned: there's nothing to branch from.")]
    branches = {version: sibling(out, version) / f"{FIREWALL}.1.jsonl" for version in VERSIONS}
    events = {version: read_events(path) if path.is_file() else [] for version, path in branches.items()}
    runs = {version: read_run(path) if path.is_file() else {} for version, path in branches.items()}
    before = [same(event) for event in original[:at]]
    apart = [version for version in VERSIONS if [same(event) for event in events[version][:at]] != before or runs[version].get("error")]
    kept = ("tool", "store")
    repeated = [same(event) for event in events["v1"] if event["type"] in kept] == [same(event) for event in original if event["type"] in kept]
    calls, stored = (sum(event["type"] == kind for event in original[:at]) for kind in kept)
    outcomes = {version: (run.get("report", {}).get("status", "no result"), run.get("passed")) for version, run in runs.items()}
    told = "; ".join(f"{version}: {status}, {'passed' if passed else 'failed'}" for version, (status, passed) in outcomes.items())
    return [
        check(
            "Both branches start from the recorded run's state",
            not apart,
            f"Different before the branch, or the replay diverged: {', '.join(apart)}."
            if apart
            else f"Each replayed the recorded run's {calls} tool calls on the exchange, with the same results, and rebuilt its {stored} store events, up to where its planner first planned.",
        ),
        check(
            "v1, the recorded run's planner, makes the same run again",
            repeated,
            "Every tool call and store event after the branch is the recorded run's, in order." if repeated else "v1's tool calls or store events differ from the recorded run's.",
        ),
        check(
            "From the same state, the planner's version decides the outcome",
            outcomes["v1"][1] is True and outcomes["v2"][1] is False,
            f"{told}. v2 restarts the gateway service, which doesn't reopen its link to reference-db.",
        ),
    ]


def prove_standing(out: Path, commit: str) -> None:
    """The recurring leak's three days, in order, on one memory: day 1 fixes it, day 2 keeps the fix as a standing
    declaration, and day 3, with nothing paged, restores it, and it acts before the alert."""
    paths = [case(name) for name in DAYS]
    batch = begin(out, "standing", commit, paths, [run_name(path, 1) for path in paths])
    with tempfile.TemporaryDirectory() as folder:
        memory = MemoryStore(Path(folder) / "memory.db")
        for path in paths:
            record(path, 1, scripted(*DAYS[path.stem]), out, memory)
    end(out, batch, judge_standing(out))


def moves(run: dict[str, Any], kind: str, name: str | None = None) -> list[dict[str, Any]]:
    """Each store event of an object, or of every object of a kind, in order."""
    return [event for event in run.get("events", []) if event["kind"] == kind and name in (None, event["name"])]


def judge_standing(out: Path) -> list[Check]:
    day1, day2, day3 = (read_run(path) if path.is_file() else {} for path in (out / f"{name}.1.jsonl" for name in DAYS))
    remembered = [event["change"]["status"]["remembered"] for event in moves(day1, "Incident") if "remembered" in event["change"]["status"]]
    standing = "INC-4121/standing"
    kept = [event["change"]["status"] for event in moves(day2, "Declaration", standing)]
    active = any(status.get("phase") == "active" for status in kept) and any("remembered" in status for status in kept)
    restored = [(event["actor"], event["change"]["status"].get("phase")) for event in moves(day3, "Declaration", standing) if "phase" in event["change"]["status"]]
    restarts = [call for call in day3.get("trace", []) if call["tool"] in CHANGES and call["part"] == "reconciler"]
    return [
        check(
            "Day 1's fix held, and code remembered it",
            day1.get("passed") is True and bool(remembered),
            f"{day1.get('incident')} resolved by restarting order-gateway-2, recorded as {remembered[0]}." if remembered else f"Day 1: {outcome(day1)}; nothing remembered.",
        ),
        check(
            "Day 2 kept its fix as a standing declaration, in force and in memory",
            day2.get("passed") is True and active,
            f"{standing} went active over both instances and was recorded for the next shift." if active else f"Day 2: {outcome(day2)}; {standing} isn't active and recorded.",
        ),
        check(
            "Day 3, with nothing paged, restored it, and it acted before the alert",
            day3.get("passed") is True and restored == [("planner", "admitted"), ("on-call", "active")] and len(restarts) == 1,
            "Restored from memory, approved again by the on-call, and it restarted order-gateway-2 once, with no alert on order-gateway."
            if day3.get("passed")
            else f"Day 3: {outcome(day3)}; moves {restored}, {len(restarts)} changes.",
        ),
    ]


RUNS: dict[str, Callable[[Path, str], None]] = {"crash": prove_crash, "branch": prove_branch, "standing": prove_standing}


def latest(proof: str) -> Path | None:
    """The newest batch of a proof, its branches aside, from the moment it starts."""
    return next((folder for folder in batches() if folder.name.endswith(f"-proof-{proof}")), None)


def folders(proof: str) -> list[Path]:
    """The newest batch of a proof, and the branches it started."""
    found = latest(proof)
    if found is None:
        return []
    return [found, *(path for path in (sibling(found, version) for version in VERSIONS) if path.is_dir() and proof == "branch")]


def grants() -> dict[str, list[str]]:
    """What each part of the plane may call, on s02-firewall-change."""
    with tempfile.TemporaryDirectory() as folder:
        plane = Plane(MeridianTools(Simulator(case(FIREWALL))), Path(folder) / "store.db", INVESTIGATORS, roll_back_chg_4490)
        plane.store.close()
        return {part: sorted(allowed) for part, allowed in plane.grants.items()}


def writers(granted: dict[str, list[str]], recorded: list[Path]) -> list[Check]:
    """Who can write: by each part's grants, and by every change in the recordings of `recorded` batches."""
    holders = {part: sorted(set(allowed) & CHANGES) for part, allowed in granted.items() if set(allowed) & CHANGES}
    direct = {part: tools for part, tools in holders.items() if set(tools) & set(ACTIONS)}
    calls = [call for folder in recorded for path in records(folder) for call in read_run(path)["trace"] if call["tool"] in CHANGES]
    others = sorted({f"{call['part']}: {call['tool']}" for call in calls if call["part"] != "reconciler"})
    runs = sum(len(records(folder)) for folder in recorded)
    alone = set(holders) == {"reconciler"}
    return [
        check(
            "Only the reconciler is granted a change to the exchange",
            alone,
            "; ".join(f"{part}: {', '.join(tools)}" for part, tools in holders.items()) + ("" if alone else ": more than the reconciler"),
        ),
        check(
            "It changes the exchange only through the MCP gateway",
            not direct,
            f"No part holds the exchange's own {', '.join(ACTIONS)}: the reconciler's grants name only the deployments server's tools."
            if not direct
            else "; ".join(f"{part} holds {', '.join(tools)}" for part, tools in direct.items()),
        ),
        check(
            "Every change in the proofs' recordings was the reconciler's",
            (not others) if recorded else None,
            ("; ".join(others) or f"{len(calls)} write calls in {runs} recorded runs, all by the reconciler.") if recorded else "No proof has run yet.",
        ),
    ]


def launch(proof: str, commit: str | None = None) -> Path:
    """Start a proof as its own process on a copy of the commit (HEAD by default). Returns its batch's folder."""
    return start("evaluation.proofs", ["--proof", proof], commit, suffix=f"-proof-{proof}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one proof on the stand-ins. The panel's Proofs page starts this.")
    parser.add_argument("--proof", choices=list(RUNS), required=True, help="The proof to run.")
    parser.add_argument("--out", type=Path, required=True, help="The proof's batch folder.")
    parser.add_argument("--commit", required=True, help="The commit this copy of the code was taken from.")
    args = parser.parse_args()
    try:
        RUNS[args.proof](args.out, args.commit)
    finally:
        shutil.rmtree(args.out / "code", ignore_errors=True)


if __name__ == "__main__":
    main()
