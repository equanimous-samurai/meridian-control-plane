"""Planner version 1 against version 2, each branched from a recorded run of the control plane where its planner first planned.

The run is rebuilt to that point (`replay` for the exchange, `Store.rebuild` for the store, earlier days for memory), so each branch starts from the same state.
"""

from __future__ import annotations

import argparse
import tempfile
from functools import partial
from pathlib import Path
from typing import Any

from pydantic_ai.messages import ModelMessagesTypeAdapter

from control_plane import Store, replay
from control_plane.planner import INSTRUCTIONS
from control_plane.views import remember
from evaluation.runner import (
    DAY,
    WORKERS,
    Build,
    Holdable,
    Recording,
    _now,
    case_folders,
    cases_in,
    failed,
    finish,
    hold_file,
    launched,
    limits,
    model_parts,
    read_events,
    release,
    run_jobs,
    start,
)
from meridian import Simulator, load_scenario
from meridian.agent_runtime import default_model, identity_for, model_input_text
from meridian.memory import MemoryStore
from meridian.tools import ToolCall

VERSIONS = tuple(INSTRUCTIONS)
REPEAT = 3


def cut(events: list[dict[str, Any]]) -> int | None:
    """Where the recorded planner first planned: its model's first run, or its first write that isn't a standing
    declaration restored from memory. None when it never planned."""
    for index, event in enumerate(events):
        if event["type"] == "span_start" and event.get("part") == "planner":
            return index
        if event["type"] == "store" and event["actor"] == "planner" and "remembered" not in event["change"]["status"]:
            return index
    return None


def calls(events: list[dict[str, Any]]) -> list[ToolCall]:
    return [ToolCall(event["step"], event["tick"], "", event["tool"], event["args"], event["result"], event["error"]) for event in events if event["type"] == "tool"]


def case_path(record: Path) -> Path:
    name = record.name.split(".")[0]
    return next(path for folder in case_folders() for path in cases_in(folder) if path.stem == name)


def memory_before(record: Path, memory: MemoryStore) -> None:
    """Into `memory`, the recorded run's earlier days in its batch (same case and run number), as `run_batch` chains them."""
    case, _, number = record.stem.rpartition(".")
    day = DAY.fullmatch(case)
    for earlier in range(1, int(day["day"]) if day else 1):
        path = record.with_name(f"{day['case']}-day{earlier}.{number}.jsonl")
        if path.is_file():
            rewrite(path, memory)


def rewrite(record: Path, memory: MemoryStore) -> None:
    """A recorded run's memory: its case's seed, then each record the run wrote, written again from the world and the
    store as they stood then."""
    path = case_path(record)
    scenario = load_scenario(path)
    memory.seed(scenario.memory_seed)
    identity = identity_for(scenario.actor.get("role", "first-line"))
    events = read_events(record)
    for index, event in enumerate(events):
        if event["type"] != "store" or "spec" in event["change"] or "remembered" not in event["change"]["status"]:
            continue
        world = replay(path, calls(events[:index]))
        with tempfile.TemporaryDirectory() as folder:
            Store.rebuild(Path(folder) / "store.db", [line for line in events[:index] if line["type"] == "store"], event["seq"] - 1)
            store = Store(Path(folder) / "store.db", lambda: world.sim.state.tick)
            written = store.get(event["kind"], event["name"])
            if written.kind == "Incident":
                incident, declaration = written, store.get("Declaration", written.status["resolved_by"])
            else:
                incident, declaration = store.get("Incident", written.spec["incident"]), written
            remember(memory, world.sim, identity["name"], identity["team"], lambda: None, incident, declaration)
            store.close()


def received(events: list[dict[str, Any]]) -> str:
    """What the investigators' models received before the branch, as masked: each one's first conversation, which the
    planner waits for."""
    result = next((event for event in reversed(events) if event["type"] == "result"), {})
    first = [conversations[0] for part, conversations in result.get("messages", {}).items() if part != "planner" and conversations]
    return "".join(model_input_text(ModelMessagesTypeAdapter.validate_python(conversation)) + "\n" for conversation in first)


def branch_case(source: Path, number: int, version: str, record: Path, build: Build | None = None) -> None:
    """One run of the planner of `version` from where `source`'s planner first planned, recorded to `record`. The
    recording starts with `source`'s lines up to there; its tokens and cost count only what runs after."""
    events = read_events(source)
    at = cut(events)
    if at is None:
        raise ValueError(f"{source.name}: its planner never planned, so there's nothing to branch from")
    prefix = events[:at]
    stored = [event for event in prefix if event["type"] == "store"]
    seq = stored[-1]["seq"] if stored else 0
    path = case_path(source)
    brief = Simulator(path).incident_brief()  # as the recorded run started
    tools = replay(path, calls(prefix), tools=partial(Holdable, hold=hold_file(record)))
    recording = Recording(record, tools)
    try:
        recording.carry_on([{**line, "run": number, "started": _now()} if line["type"] == "run" else line for line in prefix])
        recording.write("branch", source=f"{source.parent.name}/{source.name}", at=seq, planner=version)
        parts = (build or partial(model_parts, version=version))(path, recording.instrument)
        parts.callers = {event["step"]: event["part"] for event in prefix if event["type"] == "tool" and event["part"]}
        with tempfile.TemporaryDirectory() as folder:
            Store.rebuild(Path(folder) / "store.db", stored, seq)
            memory = MemoryStore(Path(folder) / "memory.db")
            memory_before(source, memory)
            memory.seed(tools.sim.scenario.memory_seed)
            end = tools.sim.agent_start_tick + tools.sim.scenario.watch_ticks
            reported, error = parts.run(tools, brief, memory, Path(folder), recording, end, tools.sim.scenario.crash or None)
            finish(path, tools, recording, parts, memory, reported, error, received(events))
    finally:
        recording.close()
        release(record)


def branch(
    record: Path, version: str, repeat: int, out: Path, model: str = "scripted", commit: str = "", build: Build | None = None, workers: int = WORKERS, proof: str | None = None
) -> None:
    """The planner of `version`, `repeat` times, from where `record`'s planner first planned, as a batch of its own in `out`.
    `build` makes the parts (by default, on the .env file's model); `proof` names the proof the batch is part of."""
    out.mkdir(parents=True, exist_ok=True)
    events = read_events(record)
    at = cut(events)
    stored = [event for event in events[:at] if event["type"] == "store"] if at is not None else []
    case = record.name.split(".")[0]
    numbers = range(1, repeat + 1)

    def one(number: int) -> None:
        target = out / f"{case}.{number}.jsonl"
        try:
            branch_case(record, number, version, target, build)
        except Exception as exception:  # Nothing to branch from, or the world diverged: still a result.
            failed(target, case, number, exception)

    run_jobs(
        out,
        one,
        numbers,
        version={"commit": commit, "design": "control-plane", "planner": version},
        branch={"from": f"{record.parent.name}/{record.name}", "at": stored[-1]["seq"] if stored else None},
        **({"proof": proof} if proof else {}),
        model=model,
        limits=limits(),
        cases=[case],
        repeat=repeat,
        workers=workers,
        planned=[f"{case}.{number}" for number in numbers],
    )


def launch(record: Path, version: str, repeat: int = REPEAT, commit: str | None = None) -> Path:
    """Start a branch of the planner of `version` as its own process on a copy of the commit (HEAD by default); returns its folder."""
    return start("evaluation.branch", ["--record", str(record.resolve()), "--version", version, "--repeat", str(repeat)], commit, suffix=f"-{version}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Branch the planner from a recorded run. The panel's Runs page starts this.")
    parser.add_argument("--record", type=Path, required=True, help="The recorded run to branch from.")
    parser.add_argument("--version", choices=VERSIONS, required=True, help="The planner's version.")
    parser.add_argument("--repeat", type=int, default=REPEAT, help="Runs of the branch.")
    parser.add_argument("--out", type=Path, required=True, help="The batch's folder.")
    parser.add_argument("--commit", required=True, help="The commit this copy of the code was taken from.")
    args = parser.parse_args()
    with launched(args.out):
        branch(args.record, args.version, args.repeat, args.out, default_model(), args.commit)


if __name__ == "__main__":
    main()
