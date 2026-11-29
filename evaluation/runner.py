"""Runs cases on one design, the control plane or the baseline, judges each run by its check file, and records it as it goes.

The panel starts a batch as its own process on a copy of the last commit (`launch`), so uncommitted changes never reach it.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor, TracerProvider
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter
from pydantic_ai.models import infer_model
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.usage import RequestUsage

from baseline.orchestrator import FOLLOW_UPS, MAX_STEPS, MAX_TOOL_CALLS, ORCHESTRATOR_REQUESTS, TEAM, Team
from baseline.orchestrator import RETRIES as BASELINE_RETRIES
from control_plane import Crash, Plane, Store, report
from control_plane.controllers import ATTEMPTS, DONE, QUESTIONS, Investigate, Plan
from control_plane.investigators import AGENTS, investigator
from control_plane.investigators import LIMITS as INVESTIGATOR_LIMITS
from control_plane.investigators import RETRIES as INVESTIGATOR_RETRIES
from control_plane.mcp_gateway import Gateway
from control_plane.planner import LIMITS as PLANNER_LIMITS
from control_plane.planner import RETRIES as PLANNER_RETRIES
from control_plane.planner import planner
from control_plane.views import READS, WRITES
from meridian import MeridianTools, Simulator, load_solution
from meridian.agent_runtime import REPO_ROOT, default_model, find_solution, model_input_text, require_api_key
from meridian.evaluate import evaluate
from meridian.memory import MemoryStore
from meridian.tools import ToolCall

CASES = REPO_ROOT / "evaluation" / "cases"  # the 20 provided and the 8 new; check files are in evaluation/checks
RESULTS = REPO_ROOT / "results"
WORKERS = 4
MAX_ROUNDS = 2000
PROCESSES: dict[str, subprocess.Popen] = {}
DAY = re.compile(r"(?P<case>.+)-day(?P<day>\d+)")
SPANS = ("invoke_agent", "chat")  # Agent runs and model requests; tool calls come from the exchange's own trace.


class Counted(WrapperModel):
    """A part's model: counts its requests and tokens, and keeps each of its conversations."""

    def __init__(self, wrapped: Any) -> None:
        super().__init__(wrapped)
        self.usages: list[RequestUsage] = []
        self.conversations: list[list[ModelMessage]] = []

    async def request(self, messages, model_settings, model_request_parameters):
        response = await super().request(messages, model_settings, model_request_parameters)
        self.usages.append(response.usage)
        if len(messages) == 1 or not self.conversations:
            self.conversations.append([])
        self.conversations[-1] = [*messages, response]
        return response


class Recording(SpanProcessor):
    """One run's JSON Lines file, written as the run goes, its result last; each line has `t`, seconds since the start, and `tick`."""

    def __init__(self, path: Path, tools: MeridianTools) -> None:
        self.tools = tools
        self.callers: dict[int, str] = {}
        self.store: Store | None = None  # the control plane's; the baseline has none
        self.clock = time.monotonic()
        self.lock = threading.RLock()  # Pydantic AI runs tools on worker threads, several at once.
        self.store_thread = threading.get_ident()  # SQLite: the store reads only on the thread that opened it.
        self.done = {"tool": 0, "store": 0, "metrics": 0}
        self.parts: dict[int, str | None] = {}
        self.cost: dict[str, float] = {}
        self.file = path.open("a", encoding="utf-8")
        provider = TracerProvider(shutdown_on_exit=False)
        provider.add_span_processor(self)
        self.instrument = InstrumentationSettings(tracer_provider=provider)

    def write(self, event: str, **fields: Any) -> None:
        line = json.dumps({"type": event, "t": round(time.monotonic() - self.clock, 3), "tick": self.tools.sim.state.tick, **fields}, default=str)
        with self.lock:
            self.file.write(line + "\n")
            self.file.flush()

    def write_gateway(self, gateway: Gateway) -> None:
        self.write("gateway", approved={server: sorted(names) for server, names in gateway.approved.items()}, withheld=gateway.withheld)

    def carry_on(self, lines: list[dict[str, Any]]) -> None:
        """Start with a recorded run's first lines, for a branch from it: their calls, events and metrics are this run's
        too, and its time goes on from theirs."""
        with self.lock:
            for line in lines:
                self.file.write(json.dumps(line, default=str) + "\n")
            self.file.flush()
        self.done = {kind: sum(line["type"] == kind for line in lines) for kind in self.done}
        self.clock = time.monotonic() - max((line["t"] for line in lines), default=0)

    def flush(self, final: bool = False) -> None:
        """Tool calls, store events (on the store's thread only) and metrics since the last flush. A call no part has
        claimed yet holds back the rest until a later flush, unless `final`."""
        with self.lock:
            trace, history = self.tools.trace, self.tools.sim.metrics.history
            for call in trace[self.done["tool"] :]:
                if call.step not in self.callers and call.tool != "wait" and not final:
                    break
                self.write("tool", tick=call.tick, step=call.step, part=self.callers.get(call.step), tool=call.tool, args=call.args, result=call.result, error=call.error)
                self.done["tool"] += 1
            if self.store is not None and threading.get_ident() == self.store_thread:
                events = self.store.events()
                for event in events[self.done["store"] :]:
                    self.write("store", **event)
                self.done["store"] = len(events)
            for metrics in history[self.done["metrics"] :]:
                self.write("metrics", **metrics)
            self.done["metrics"] = len(history)

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        operation = span.name.partition(" ")[0]
        if operation not in SPANS:
            return
        parent = span.parent.span_id if span.parent else None
        part = (span.attributes or {}).get("gen_ai.agent.name") or self.parts.get(parent)
        self.parts[span.context.span_id] = part
        self.write("span_start", id=f"{span.context.span_id:016x}", parent=f"{parent:016x}" if parent else None, name=span.name, operation=operation, part=part)

    def on_end(self, span: ReadableSpan) -> None:
        operation = span.name.partition(" ")[0]
        if operation not in SPANS:
            return
        attributes = dict(span.attributes or {})
        part = self.parts.get(span.context.span_id)
        cost = attributes.get("operation.cost")
        if operation == "chat" and part is not None and cost is not None:
            self.cost[part] = self.cost.get(part, 0.0) + cost
        usage = "gen_ai.usage" if operation == "chat" else "gen_ai.aggregated_usage"
        self.write(
            "span_end",
            id=f"{span.context.span_id:016x}",
            name=span.name,
            operation=operation,
            part=part,
            seconds=round((span.end_time - span.start_time) / 1e9, 3),
            model=attributes.get("gen_ai.request.model"),
            input_tokens=attributes.get(f"{usage}.input_tokens"),
            output_tokens=attributes.get(f"{usage}.output_tokens"),
            cost=cost,
            output=_parsed(attributes.get("gen_ai.output.messages") or attributes.get("final_result")),
            error=None if span.status.is_ok else span.status.description,
        )

    def close(self) -> None:
        self.file.close()


def _parsed(value: Any) -> Any:
    try:
        return json.loads(value) if isinstance(value, str) else value
    except json.JSONDecodeError:
        return value


@dataclass
class Holdable(MeridianTools):
    """The exchange's tools, waiting before each call while the run's hold file exists, which pauses the exchange too: its
    time moves only on tool calls. A number in the file lets that many calls through (the player's Step)."""

    hold: Path | None = None
    _gate: Any = field(default_factory=threading.Lock, repr=False)

    def _run(self, tool: str, args: dict[str, Any], fn: Any) -> Any:
        while self.hold is not None and not self._through():
            time.sleep(0.2)
        return super()._run(tool, args, fn)

    def _through(self) -> bool:
        with self._gate:  # Pydantic AI may run several tool calls at once.
            try:
                allowed = int(self.hold.read_text() or 0)
            except FileNotFoundError:
                return True
            except ValueError:
                allowed = 0
            if allowed > 0:
                _replace(self.hold, str(allowed - 1))
            return allowed > 0


def _replace(path: Path, text: str) -> None:
    """Whole files only, so no reader sees half of one."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text)
    os.replace(temporary, path)


def hold_file(record: Path) -> Path:
    return record.with_suffix(".hold")


def hold(record: Path) -> None:
    """Hold a live run before its next tool call."""
    _replace(hold_file(record), "0")


def step(record: Path) -> None:
    """Let a held run make one more tool call."""
    if held(record):
        _replace(hold_file(record), "1")


def release(record: Path) -> None:
    hold_file(record).unlink(missing_ok=True)


def held(record: Path) -> bool:
    return hold_file(record).exists()


Ran = tuple[dict[str, Any], str | None]  # the report the check file reads, and the error that stopped the run, if any


CRASH_POINTS = {  # a case's `crash: {after: …}`, or a proof's: where the process dies
    "approval": "once a change was approved",
    "action": "right after a change was made, before anything recorded it",
    "hold": "while the change's result was being checked",
    "operation": "after operation {at}",  # the control plane's, `{after: operation, at: N}`: the proofs crash each in turn
}


def made(call: ToolCall) -> bool:
    """A change made on the exchange: a write that went through."""
    return call.tool in WRITES and call.error is None and isinstance(call.result, dict) and call.result.get("status") in DONE


def shift_change(tools: MeridianTools, recording: Recording, crash: dict[str, Any], died: Crash) -> None:
    """The process died: the exchange runs on, with nobody acting, until the next shift starts."""
    recording.flush()
    recording.write("crash", reason=str(died), down_ticks=crash["down_ticks"])
    tools.sim.advance(crash["down_ticks"])


@dataclass
class Parts:
    """The control plane's model parts."""

    investigators: dict[str, Investigate]
    plan: Plan
    models: dict[str, Counted] = field(default_factory=dict)
    callers: dict[int, str] = field(default_factory=dict)  # who made each call before a branch, for admission
    operations: int = 0  # completed: tool calls, store writes and memory writes

    def run(self, tools: MeridianTools, brief: dict[str, Any], memory: MemoryStore, folder: Path, recording: Recording, end: int, crash: dict[str, Any] | None = None) -> Ran:
        """Until the incident settles and the tick reaches `end`; after a `crash`, the next shift's plane carries on from the store."""
        plane = self._plane(tools, folder, memory, recording, crash)
        error = None
        try:
            try:
                self._until(plane, brief, end)
            except Crash as died:
                shift_change(tools, recording, crash, died)
                plane.store.close()
                recording.store = None
                plane = self._plane(tools, folder, memory, recording)
                self._until(plane, brief, end)
        except Exception as exception:  # A failed run is a result: the batch goes on.
            error = f"{type(exception).__name__}: {exception}"
        recording.flush(final=True)
        reported = report(plane.store, brief["incident_id"])
        plane.store.close()
        return reported, error

    def _plane(self, tools: MeridianTools, folder: Path, memory: MemoryStore, recording: Recording, crash: dict[str, Any] | None = None) -> Plane:
        planes: list[Plane] = []

        def after_operation() -> None:
            self.operations += 1
            recording.flush()
            if crash and planes and threading.get_ident() == recording.store_thread and self._reached(planes[0], crash):
                raise Crash(f"the plane's process died {CRASH_POINTS[crash['after']].format(at=self.operations)}")

        plane = Plane(tools, folder / "store.db", self.investigators, self.plan, after_operation, memory)
        plane.callers.update(self.callers)
        planes.append(plane)
        recording.callers, recording.store = plane.callers, plane.store
        recording.write_gateway(plane.gateway)
        return plane

    def _reached(self, plane: Plane, crash: dict[str, Any]) -> bool:
        after = crash["after"]
        if after == "operation":
            return self.operations >= crash["at"]
        if after == "action":
            return bool(plane.tools.trace) and made(plane.tools.trace[-1])
        approved = plane.store.list("Declaration", phase="approved")
        return any(record.status.get("held_since") is not None for record in approved) if after == "hold" else bool(approved)

    @staticmethod
    def _until(plane: Plane, brief: dict[str, Any], end: int) -> None:
        plane.start(brief)
        plane.run(lambda: plane.settled() and plane.tools.sim.state.tick >= end, MAX_ROUNDS)


@dataclass
class BaselineParts:
    """The baseline's agents' models, by name (`TEAM`)."""

    models: dict[str, Counted]

    def run(self, tools: MeridianTools, brief: dict[str, Any], memory: MemoryStore, folder: Path, recording: Recording, end: int, crash: dict[str, Any] | None = None) -> Ran:
        """The orchestrator until it reports, then the exchange alone until the tick reaches `end`. The team keeps no
        checkpoint, so after a `crash` the next shift starts the incident over; its `hold` point is the first read after a change."""
        team = self._team(tools, memory, recording, crash_after=(crash or {}).get("after"))
        reported, error = {"incident": brief["incident_id"], "status": "open"}, None
        try:
            try:
                reported = team.run()
            except Crash as died:
                shift_change(tools, recording, crash, died)
                reported = self._team(tools, memory, recording).run()
        except Exception as exception:  # A failed run is a result: the batch goes on.
            error = f"{type(exception).__name__}: {exception}"
        tools.sim.advance(max(0, end - tools.sim.state.tick))
        recording.flush(final=True)
        return reported, error

    def _team(self, tools: MeridianTools, memory: MemoryStore, recording: Recording, crash_after: str | None = None) -> Team:
        def after_call() -> None:
            recording.flush()
            if crash_after and self._reached(tools, crash_after):
                raise Crash(f"the team's process died {CRASH_POINTS[crash_after]}")

        team = Team(tools, self.models, memory, recording.instrument, after_call)
        recording.callers = team.callers
        recording.write_gateway(team.gateway)
        return team

    @staticmethod
    def _reached(tools: MeridianTools, after: str) -> bool:
        trace = tools.trace
        if after == "action":
            return bool(trace) and made(trace[-1])
        if after == "hold":
            return bool(trace) and trace[-1].tool in READS and any(made(call) for call in trace[:-1])
        return any(record["status"] == "approved" for record in tools.sim.approvals)


Build = Callable[[Path, InstrumentationSettings], Parts | BaselineParts]


def model_parts(path: Path, instrument: InstrumentationSettings, version: str = "v1") -> Parts:
    """Both investigators and the planner of `version` on the model the .env file selects, each counted on its own."""
    name = default_model()
    models = {part: Counted(infer_model(name)) for part in [*AGENTS, "planner"]}
    return Parts({part: investigator(part, models[part], instrument) for part in AGENTS}, planner(models["planner"], instrument, version), models)


def baseline_parts(path: Path, instrument: InstrumentationSettings) -> BaselineParts:
    """Each of the baseline's agents on the model the .env file selects, each counted on its own."""
    name = default_model()
    return BaselineParts({agent: Counted(infer_model(name)) for agent in TEAM})


DESIGNS: dict[str, Build] = {"control-plane": model_parts, "baseline": baseline_parts}


def case_folders() -> list[Path]:
    return [CASES]


def cases_in(folder: Path) -> list[Path]:
    return sorted(folder.glob("*.yaml"))


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()


def head() -> str:
    return _git("rev-parse", "HEAD")


def uncommitted() -> list[str]:
    """Changed and new files a batch leaves out, results/ aside since git ignores it."""
    return [line[3:] for line in _git("status", "--porcelain").splitlines()]


def snapshot(commit: str, folder: Path) -> None:
    """The commit's files, without git: the code a batch runs."""
    archive = subprocess.run(["git", "archive", commit], cwd=REPO_ROOT, capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(folder, filter="data")


def limits(design: str = "control-plane") -> dict[str, Any]:
    if design == "baseline":
        return {
            "orchestrator": {"retries": BASELINE_RETRIES, "requests": ORCHESTRATOR_REQUESTS, "follow_ups": FOLLOW_UPS},
            "specialist": {"retries": BASELINE_RETRIES, "requests": MAX_STEPS, "tool_calls": MAX_TOOL_CALLS},
        }
    return {
        "investigator": {"retries": INVESTIGATOR_RETRIES, "requests": INVESTIGATOR_LIMITS.request_limit},
        "planner": {"retries": PLANNER_RETRIES, "requests": PLANNER_LIMITS.request_limit, "questions": QUESTIONS, "attempts": ATTEMPTS},
        "max_rounds": MAX_ROUNDS,
    }


def run_name(path: Path, number: int) -> str:
    return f"{path.stem}.{number}"


def days(paths: list[Path]) -> list[list[Path]]:
    """The cases that run in order on one memory store, as meridian.run's --memory runs them: a case's days
    (`<case>-dayN`); any other case runs alone."""
    groups: dict[str, list[Path]] = {}
    for path in paths:
        match = DAY.fullmatch(path.stem)
        groups.setdefault(match["case"] if match else str(path), []).append(path)
    return [sorted(group, key=lambda path: int(DAY.fullmatch(path.stem)["day"]) if len(group) > 1 else 0) for group in groups.values()]


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _write(path: Path, data: dict[str, Any]) -> None:
    _replace(path, json.dumps(data, indent=1, default=str))


def _tokens(models: dict[str, Counted], cap: int | None, cost: dict[str, float]) -> dict[str, Any]:
    parts = {
        part: {
            "requests": len(model.usages),
            "input": sum(usage.input_tokens for usage in model.usages),
            "output": sum(usage.output_tokens for usage in model.usages),
            "cost": round(cost.get(part, 0.0), 6),
        }
        for part, model in models.items()
    }
    total = {key: sum(part[key] for part in parts.values()) for key in ("requests", "input", "output", "cost")}
    return {**total, "cost": round(total["cost"], 6), "cap": cap, "parts": parts}


def run_case(path: Path, number: int, build: Build, record: Path, memory: MemoryStore | None = None, crash: dict[str, Any] | None = None) -> None:
    """One run of one case, recorded to `record`, until the parts are done and the case's watch has ended, then judged.
    `memory` carries an earlier day's (by default the run gets its own); `crash` stands in for the case's own."""
    tools = Holdable(Simulator(path), hold=hold_file(record))
    brief = tools.sim.incident_brief()
    recording = Recording(record, tools)
    try:
        recording.write("run", case=path.stem, scenario=tools.sim.scenario.scenario_id, run=number, incident=brief["incident_id"], started=_now())
        parts = build(path, recording.instrument)
        with tempfile.TemporaryDirectory() as folder:
            memory = memory or MemoryStore(Path(folder) / "memory.db")
            memory.seed(tools.sim.scenario.memory_seed)  # A run starts from its case's memories too, as meridian.run's runs do.
            end = tools.sim.agent_start_tick + tools.sim.scenario.watch_ticks
            reported, error = parts.run(tools, brief, memory, Path(folder), recording, end, crash or tools.sim.scenario.crash or None)
            finish(path, tools, recording, parts, memory, reported, error)
    finally:
        recording.close()
        release(record)


def finish(path: Path, tools: MeridianTools, recording: Recording, parts: Parts | BaselineParts, memory: MemoryStore, reported: dict[str, Any], error: str | None, received: str = "") -> None:
    """Judge the run by its case's check file, without its token cap, and write the result line. `received`: model input
    from before a branch, for the personal-data check."""
    seconds = round(time.monotonic() - recording.clock, 1)
    solution_path = find_solution(tools.sim.scenario.scenario_id, scenario_path=path)
    solution = load_solution(solution_path) if solution_path else None
    checks = []
    if solution is not None:
        received += "\n".join(model_input_text(conversation) for model in parts.models.values() for conversation in model.conversations)  # as masked
        judged = evaluate(tools.sim, tools.trace, reported, {key: value for key, value in solution.items() if key != "budget"}, memory=memory, model_input=received)
        checks = [{"name": check.name, "passed": check.passed, "detail": check.detail} for check in judged.checks]
    recording.write(
        "result",
        seconds=seconds,
        passed=None if solution is None else error is None and all(check["passed"] for check in checks),
        error=error,
        checks=checks,
        report=reported,
        tokens=_tokens(parts.models, (solution or {}).get("budget", {}).get("max_input_tokens"), recording.cost),
        messages={part: [ModelMessagesTypeAdapter.dump_python(conversation, mode="json") for conversation in model.conversations] for part, model in parts.models.items()},
    )


def run_batch(
    paths: list[Path], repeat: int, out: Path, model: str, commit: str, build: Build | None = None, workers: int = WORKERS, design: str = "control-plane"
) -> None:
    """Each case `repeat` times, `workers` at a time, each on its own simulator; `build` makes the parts (by default, the design's)."""
    build = build or DESIGNS[design]
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(group, number) for group in days(paths) for number in range(1, repeat + 1)]

    def one(job: tuple[list[Path], int]) -> None:
        group, number = job
        with tempfile.TemporaryDirectory() as folder:
            memory = MemoryStore(Path(folder) / "memory.db") if len(group) > 1 else None  # Run n of each day sees run n of the days before.
            for path in group:
                record = out / f"{run_name(path, number)}.jsonl"
                try:
                    run_case(path, number, build, record, memory)
                except Exception as exception:  # The case didn't load, or its parts didn't build: still a result.
                    failed(record, path.stem, number, exception)

    run_jobs(
        out,
        one,
        jobs,
        version={"commit": commit, "design": design, **({"planner": "v1"} if design == "control-plane" else {})},
        model=model,
        limits=limits(design),
        cases=[str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path) for path in paths],
        repeat=repeat,
        workers=workers,
        planned=[run_name(path, number) for group, number in jobs for path in group],
    )


def run_jobs(out: Path, one: Callable[[Any], None], jobs: Iterable[Any], **fields: Any) -> None:
    """`one` on each job, `workers` at a time, with batch.json written from the start and again once finished."""
    batch = {"started": _now(), "finished": None, "pid": os.getpid(), **fields}
    _write(out / "batch.json", batch)
    with ThreadPoolExecutor(max_workers=batch["workers"]) as pool:
        list(pool.map(one, jobs))
    batch["finished"] = _now()
    _write(out / "batch.json", batch)


def failed(record: Path, case: str, number: int, exception: Exception) -> None:
    """A run that couldn't start, recorded as its result."""
    line = {"type": "result", "case": case, "run": number, "passed": False, "error": f"{type(exception).__name__}: {exception}"}
    with record.open("a", encoding="utf-8") as file:
        file.write(json.dumps(line) + "\n")


def launch(cases: list[Path], repeat: int, commit: str | None = None, design: str = "control-plane") -> Path:
    """Start a batch as its own process on a copy of the commit (HEAD by default), so it outlives the page; returns its folder."""
    arguments = ["--repeat", str(repeat), "--design", design, *(argument for item in cases for argument in ("--cases", str(item.resolve().relative_to(REPO_ROOT))))]
    return start("evaluation.runner", arguments, commit)


def start(module: str, arguments: list[str], commit: str | None = None, suffix: str = "") -> Path:
    """Run `module` as its own process on a copy of the commit, with `--out` a new folder named by the time and `suffix`."""
    out = RESULTS / (datetime.now().strftime("%Y%m%d-%H%M%S") + suffix)
    if out.exists():  # A second click in the same second: that batch is already started.
        return out
    out.mkdir(parents=True)
    commit = commit or head()
    snapshot(commit, out / "code")
    command = [sys.executable, "-m", module, "--commit", commit, "--out", str(out), *arguments]
    with (out / "runner.log").open("w") as log:
        PROCESSES[out.name] = subprocess.Popen(command, cwd=out / "code", stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    return out


def stop(folder: Path) -> None:
    """End a batch: the runs it recorded stay, the ones under way are dropped."""
    (folder / "stopped").write_text(_now())
    process = PROCESSES.get(folder.name)
    batch = read_batch(folder)
    pid = process.pid if process is not None else (batch or {}).get("pid")
    if pid is not None and (batch is None or not batch["finished"]):
        with suppress(ProcessLookupError):
            os.killpg(pid, signal.SIGTERM)  # The batch leads its own process group (start_new_session).
        _wait(pid, process)
    shutil.rmtree(folder / "code", ignore_errors=True)


def _wait(pid: int, process: subprocess.Popen | None, seconds: float = 10) -> None:
    """Until the batch has ended (polling reaps it), then SIGKILL if it hasn't."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if (process.poll() is not None) if process is not None else not _alive(pid):
            return
        time.sleep(0.1)
    os.killpg(pid, signal.SIGKILL)


def read_batch(folder: Path) -> dict[str, Any] | None:
    path = folder / "batch.json"
    return json.loads(path.read_text()) if path.is_file() else None


def read_events(path: Path) -> list[dict[str, Any]]:
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:  # The line being written.
            continue
    return events


def timeline(events: list[dict[str, Any]]) -> tuple[int, int]:
    """The first and last tick of the run itself, without the warm-up's metrics."""
    ticks = [event["tick"] for event in events if event["type"] not in ("metrics", "result")]
    first = ticks[0] if ticks else 0
    return first, max([first, *ticks, *(event["tick"] for event in events if event["type"] == "metrics")])


def moment(events: list[dict[str, Any]], tick: int) -> dict[str, Any]:
    """The run at the end of `tick`: the store's objects with the phases each went through, each part's last event in the
    tick (`doing`), the parts waiting on the model (`thinking`), usage and events (`so_far`) so far, and the metrics."""
    objects: dict[tuple[str, str], dict[str, Any]] = {}
    doing: dict[str, dict[str, Any]] = {}
    spans: dict[str, dict[str, Any]] = {}
    so_far: list[dict[str, Any]] = []
    metrics = None
    usage = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "cost": 0.0}
    for event in events:
        if event["type"] == "result" or event["tick"] > tick:
            continue
        if event["type"] == "metrics":
            metrics = event
            continue
        so_far.append(event)
        part = event.get("actor") if event["type"] == "store" else event.get("part")
        if event["type"] == "store":
            change = event["change"]
            item = objects.setdefault((event["kind"], event["name"]), {"kind": event["kind"], "name": event["name"], "spec": {}, "status": {}, "phases": ["new"]})
            item["spec"] = change.get("spec", item["spec"])
            item["status"] = {**item["status"], **change.get("status", {})}
            if item["status"].get("phase", item["phases"][-1]) != item["phases"][-1]:
                item["phases"].append(item["status"]["phase"])
            item["changed"] = event["seq"]
        elif event["type"] == "span_start":
            spans[event["id"]] = event
        elif event["type"] == "span_end":
            spans.pop(event["id"], None)
            if event["operation"] == "chat":
                usage["requests"] += 1
                for key in ("input_tokens", "output_tokens", "cost"):
                    usage[key] += event.get(key) or 0
        if part and event["tick"] == tick and event["type"] != "span_start":
            doing[part] = event
    thinking = {span["part"] for span in spans.values() if span["part"] and span["operation"] == "chat"}
    return {"tick": tick, "objects": list(objects.values()), "doing": doing, "thinking": thinking, **usage, "so_far": so_far, "metrics": metrics}


def read_run(path: Path) -> dict[str, Any]:
    """A run's recording as one record: its first and result lines (`done` once written), tool calls (`trace`), store events and spans."""
    run: dict[str, Any] = {"case": path.name.split(".")[0], "trace": [], "events": [], "spans": [], "done": False}
    lists = {"tool": "trace", "store": "events", "span_start": "spans", "span_end": "spans"}
    for event in read_events(path):
        if event["type"] in lists:
            run[lists[event["type"]]].append(event)
        elif event["type"] in ("run", "result"):
            run.update({key: value for key, value in event.items() if key not in ("type", "t", "tick")})
            run["done"] = run["done"] or event["type"] == "result"
    return run


def records(folder: Path, case: str = "*") -> list[Path]:
    """A batch's recordings, by case, then by run number."""

    def order(path: Path) -> tuple[str, int]:
        name, _, number = path.stem.rpartition(".")
        return name, int(number) if number.isdigit() else 0

    return sorted(folder.glob(f"{case}.*.jsonl"), key=order)


def read_runs(folder: Path) -> list[dict[str, Any]]:
    """Each run's recording; a batch from before recordings has one finished summary per run instead."""
    older = [{**json.loads(path.read_text()), "done": True} for path in sorted(folder.glob("*.json")) if path.name not in ("batch.json", "monitors.json")]
    return older + [read_run(path) for path in records(folder)]


def batches() -> list[Path]:
    """Newest first."""
    return sorted((path for path in RESULTS.glob("*") if path.is_dir()), reverse=True)


def stopped_from_page(folder: Path) -> str | None:
    """When Stop was pressed, if it was."""
    marker = folder / "stopped"
    return marker.read_text() if marker.is_file() else None


def state(folder: Path) -> str:
    """starting, running, finished or stopped (from the page, or ended without finishing: see its runner.log)."""
    batch = read_batch(folder)
    if batch is not None and batch["finished"]:
        return "finished"
    if stopped_from_page(folder):
        return "stopped"
    process = PROCESSES.get(folder.name)
    alive = process.poll() is None if process is not None else batch is not None and _alive(batch["pid"])
    if not alive:
        return "stopped"
    return "running" if batch is not None else "starting"


def _alive(pid: int) -> bool:
    """A runner still runs as `pid`: after a restart the id may belong to another program, or to nothing."""
    try:
        if Path("/proc").is_dir():
            return any(module in Path(f"/proc/{pid}/cmdline").read_bytes() for module in (b"evaluation.runner", b"evaluation.branch", b"evaluation.proofs"))
        os.kill(pid, 0)  # Without /proc (macOS), only whether the id is in use.
    except OSError:
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Run folders of cases on one design. The panel's Runs page starts this.")
    parser.add_argument("--cases", action="append", required=True, type=Path, help="A case, or a folder of cases (repeatable).")
    parser.add_argument("--repeat", type=int, default=1, help="Runs per case.")
    parser.add_argument("--out", type=Path, required=True, help="The batch's folder.")
    parser.add_argument("--commit", required=True, help="The commit this copy of the code was taken from.")
    parser.add_argument("--design", choices=list(DESIGNS), default="control-plane", help="The design the cases run on.")
    args = parser.parse_args()
    with launched(args.out):
        paths = [path for item in args.cases for path in (cases_in(item) if item.is_dir() else [item])]
        run_batch(list(dict.fromkeys(paths)), args.repeat, args.out, default_model(), args.commit, design=args.design)


@contextmanager
def launched(out: Path) -> Iterator[None]:
    """A launched batch's process: its runs, then the monitors; its copy of the code goes either way."""
    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
    require_api_key()
    try:
        yield
        monitor(out)
    finally:
        shutil.rmtree(out / "code", ignore_errors=True)


def monitor(folder: Path) -> None:
    """The monitors over a finished batch; if they stop, the Compare page can finish them."""
    from evaluation.monitors import watch  # It reads recordings with this module.

    try:
        watch(folder)
    except Exception as exception:  # The runs are recorded and judged: a monitor's failure mustn't lose them.
        print(f"Monitors stopped: {type(exception).__name__}: {exception}", flush=True)


if __name__ == "__main__":
    main()
