"""What each part may call on the exchange and the team's memory: a part gets a view, never the tools, so the plane decides what it can do.

A view records which part made each call, so admission can tell whose calls a finding cites. `masked` takes personal data
out of every request to a model.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from functools import partial
from typing import Any

from pydantic_ai.messages import ModelMessage, ModelRequest

from meridian import MeridianTools, Simulator
from meridian.memory import MemoryRecord, MemoryStore
from meridian.tools import ToolCall

from control_plane.objects import Condition, Declaration
from control_plane.store import Record

_claiming = threading.Lock()

PERSONAL_DATA = (  # E-mails, accounts and phones.
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "[email]"),
    (re.compile(r"\bACC-\d{6}\b"), "[account]"),
    (re.compile(r"\+\d{1,3}(?: ?\d{2,4}){2,4}\b|\b\d{3} ?\d{3} ?\d{3}\b"), "[phone]"),
)


def mask_personal_data(value: Any) -> Any:
    """The personal-data guardrail, on every string in a value: a text, or a tool result's JSON."""
    if isinstance(value, str):
        for pattern, replacement in PERSONAL_DATA:
            value = pattern.sub(replacement, value)
        return value
    if isinstance(value, dict):
        return {key: mask_personal_data(item) for key, item in value.items()}
    if isinstance(value, list):
        return [mask_personal_data(item) for item in value]
    return value


def _masked_part(part: Any) -> Any:
    if not hasattr(part, "content"):  # A SpeechPart, from realtime sessions only.
        return part
    content = mask_personal_data(part.content)
    return part if content == part.content else replace(part, content=content)


def masked(messages: list[ModelMessage]) -> list[ModelMessage]:
    """Every request part masked, tool results, prompts and retries, for ProcessHistory: the history keeps what was sent."""
    return [replace(message, parts=[_masked_part(part) for part in message.parts]) if isinstance(message, ModelRequest) else message for message in messages]


def age(minutes: int) -> str:
    """A tick is a minute: "23 min", "4 h 10 min", "21 d 3 h"."""
    days, minutes = divmod(minutes, 24 * 60)
    hours, minutes = divmod(minutes, 60)
    if days:
        return f"{days} d {hours} h"
    return f"{hours} h {minutes} min" if hours else f"{minutes} min"


def tick_at(sim: Simulator, stamp: str) -> int:
    """A date and time ("2026-11-05 10:56") as a tick of this exchange's clock; an earlier day's is negative."""
    origin = datetime.strptime(sim.clock.timestamp(0), "%Y-%m-%d %H:%M")
    return int((datetime.strptime(stamp, "%Y-%m-%d %H:%M") - origin).total_seconds() // 60)


def changes_since(sim: Simulator, record: MemoryRecord) -> list[str]:
    """The changes made on a memory's subject after it was recorded, newest first."""
    made = {change.change_id: sim.clock.timestamp(change.at) for change in sim.state.changes if change.component == record.subject}
    return [f"{key} at {stamp}" for key, stamp in sorted(made.items(), key=lambda item: item[1], reverse=True) if stamp > record.created_at]


def remembered(memory: MemoryStore, sim: Simulator, team: str, component: str) -> dict[str, Any]:
    """The recall tool's result: the team's memories of a component and those it links to, each checked against changes since."""
    now = sim.clock.timestamp(sim.state.tick)
    changes = {change.change_id: change for change in sim.state.changes}
    subjects = {component} | {other for link in sim.state.links if component in link for other in link}
    records = sorted((record for subject in subjects for record in memory.search(subject=subject, team=team)), key=lambda record: record.created_at, reverse=True)
    memories = []
    for record in records:
        since = changes_since(sim, record)
        memories.append(
            {
                "memory_id": record.memory_id,
                "subject": record.subject,
                "kind": record.kind,
                "content": record.content,
                "source": f"{record.source_type}: {record.source_ref}, by {record.author}",
                "confidence": record.confidence,
                "recorded": f"{record.created_at}, {age(sim.state.tick - tick_at(sim, record.created_at))} ago",
                "valid": _validity(record, since, now),
                "changes_since": since,
                "changes_it_names_now": {key: "active" if changes[key].active else "rolled back" for key in re.findall(r"CHG-\d+", record.content) if key in changes},
            }
        )
    return {"component": component, "memories": memories, "note": "Memory is history, not the current state: a live read decides what holds now."}


def _validity(record: MemoryRecord, since: list[str], now: str) -> str:
    """A memory about a component holds until the next change on it, or until its own end, whichever comes first."""
    if record.valid_until is not None and record.valid_until <= now:
        return f"expired at {record.valid_until}"
    if since:
        return f"stale: {since[0]} came since, and a memory holds only until the next change on {record.subject}"
    end = f"until {record.valid_until}, or " if record.valid_until else "until "
    return f"{end}the next change on {record.subject}: none since"


def recall(memory: MemoryStore, sim: Simulator, team: str) -> dict[str, Callable[..., Any]]:
    """The code tools a view offers for the team's memory."""
    return {"recall": partial(remembered, memory, sim, team)}


def restore(memory: MemoryStore, sim: Simulator, team: str) -> list[tuple[MemoryRecord, Declaration]]:
    """Standing declarations recorded by code, unexpired and with no change on their component since, on this exchange's
    clock and without the evidence of the shift that made them, whose steps aren't this run's."""
    now = sim.clock.timestamp(sim.state.tick)
    kept = []
    for record in memory.search(kind="standing_declaration", team=team, source_types=["tool"]):
        if record.valid_until is None or record.valid_until <= now or changes_since(sim, record):
            continue
        try:
            kept.append((record, Declaration(**json.loads(record.content), kind="standing", valid_until_tick=tick_at(sim, record.valid_until))))
        except ValueError:  # Not a declaration: nothing to restore.
            pass
    return kept


def lesson(incident: Record, declaration: Record) -> str:
    """What a fix that held showed, from the store's structured fields only: no model's words, no ticket's text."""
    changes = ", ".join(f"{change['action']} {change['target']}" for change in declaration.spec["changes"]) or "no changes"
    held = ", ".join(f"{condition} read {value}" for condition, value in declaration.status.get("readings", {}).items())
    cleared = ", ".join(Condition.model_validate(symptom).describe() for symptom in incident.spec.get("symptoms", []))
    alerts = f"; its alerts clear at {cleared}" if cleared else ""
    return f"{incident.name} on {incident.spec['component']}: fixed by {changes}, which held {declaration.spec['holds']['hold_ticks']} ticks ({held}){alerts}."


def remember(memory: MemoryStore, sim: Simulator, author: str, team: str, after_write: Callable[[], None], incident: Record, declaration: Record) -> str:
    """Record once, as the team's tool-sourced memory, what a held fix showed or a standing declaration until its end; return its id.
    The declaration is its source, so a record written before a crash is found, not written again."""
    subject = incident.spec["component"]
    for record in memory.search(subject=subject, team=team, include_superseded=True, limit=100_000):
        if (record.source_ref, record.author) == (declaration.name, author):
            return record.memory_id
    if declaration.spec["kind"] == "standing":  # What a later shift needs to keep it in force.
        kept = json.dumps({key: declaration.spec[key] for key in ("incident", "remedies", "holds", "max_remedies", "window_ticks", "summary")})
        fields = {"kind": "standing_declaration", "content": kept, "valid_until": sim.clock.timestamp(declaration.spec["valid_until_tick"])}
    else:
        fields = {"kind": "incident_summary", "content": lesson(incident, declaration)}
    record = memory.add(**fields, subject=subject, source_type="tool", source_ref=declaration.name, author=author, team=team, created_at=sim.clock.timestamp(sim.state.tick), confidence=0.8)
    after_write()
    return record.memory_id


def claim(trace: list[ToolCall], callers: dict[int, str], tool: str, part: str) -> int:
    """Record a call just made as the part's and return its step: the latest call of that tool no part has claimed, since
    calls a model asks for together run at once and the trace's length can be another call's step."""
    with _claiming:
        step = next(call.step for call in reversed(trace) if call.tool == tool and call.step not in callers)
        callers[step] = part
    return step


READS = frozenset(
    {"read_alert", "list_alerts", "read_metrics", "read_logs", "check_link", "recent_changes", "exchange_status", "search_tickets", "read_ticket", "list_runbooks", "read_runbook", "action_status"}
)
WRITES = frozenset({"deployments.rollback_deployment", "deployments.restart_workload"})  # Only through the MCP gateway.
APPROVALS = frozenset({"request_approval"})


class Crash(Exception):
    """Stands in for the process dying, right after an operation completed."""


class Fuse:
    """Counts completed operations, tool calls and store writes, and raises Crash after the chosen one."""

    def __init__(self, at: int | None = None) -> None:
        self.at = at
        self.count = 0

    def __call__(self) -> None:
        self.count += 1
        if self.at is not None and self.count >= self.at:
            raise Crash(f"crashed after operation {self.count}")


class View:
    def __init__(
        self,
        tools: MeridianTools,
        part: str,
        allowed: frozenset[str],
        callers: dict[int, str],
        after_call: Callable[[], None] | None = None,
        toolsets: list[Any] | None = None,
        code: dict[str, Callable[..., Any]] | None = None,
    ) -> None:
        self._tools = tools
        self._part = part
        self._code = code or {}  # tools written in code, such as recall, traced like the exchange's
        self._allowed = allowed | frozenset(self._code)
        self._callers = callers
        self._after_call = after_call or (lambda: None)
        self.toolsets = toolsets or []  # the MCP tools the gateway granted this part, for a model to call
        self.last_step = 0

    def allows(self, name: str) -> bool:
        return name in self._allowed

    def _own(self) -> list[tuple[int, ToolCall]]:
        """This part's calls with their steps, the gateway's included."""
        return [(step, self._tools.trace[step - 1]) for step, part in sorted(self._callers.items()) if part == self._part]

    def succeeded(self) -> list[int]:
        return [step for step, call in self._own() if call.error is None]

    def latest(self) -> int:
        """The step of the exchange's latest call, whoever made it."""
        return len(self._tools.trace)

    def failures(self, since: int = 0) -> list[dict[str, Any]]:
        return [{"step": step, "tool": call.tool, "error": call.error} for step, call in self._own() if step > since and call.error is not None]

    def calls(self) -> list[ToolCall]:
        """This part's successful calls."""
        return [call for _, call in self._own() if call.error is None]

    def tick_of(self, step: int) -> int:
        """The exchange's tick when a step's call was made."""
        return self._tools.trace[step - 1].tick

    def __getattr__(self, name: str) -> Callable[..., Any]:
        if name.startswith("_") or name not in self._allowed:
            raise AttributeError(f"{name} is not allowed in this view")

        def call(*args: Any, **kwargs: Any) -> Any:
            result, self.last_step = self.run(name, *args, **kwargs)
            return result

        return call

    def run(self, tool: str, /, *args: Any, **kwargs: Any) -> tuple[Any, int]:
        """Call a tool and return its result with its own step, which stays right when calls run at once."""
        if tool.startswith("_") or tool not in self._allowed:
            raise AttributeError(f"{tool} is not allowed in this view")
        if tool in self._code:
            result = self._tools.record_call(tool, kwargs, partial(self._code[tool], *args, **kwargs))
        else:
            result = getattr(self._tools, tool)(*args, **kwargs)
        step = claim(self._tools.trace, self._callers, tool, self._part)
        self._after_call()
        return result, step
