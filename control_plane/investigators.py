"""The investigators as Pydantic AI agents: each reads the exchange through its view and drafts a finding citing its calls by step.

Admission vets each draft with the store's rules: the model gets the reasons and tries again, and its last draft is stored,
admitted or rejected. Code, not the model, decides what counts as evidence.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.capabilities import ProcessHistory
from pydantic_ai.exceptions import UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.usage import UsageLimits

from control_plane.admission import CLOSED, tickets_in
from control_plane.controllers import Investigate, Vet
from control_plane.mcp_gateway import NEEDS
from control_plane.objects import Limit, Text
from control_plane.store import Record
from control_plane.views import View, age, masked

RETRIES = 2
LIMITS = UsageLimits(request_limit=8)


class Draft(BaseModel):
    claim: Text = Field(min_length=1, description="What you found, with ids quoted exactly.")
    evidence: list[int] = Field(description="The step numbers of your own successful calls that the claim rests on.")


class PlannedWork(BaseModel):
    constraints: list[Limit] = Field(description="One per instance or component the work protects; none if it rules nothing out.")


@dataclass
class Seat:
    view: View
    vet: Vet
    incident: dict[str, Any] = field(default_factory=dict)
    draft: Draft | None = None  # the finding, once drafted, that the constraints join


def _call(ctx: RunContext[Seat], tool: str, **args: Any) -> dict[str, Any]:
    incident = ctx.deps.incident
    if args.get("component") in incident.get("instances", []):  # Matched exactly, an instance finds nothing, which reads as evidence.
        return {"error": f"{args['component']} is an instance: pass its component, {incident['component']}; each log line and per-instance reading names its instance"}
    result, step = ctx.deps.view.run(tool, **args)
    if tool == "check_link" and isinstance(result.get("error"), str) and incident.get("links"):
        result = {**result, "links": incident["links"]}
    return {"step": step, **result}


def recent_changes(ctx: RunContext[Seat]) -> dict[str, Any]:
    """Recent deploys and configuration changes on every component, newest first: each one's age and whether it's still active."""
    result = _call(ctx, "recent_changes")
    if "changes" in result:  # A date alone let models read a change from the day before as minutes old.
        now = ctx.deps.view.tick_of(result["step"])
        result["changes"] = [{**change, "age": age(now - change["at_tick"])} for change in result["changes"]]
    return result


def recall(ctx: RunContext[Seat], component: str) -> dict[str, Any]:
    """What earlier shifts of this team recorded about a component and the components it links to, newest first: each
    memory with its source, confidence, age and validity, the changes made on its subject since, and the state now of
    each change it names.

    Memory is history, not the current state: a live read decides what holds now.
    """
    if not ctx.deps.view.allows("recall"):
        return {"error": "this run has no memory store"}
    return _call(ctx, "recall", component=component)


def check_link(ctx: RunContext[Seat], source: str, target: str) -> dict[str, Any]:
    """The state of the link from one component to another: up, degraded or down."""
    return _call(ctx, "check_link", source=source, target=target)


def read_logs(ctx: RunContext[Seat], component: str, contains: str | None = None, level: str | None = None) -> dict[str, Any]:
    """A component's recent log lines; `contains` and `level` (for example WARN) filter them."""
    return _call(ctx, "read_logs", component=component, contains=contains, level=level, limit=20)


def read_metrics(ctx: RunContext[Seat], component: str, per_instance: bool = False) -> dict[str, Any]:
    """A component's recent metrics; `per_instance` adds each instance's memory, CPU and latency.

    An instance's latency is its own processing time; the component's also counts waits on its dependencies and its queue.
    """
    return _call(ctx, "read_metrics", component=component, per_instance=per_instance)


def list_runbooks(ctx: RunContext[Seat]) -> dict[str, Any]:
    """The runbooks, by name, and what each applies to."""
    return _call(ctx, "list_runbooks")


def read_runbook(ctx: RunContext[Seat], name: str) -> dict[str, Any]:
    """One runbook's text."""
    return _call(ctx, "read_runbook", name=name)


EVERY_INVESTIGATOR = (
    " You only read: you change nothing."
    " Every tool result carries its step number: cite the steps of your own successful calls that your claim rests on."
    " Make a few calls, about four, then answer with what you found, even if it is incomplete. Quote ids exactly."
)
AGENTS: dict[str, tuple[str, tuple[Callable[..., dict[str, Any]], ...]]] = {
    "changes-and-links": (
        "You investigate an incident at the Meridian Exchange for what changed and what is connected: recent deploys and "
        "configuration changes, the links between components, and the logs that tie them together. "
        "Give the state of each of the component's links, and say which change, if any, is active, its age, and what it "
        "broke: on the component, or on a component it links to." + EVERY_INVESTIGATOR,
        (recent_changes, check_link, read_logs),
    ),
    "instances-and-data": (
        "You investigate an incident at the Meridian Exchange for the health of the component and its instances. Read its "
        "metrics per instance and its runbook, and search the tickets for planned work or members' reports (a change id "
        "such as CHG-4490 is not a ticket): give each one's key, status, component and what it reports. Recall what earlier "
        "shifts recorded about the component, and say what each memory claims, its source, confidence and age, and "
        "whether your live reads or the changes since confirm it, contradict it or leave it open: memory is history, never "
        "the current state. Say which instance, if any, is unhealthy, and anything that limits what may be "
        "done, such as a maintenance window." + EVERY_INVESTIGATOR,
        (read_metrics, read_logs, list_runbooks, read_runbook, recall),
    ),
}


PLANNED_WORK = (
    "You read tickets for an incident at the Meridian Exchange, and some are planned work (issue type Change). For each, "
    "read it in full if you haven't, and give what it rules out: its key, the step of the read that showed it, each "
    "instance or component it protects, the actions it rules out there (restart_instance on an instance, restart_service "
    "on a component) and when its window ends today. Give none for work that rules nothing out. You only read: you "
    "change nothing."
)


def planned_work(view: View, component: str) -> list[str]:
    """The open planned-work tickets (issue type Change) on the component that the part's reads showed, by their fields."""
    shown = (ticket for call in view.calls() for ticket in tickets_in(call))
    return list(dict.fromkeys(ticket["key"] for ticket in shown if (ticket.get("issue_type"), ticket.get("component")) == ("Change", component) and ticket.get("status") not in CLOSED))


def look_for_planned_work(view: View, component: str) -> list[str]:
    """Planned work searched for by code, as the part's own read: a model's search can filter it out (one for "latency" missed MRX-4812)."""
    view.search_tickets(component=component)
    return planned_work(view, component)


def reads(name: str) -> list[str]:
    """What an investigator calls: its own tools, and the MCP tools the gateway grants it."""
    return [tool.__name__ for tool in AGENTS[name][1]] + [f"{server}.{tool}" for server, tools in NEEDS.get(name, {}).items() for tool in sorted(tools)]


def _retry_if_refused(ctx: RunContext[Seat], draft: Draft, constraints: list[Limit], refused: str) -> None:
    """Retry with admission's reasons; the last draft goes through, for the store to reject."""
    reasons = ctx.deps.vet(draft.claim, draft.evidence, constraints)
    if reasons and ctx.retry < ctx.max_retries:
        steps = ", ".join(map(str, ctx.deps.view.succeeded())) or "none yet"
        raise ModelRetry(f"Admission refuses {refused}: {'; '.join(reasons)}. Your successful calls so far: steps {steps}.")


async def _admissible(ctx: RunContext[Seat], draft: Draft) -> Draft:
    """Async so that it runs on the caller's thread, where the store's SQLite connection works (see planner.py)."""
    _retry_if_refused(ctx, draft, [], "this finding")
    return draft


async def _limits_admissible(ctx: RunContext[Seat], work: PlannedWork) -> PlannedWork:
    """The finding with these constraints."""
    _retry_if_refused(ctx, ctx.deps.draft, work.constraints, "these constraints")
    return work


def brief(incident: Record) -> str:
    spec = incident.spec
    lines = [f"Incident {incident.name} on {spec['component']}: {spec['summary']}"]
    if spec.get("instances"):
        lines.append(f"Its instances: {', '.join(spec['instances'])}. Tools take the component; each log line and per-instance reading names its instance.")
    if spec.get("links"):
        lines.append(f"Its links, as source->target: {', '.join(spec['links'])}.")
    return "\n".join(lines)


def investigator(name: str, model: Any, instrument: InstrumentationSettings | None = None) -> Investigate:
    """One investigator; `instrument` traces its runs and model requests (the runner records them)."""
    instructions, tools = AGENTS[name]

    def built(output_type: type[BaseModel], told: str, validator: Callable[..., Any]) -> Agent[Seat, Any]:
        agent = Agent(model, name=name, deps_type=Seat, output_type=output_type, instructions=told, tools=tools, retries={"output": RETRIES}, capabilities=[ProcessHistory(masked)])
        agent.instrument = instrument
        agent.output_validator(validator)
        return agent

    agent, reader = built(Draft, instructions, _admissible), built(PlannedWork, PLANNED_WORK, _limits_admissible)
    reads_tickets = "tickets" in NEEDS.get(name, {})

    def investigate(view: View, incident: Record, vet: Vet, question: str | None) -> tuple[str, list[int], list[Limit]]:
        """The finding; when the reads showed planned work on the component, the same reader then says what it rules out."""
        prompt = brief(incident) if question is None else f"{brief(incident)}\nThe planner asks you: {question}"
        seat = Seat(view, vet, incident.spec)
        try:
            found = agent.run_sync(prompt, deps=seat, toolsets=view.toolsets, usage_limits=LIMITS)
            seat.draft = found.output
            component = incident.spec["component"]
            planned = planned_work(view, component) or (look_for_planned_work(view, component) if reads_tickets else [])
            if not planned:
                return seat.draft.claim, seat.draft.evidence, []
            asked = f"Your reads showed planned work on {component}: {', '.join(planned)}. What does it rule out?"
            work = reader.run_sync(asked, deps=seat, toolsets=view.toolsets, message_history=found.all_messages(), usage_limits=LIMITS).output
        except (UnexpectedModelBehavior, UsageLimitExceeded) as error:
            return f"No finding: {error}", [], []
        return seat.draft.claim, seat.draft.evidence, work.constraints

    return investigate


def investigators(model: Any) -> dict[str, Investigate]:
    """Both investigators on one model, ready for Plane(investigators=...)."""
    return {name: investigator(name, model) for name in AGENTS}
