"""The planner as a Pydantic AI agent: from what the store holds about an incident, it declares a fix, asks a follow-up or escalates.

Admission vets each answer with the store's rules: the model gets the reasons and tries again, and its last draft is stored,
admitted or rejected.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext, ToolOutput
from pydantic_ai.capabilities import ProcessHistory
from pydantic_ai.exceptions import UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.usage import UsageLimits

from control_plane.controllers import QUESTIONS, Escalation, Outcome, Plan, VetOutcome, reasons_of
from control_plane.investigators import AGENTS, brief, reads
from control_plane.objects import Change, Condition, Declaration, Holds, Limit, Question, Text
from control_plane.store import Record
from control_plane.views import masked

RETRIES = 2
LIMITS = UsageLimits(request_limit=4)


TICKETS = "The keys of the open tickets the findings show describe this incident's own problem; none if none do."


class Fix(BaseModel):
    """Declare a fix: the changes to make, and what must then hold."""

    changes: list[Change] = Field(description="The fewest changes that remove the cause; none when nothing needs changing.")
    holds: Holds
    evidence: list[int] = Field(description="The steps of the findings the fix rests on.")
    summary: Text = Field(min_length=1, description="What to do and why, in one sentence, with ids quoted exactly.")
    tickets: list[str] = Field(description=TICKETS)
    keep: bool = Field(
        default=False,
        description="Only for a fix that restarts one instance, when a recall showed a fix that held on this component before "
        "(source tool, still valid): the fault came back. Code then restarts any of the component's instances that turns unhealthy.",
    )


class Ask(BaseModel):
    """Ask one investigator one follow-up question before deciding."""

    to: Literal[tuple(AGENTS)]
    text: Text = Field(min_length=1, description="The question, with ids quoted exactly.")
    tickets: list[str] = Field(description=TICKETS)


class Escalate(Escalation):
    """Hand the incident to people, with the gap: what's missing, or out of reach."""

    tickets: list[str] = Field(description=TICKETS)


Draft = Fix | Ask | Escalate
VetDraft = Callable[[Draft], list[str]]
KINDS = {Fix: "declaration", Ask: "question", Escalate: "escalation"}

READS = "; ".join(f"{name} calls {', '.join(reads(name))}" for name in AGENTS)
RECURRENCE = {
    "v1": "When a finding's recall shows a fix that held on this component before and the fault is back, set keep on a fix "
    "that restarts one instance, citing the recall's step: once it holds, the reconciler keeps each of the component's "
    "instances healthy before its alert, since the fault can come back on any of them.",
    "v2": "When a finding's recall shows a fix that held on this component before and the same fault is back, on any of its "
    "instances, set keep on a fix that restarts one instance, citing the recall's step. A fault back on another instance "
    "than the one the memory names is still the same fault come back, even when a finding reads the memory as about "
    "another instance: a change reaches every instance, so a leak a restart fixed on one can return on any. Once the fix "
    "holds, the reconciler keeps each of the component's instances healthy before its alert.",
}


def instructions(recurrence: str) -> str:
    return (
        "You plan the response to an incident at the Meridian Exchange. You see what the store holds about it: the "
        "investigators' findings, and what you declared or asked before. You change nothing yourself: once the on-call "
        "approves what you declare, the reconciler makes the changes and checks that the conditions hold.\n"
        "Answer with one of:\n"
        "- declare: the fewest changes that remove the cause, and the conditions that show it's gone. Prefer rolling back "
        "the change that caused it to a restart, and restarting one instance to the whole service. Declare when the "
        "findings tie a cause to the symptom: an active change made shortly before the symptom began, on the failing "
        "component or on the path that fails, is tied to it. A change on a component reaches all its instances, so it "
        "doesn't explain one instance whose own readings (memory, CPU, latency) fail while the others run it healthy: act "
        "on that instance instead. Log lines that name one instance don't single it out. "
        "The reconciler's hold checks the result, so doubts about the "
        "rest needn't stop you. Never declare a change that nothing in the findings connects to the symptom. When the "
        "findings show the component healthy now, as for an alert "
        "that outlived its cause, declare no changes, with the conditions that show it. When a declaration stalled because "
        "its conditions already held before any change, the exchange moved on since the findings (an instance that runs "
        "out of memory restarts itself, and a fault can end): don't declare that change again; declare no changes with the "
        "same conditions, to watch them hold, or ask an investigator to read again. Cite the steps of the findings it "
        "rests on; a rollback cites the step that showed the change. " + recurrence + "\n"
        f"- ask: one question to one investigator, when the findings leave the cause open or contradict each other, or "
        f"when a read the fix needs failed: asking again retries it. {READS}.\n"
        "- escalate: hand the incident to people, with the gap: what's missing, or out of your reach. A finding's "
        "constraints come from planned work: admission refuses any change they forbid until their window ends, so when they "
        "forbid the only fix, escalate, naming the ticket.\n"
        "In every answer, name in tickets the open tickets the findings show describe this incident's own problem: the "
        "same symptom on the same component, or a member's report of it. A ticket about another component, or another "
        "symptom on this one, is a different problem: leave it out, and leave out any you're unsure of. Code ties the "
        "incident to the tickets you name, or opens one for it when you name none, and reports the outcome there; drop a "
        "ticket in a later answer if the findings show it's a different problem.\n"
        "Quote ids exactly as the findings give them. A link condition names the link as source->target, and its state; "
        "a metric condition names a component or an instance, a metric, an op and a value. Take the values from a "
        "runbook's recovery criterion when a finding gives one."
    )


INSTRUCTIONS = {version: instructions(recurrence) for version, recurrence in RECURRENCE.items()}  # v2 differs only in when a fault counts as back


def situation(incident: Record, findings: list[Record], previous: list[Record]) -> str:
    """What the planner sees: the incident, its findings, and what it declared or asked before."""
    questions = [record for record in previous if record.kind == "Question"]
    lines = [brief(incident)]
    if incident.spec.get("symptoms"):
        clear = ", ".join(Condition.model_validate(symptom).describe() for symptom in incident.spec["symptoms"])
        lines.append(f"Its alerts clear when: {clear}. A fix's conditions must show each.")
    if "tickets" in incident.status:
        lines.append(f"Tickets you tied it to: {', '.join(incident.status['tickets']) or 'none'}.")
    lines += ["", "Findings:"]
    for finding in findings:
        asked = next((question for question in questions if finding.name.startswith(f"{question.name}/")), None)
        author = finding.spec["author"] + (f', answering "{asked.spec["text"]}"' if asked else "")
        if finding.phase == "admitted":
            lines.append(f"- {author} (steps {', '.join(map(str, finding.spec['evidence']))}): {finding.spec['claim']}")
            lines += [f"  Constraint: {Limit.model_validate(limit).describe()}: {limit['reason']}" for limit in finding.spec.get("constraints", [])]
        else:
            lines.append(f"- {author}: rejected by admission, {reasons_of(finding)}")
        if finding.status.get("failed"):
            lines.append("  Reads that failed: " + ", ".join(f"{call['tool']} at step {call['step']} ({call['error']})" for call in finding.status["failed"]))
    declared = [record for record in previous if record.kind == "Declaration"]
    lines += ["", "You declared before:" if declared else "You declared nothing before."]
    for record in declared:
        changes = ", ".join(f"{change['action']} {change['target']}" for change in record.spec["changes"]) or "no changes"
        lines.append(f"- {record.name}, {changes}: {record.phase}, {reasons_of(record)}")
    lines.append("You may still ask a question." if len(questions) < QUESTIONS else "You have no questions left: declare or escalate.")
    return "\n".join(lines)


async def _admissible(ctx: RunContext[VetDraft], output: Draft) -> Draft:
    """Retry with admission's reasons; the last draft goes through, for the store to reject. Async so that it runs on the
    caller's thread: Pydantic AI runs sync validators on a worker thread, and SQLite works only on the opening thread."""
    reasons = ctx.deps(output)
    if reasons and ctx.retry < ctx.max_retries:
        raise ModelRetry(f"Admission refuses this {KINDS[type(output)]}: {'; '.join(reasons)}.")
    return output


def planner(model: Any, instrument: InstrumentationSettings | None = None, version: str = "v1") -> Plan:
    """The planner of one version on one model, ready for Plane(plan=...); `instrument` traces its runs and model requests."""
    agent = Agent(
        model,
        name="planner",
        deps_type=VetDraft,
        output_type=[ToolOutput(Fix, name="declare"), ToolOutput(Ask, name="ask"), ToolOutput(Escalate, name="escalate")],
        instructions=INSTRUCTIONS[version],
        retries={"output": RETRIES},
        capabilities=[ProcessHistory(masked)],
    )
    agent.instrument = instrument
    agent.output_validator(_admissible)

    def plan(incident: Record, findings: list[Record], previous: list[Record], vet: VetOutcome) -> Outcome:
        def outcome(draft: Draft) -> Outcome:
            if isinstance(draft, Fix):
                return Declaration(incident=incident.name, **draft.model_dump())
            if isinstance(draft, Ask):
                return Question(incident=incident.name, **draft.model_dump())
            return Escalation(**draft.model_dump())

        try:
            output = agent.run_sync(situation(incident, findings, previous), deps=lambda draft: vet(outcome(draft)), usage_limits=LIMITS).output
        except (UnexpectedModelBehavior, UsageLimitExceeded) as error:
            return Escalation(gap=f"No plan: {error}", tickets=incident.status.get("tickets", []))
        return outcome(output)

    return plan
