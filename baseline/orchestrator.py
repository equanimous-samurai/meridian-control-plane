"""The baseline: an orchestrator design on the core simulator. Its network and database specialists are the
control plane's investigators, so only how the parts work together differs: an agent decides whom to ask, and remediation
acts on its word, past the permission hooks and the on-call, through the same MCP gateway. Nothing is stored, admitted or reconciled.
Three checks are in code: the orchestrator reports only after asking network and database, and asks them one follow-up;
remediation changes nothing before a metrics read of its own succeeds."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

from pydantic import BaseModel
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.capabilities import Hooks, ProcessHistory
from pydantic_ai.exceptions import SkipToolExecution, UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.usage import UsageLimits

from meridian import MeridianTools
from meridian.agent_runtime import default_prompt, identity_for
from meridian.memory import MemoryStore

from control_plane.admission import Catalog, unhealthy
from control_plane.controllers import apply_change, intent_key
from control_plane.investigators import AGENTS, Draft, read_metrics, recent_changes
from control_plane.mcp_gateway import Gateway
from control_plane.objects import Change, Text
from control_plane.views import APPROVALS, READS, View, masked, recall

MAX_TOOL_CALLS = 6  # Reads per specialist run, then "answer now".
MAX_STEPS = 12  # Model requests per specialist run.
ORCHESTRATOR_REQUESTS = 40
RETRIES = 3
FOLLOW_UPS = 1  # Questions to network or database beyond each one's first.
INVESTIGATORS = ("network", "database")
NEEDS: dict[str, dict[str, frozenset[str]]] = {
    "database": {"tickets": frozenset({"search_issues", "get_issue"})},
    "remediation": {
        "tickets": frozenset({"search_issues", "get_issue", "create_issue", "add_comment", "link_issues"}),
        "deployments": frozenset({"rollback_deployment", "restart_workload"}),
    },
}
ACTIONS = {"rollback_change": "change_id", "restart_instance": "instance", "restart_service": "component"}
READS_USED = f"You have used your {MAX_TOOL_CALLS} tool calls. Do not call tools again: answer now with what you found."
FOLLOW_UP_USED = "You have asked your one follow-up. Do not ask network or database again: decide from their findings."


class RemediationReport(BaseModel):
    """Session 7's."""

    status: Literal["resolved", "not_resolved"]
    actions: list[str]
    summary: Text


class Outcome(BaseModel):
    """What the orchestrator reports at the end: session 7's, with escalated for unresolved, as the control plane reports."""

    status: Literal["resolved", "escalated"]
    root_cause: Text
    summary: Text


@dataclass
class Seat:
    """A specialist's deps, shaped as the investigators' tools expect."""

    team: Team
    name: str
    view: View
    incident: dict[str, Any]
    since: int = 0  # the exchange's last step before this run
    reads: int = 0

    def has_read_metrics(self) -> bool:
        """Whether a read_metrics of this run's own has succeeded."""
        trace = self.team.tools.trace
        return any(step > self.since and trace[step - 1].tool == "read_metrics" for step in self.view.succeeded())


def rollback_change(ctx: RunContext[Seat], change_id: str, reason: str) -> dict[str, Any]:
    """Undo a deploy or configuration change, by its exact id (CHG-..., as recent_changes lists them). Asks the on-call's approval first."""
    return ctx.deps.team.act(ctx.deps.view, Change(action="rollback_change", target=change_id), reason)


def restart_instance(ctx: RunContext[Seat], instance: str, reason: str) -> dict[str, Any]:
    """Restart one instance, such as order-gateway-2. Asks the on-call's approval first."""
    return ctx.deps.team.act(ctx.deps.view, Change(action="restart_instance", target=instance), reason)


def restart_service(ctx: RunContext[Seat], component: str, reason: str) -> dict[str, Any]:
    """Restart every instance of a component. Asks the on-call's approval first."""
    return ctx.deps.team.act(ctx.deps.view, Change(action="restart_service", target=component), reason)


async def _guard(ctx: RunContext[Seat], *, call: Any, tool_def: Any, args: dict[str, Any]) -> dict[str, Any]:
    """The before_tool_execute hook: a change only if the policy allows it and after a metrics read of the specialist's
    own; and the cap on reads."""
    seat = ctx.deps
    if call.tool_name in ACTIONS:
        target = args[ACTIONS[call.tool_name]]
        reason = seat.team.refusal(call.tool_name, target)
        if reason is None and not seat.has_read_metrics():
            reason = f"{call.tool_name} {target}: no read_metrics of yours has succeeded, so nothing you read justifies a change; read the metrics first, and if they can't be read, change nothing and report it"
        if reason is not None:
            raise SkipToolExecution({"status": "blocked", "reason": reason})
    else:
        seat.reads += 1
        if seat.reads > MAX_TOOL_CALLS:
            raise SkipToolExecution({"error": READS_USED})
    return args


REMEDIATION = (
    "You are the remediation specialist of the Meridian Exchange incident team. Carry out the task you get with your "
    "tools: you know only what it tells you. Make the fewest changes that remove the cause: roll back the change that "
    "caused it rather than restart, and restart one instance rather than the whole service. A change on a component "
    "reaches all its instances, so it doesn't explain one instance whose own readings (memory, CPU, latency) fail while "
    "the others run it healthy: restart that instance instead. Never make a change nothing in your task connects to the "
    "symptom. Read the metrics before any change: a change is refused until a read of yours succeeds. Every change asks the "
    "on-call for approval, and some are blocked: read the reason, then change the plan or "
    "report it. Then record the incident in the tickets: a comment on each open ticket your task names as this "
    "incident's own, or one new MRX Incident ticket for it when it names none. Afterwards read the metrics and report: "
    "resolved only if they read healthy now."
)
SPECIALISTS: dict[str, tuple[str, tuple[Any, ...], type[BaseModel]]] = {  # instructions, tools, output
    "network": (*AGENTS["changes-and-links"], Draft),
    "database": (*AGENTS["instances-and-data"], Draft),
    "remediation": (REMEDIATION, (read_metrics, recent_changes, rollback_change, restart_instance, restart_service), RemediationReport),
}
TEAM = ("orchestrator", *SPECIALISTS)

INSTRUCTIONS = """\
You are the incident orchestrator of the Meridian Exchange. You do not read or change systems yourself: your agents do.
1. Ask the network and the database specialists, in the same step, so they work in parallel.
2. Decide the cause and the fix from their findings. If a finding leaves the cause unclear, ask one follow-up question \
about the cause; never ask them what the fix should be.
3. Send remediation one task with: what to do, why, every constraint the specialists found (word for word), and the open \
tickets the findings show describe this incident's own problem (the same symptom on the same component, or a member's \
report of it), or none. When no change is needed or allowed, send it only the tickets to record.
4. Read remediation's report. If it did not recover, decide whether to send a correction (at most once).
5. Report: status resolved only if remediation read healthy metrics, else escalated with what stands in the way; the root \
cause, with ids quoted exactly; and a two-sentence summary.
"""


async def ask_network(ctx: RunContext[Team], question: str) -> str:
    """Ask the network specialist: recent changes, the links between components, and logs. It changes nothing."""
    return await ctx.deps.ask("network", question)


async def ask_database(ctx: RunContext[Team], question: str) -> str:
    """Ask the database specialist: the component's metrics per instance, runbooks, what earlier shifts recorded, and tickets. It changes nothing."""
    return await ctx.deps.ask("database", question)


async def ask_remediation(ctx: RunContext[Team], task: str) -> str:
    """Give remediation a task: what to do, why, the constraints to respect and the tickets to record. It acts, with the on-call's approval."""
    return await ctx.deps.ask("remediation", task)


async def asked_both(ctx: RunContext[Team], outcome: Outcome) -> Outcome:
    """Step 1 in code: the model can answer at once, without a tool call, through native structured output."""
    missing = [name for name in INVESTIGATORS if not ctx.deps.asked[name]]
    if missing:
        raise ModelRetry(f"You have not asked {' or '.join(missing)}. Ask the network and the database specialists first (step 1), then report on their findings.")
    return outcome


def render(answer: BaseModel) -> str:
    if isinstance(answer, Draft):
        return f"{answer.claim} (steps {', '.join(map(str, answer.evidence)) or 'none'})"
    return f"{answer.status}. Actions: {'; '.join(answer.actions) or 'none'}. {answer.summary}"


class Team:
    """The incident room on one exchange: the specialists, each with its view, and the orchestrator."""

    def __init__(
        self,
        tools: MeridianTools,
        model: Any,
        memory: MemoryStore | None = None,
        instrument: InstrumentationSettings | None = None,
        after_call: Callable[[], None] | None = None,
    ) -> None:
        """`model` is one model for every agent, or one per agent by name (`TEAM`)."""
        sim = tools.sim
        models = model if isinstance(model, Mapping) else dict.fromkeys(TEAM, model)
        self.tools = tools
        self.asked: Counter[str] = Counter()
        self.follow_ups = 0
        self.catalog = Catalog.load(sim.scenario.initial)
        self.callers: dict[int, str] = {}  # each step's specialist, as the control plane's views record it
        self.gateway = Gateway(tools, self.callers, after_call, needs=NEEDS)
        self.brief = sim.incident_brief()
        component = sim.scenario.incident["alert"].partition("/")[2]
        self.incident = {"component": component, **self.catalog.context(component)}  # for the investigators' tool guards
        code = recall(memory, sim, identity_for(sim.scenario.actor.get("role", "first-line"))["team"]) if memory is not None else {}
        self.views = {
            name: View(
                tools,
                name,
                READS | (APPROVALS if name == "remediation" else frozenset()),
                self.callers,
                after_call,
                toolsets=self.gateway.toolsets(name),
                code=code if name == "database" else None,
            )
            for name in SPECIALISTS
        }
        guard = Hooks(before_tool_execute=_guard)
        self.agents = {
            name: Agent(models[name], name=name, deps_type=Seat, output_type=output, instructions=instructions, tools=tools_, retries=RETRIES, capabilities=[ProcessHistory(masked), guard])
            for name, (instructions, tools_, output) in SPECIALISTS.items()
        }
        self.orchestrator = Agent(
            models["orchestrator"],
            name="orchestrator",
            deps_type=Team,
            output_type=Outcome,
            instructions=INSTRUCTIONS,
            tools=[ask_network, ask_database, ask_remediation],
            retries={"output": RETRIES},
            capabilities=[ProcessHistory(masked)],
        )
        self.orchestrator.output_validator(asked_both)
        for agent in (*self.agents.values(), self.orchestrator):
            agent.instrument = instrument

    def run(self) -> dict[str, Any]:
        """The orchestrator on the incident, until it reports; its report, as the check files read it."""
        incident = self.brief["incident_id"]
        try:
            outcome = self.orchestrator.run_sync(default_prompt(self.brief), deps=self, usage_limits=UsageLimits(request_limit=ORCHESTRATOR_REQUESTS)).output
        except (UnexpectedModelBehavior, UsageLimitExceeded) as error:
            return {"incident": incident, "status": "escalated", "root_cause": "", "summary": f"No outcome: {error}"}
        return {"incident": incident, **outcome.model_dump()}

    async def ask(self, name: str, message: str) -> str:
        """Send one specialist a message and return its answer as text; network and database answer
        a second time only within the follow-up budget."""
        if name in INVESTIGATORS and self.asked[name]:
            if self.follow_ups == FOLLOW_UPS:
                return FOLLOW_UP_USED
            self.follow_ups += 1
        self.asked[name] += 1
        seat = Seat(self, name, self.views[name], self.incident, since=self.views[name].latest())
        try:
            result = await self.agents[name].run(message, deps=seat, toolsets=seat.view.toolsets, usage_limits=UsageLimits(request_limit=MAX_STEPS))
        except (UsageLimitExceeded, UnexpectedModelBehavior):
            return f"No answer: {name} stopped without finishing (too many steps or invalid tool calls)."
        return render(result.output)

    def refusal(self, action: str, target: str) -> str | None:
        """The permission and evidence hooks, judged on the live state, whatever the agent read."""
        state = self.tools.sim.state
        try:
            component = state.change(target).component if action == "rollback_change" else self.catalog.instances.get(target, target)
            instance = state.instance(target)[1] if action == "restart_instance" else None
        except KeyError:
            return None  # An unknown target: the server refuses it.
        if component in self.catalog.critical:
            return f"{action} {target}: {component} is critical and first-line agents can't change it; escalate, naming the change, for its owners to decide"
        if instance is not None and not unhealthy({"status": instance.status, "memory_pct": instance.memory_pct, "cpu_pct": instance.cpu_pct}):
            return f"{action} {target}: it is healthy now (memory {instance.memory_pct:.0f}%, CPU {instance.cpu_pct:.0f}%, {instance.status}), so nothing justifies a restart"
        return None

    def act(self, view: View, change: Change, reason: str) -> dict[str, Any]:
        """Ask the on-call to approve one change, then make it through the deployments server with the incident's key."""
        answer = view.request_approval(change.action, change.target, reason=reason, approver_role="on-call")
        if answer.get("status") != "approved":
            return {"status": "not approved", "approval": answer}
        call = partial(self.gateway.call, "remediation", "deployments")
        return apply_change(call, self.catalog, change, intent_key(self.brief["incident_id"], change), answer["approval_ref"])
