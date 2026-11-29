"""What the parts share through the store.

Each object has a spec, what should be, written once and checked by admission, and a status, what is, which the parts advance.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, Field, model_validator

Action = Literal["restart_instance", "restart_service", "rollback_change"]
Metric = Literal["latency_ms", "error_rate", "queue_depth", "cpu_pct", "memory_pct"]
Op = Literal["<", "<=", ">", ">=", "=="]
INSTANCE_METRICS = ("memory_pct", "cpu_pct", "latency_ms")


def _one_field(text: str) -> str:
    """Refuse text that runs on into the next field: told only that a field is missing, a model resends the same call."""
    if "<parameter name=" in text:
        raise ValueError("it holds another field's tag ('<parameter name='): your answer's fields ran together; end this text where it ends and give each field on its own")
    return text


Text = Annotated[str, AfterValidator(_one_field)]  # What a model writes freely, in its answer.


class Condition(BaseModel):
    """A check file's recovery condition, extended to one instance's metrics."""

    component: str | None = None
    instance: str | None = None
    metric: Metric | None = None
    op: Op | None = None
    value: float | None = None
    link: str | None = None
    state: Literal["up", "degraded", "down"] | None = None

    @model_validator(mode="after")
    def _one_subject(self) -> Condition:
        if self.link is not None:
            if self.state is None or self.component or self.instance or self.metric:
                raise ValueError("a link condition has only a link and a state")
        elif (self.component is None) == (self.instance is None) or self.metric is None or self.op is None or self.value is None:
            raise ValueError("a metric condition has a component or an instance, a metric, an op and a value")
        elif self.instance is not None and self.metric not in INSTANCE_METRICS:
            raise ValueError(f"an instance only reports {', '.join(INSTANCE_METRICS)}")
        return self

    def describe(self) -> str:
        if self.link is not None:
            return f"{self.link} {self.state}"
        return f"{self.instance or self.component} {self.metric} {self.op} {self.value:g}"

    def shows(self, bound: Condition) -> bool:
        """Whether this condition holding shows that `bound`, an upper bound on the same metric, holds too."""
        if (self.component, self.instance, self.metric) != (bound.component, bound.instance, bound.metric) or self.value is None:
            return False
        return (self.op == "<" and self.value <= bound.value) or (self.op == "<=" and self.value < bound.value)


class Holds(BaseModel):
    hold_ticks: int = Field(default=5, ge=1)
    conditions: list[Condition] = Field(min_length=1)


class Change(BaseModel):
    action: Action
    target: str

    def label(self) -> str:
        return f"{self.action} {self.target}"


class Incident(BaseModel):
    component: str
    summary: str
    alerts: list[str] = Field(default_factory=list)
    source: str | None = None
    instances: list[str] = Field(default_factory=list)
    links: list[str] = Field(default_factory=list)
    symptoms: list[Condition] = Field(default_factory=list, description="What must hold for each of its alerts to clear.")


class Limit(BaseModel):
    """What a planned-work ticket rules out, as the investigator who read it proposes it; code makes it a Constraint."""

    ticket: str = Field(description="The planned-work ticket's key, e.g. MRX-4790.")
    step: int = Field(description="The step of your successful call that showed the ticket.")
    target: str = Field(description="The instance or component the work protects.")
    forbids: list[Action] = Field(min_length=1, description="The actions the ticket rules out on that target.")
    until: str | None = Field(default=None, pattern=r"^([01]\d|2[0-3]):[0-5]\d$", description="When its window ends today, HH:MM; none if the ticket gives no end.")
    reason: Text = Field(min_length=1, description="What the ticket says, in one sentence.")

    def name(self) -> str:
        return f"{self.ticket}/{self.target}"

    def describe(self) -> str:
        return f"{self.ticket} forbids {', '.join(self.forbids)} on {self.target}" + (f" until {self.until}" if self.until else "")


class Finding(BaseModel):
    incident: str
    author: str
    claim: str = Field(min_length=1)
    evidence: list[int] = Field(description="Trace steps of the tool calls the claim rests on.")
    constraints: list[Limit] = Field(default_factory=list)


class Declaration(BaseModel):
    """The state the exchange must reach.

    A fix applies its changes once and is done when `holds` has held long enough.
    A standing declaration restarts an instance whenever that instance's condition fails, until it ends.
    A kept fix gets one once it holds, to keep every instance of its component healthy: the fault came back.
    """

    incident: str
    kind: Literal["fix", "standing"] = "fix"
    changes: list[Change] = Field(default_factory=list)
    keep: bool = Field(default=False, description="Once this fix holds, restart any instance of its component that turns unhealthy: memory shows the fault came back.")
    holds: Holds
    remedies: list[Change] = Field(default_factory=list)
    max_remedies: int = Field(default=3, ge=1)
    window_ticks: int = Field(default=300, ge=1)
    valid_until_tick: int | None = None
    evidence: list[int] = Field(default_factory=list)
    summary: str = ""
    tickets: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _shape(self) -> Declaration:
        if self.kind == "fix":
            if self.remedies:
                raise ValueError("a fix declaration has no remedies")
            return self
        if not self.remedies or self.changes or self.valid_until_tick is None:
            raise ValueError("a standing declaration has remedies and an end, and no one-off changes")
        restarted = {remedy.target for remedy in self.remedies if remedy.action == "restart_instance"}
        if len(restarted) != len(self.remedies) or any(condition.instance not in restarted for condition in self.holds.conditions):
            raise ValueError("a standing declaration restarts instances, each when its own conditions fail")
        return self

    def actions(self) -> list[Change]:
        return [*self.changes, *self.remedies]


class Question(BaseModel):
    """A follow-up from the planner to one investigator, which answers with a new finding."""

    incident: str
    to: str
    text: str = Field(min_length=1)
    tickets: list[str] = Field(default_factory=list)


class Tickets(BaseModel):
    """The open tickets the planner says describe an incident's problem; the tickets part ties the incident to them."""

    incident: str
    keys: list[str] = Field(default_factory=list)


class Approval(BaseModel):
    declaration: str
    role: str
    refs: dict[str, str] = Field(description="The approver's reference for each change, by change label.")
    valid_until_tick: int


class Constraint(BaseModel):
    target: str = Field(description="A component, an instance or a change id.")
    forbids: list[Action] = Field(min_length=1)
    reason: str
    until_tick: int | None = None
