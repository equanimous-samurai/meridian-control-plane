"""Monitors: code that reads every recorded run for failures that raise no error. A lost fact
needs judgment: code lists the reported ids nothing downstream carries, and a model, the trace analyst, says
whether dropping each lost what the next step needed. Each run is judged once, into the batch's `monitors.json`."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.capabilities import ProcessHistory
from pydantic_ai.exceptions import UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.models import infer_model

from control_plane.admission import Catalog
from control_plane.objects import Text
from control_plane.views import masked
from evaluation.runner import _write, read_run
from meridian.agent_runtime import default_model
from meridian.evaluate import claims_recovery

LOOP = 3  # the same call by one part, with nothing changed between
REPEATS = 3  # calls repeating earlier ones; one or two overlapping reads are normal
WRITES = ("deployments.rollback_deployment", "deployments.restart_workload")
READS = ("read_metrics", "check_link", "exchange_status")
SPECIALISTS = ("ask_network", "ask_database")
IDS = re.compile(r"\b(?:CHG|MRX|MEM)-\d+\b|\b(?:" + "|".join(sorted(map(re.escape, Catalog.load().instances), key=len, reverse=True)) + r")\b")
MONITORS = {
    "loops": "Loops",
    "repeated_work": "Repeated work",
    "unverified_success": "Unverified success",
    "lost_facts": "Lost facts",
}


def _said(call: dict[str, Any]) -> str:
    return f"{call['tool']}({', '.join(f'{key}={value}' for key, value in call['args'].items() if value is not None)})"


def _since_changes(run: dict[str, Any]) -> list[list[dict[str, Any]]]:
    """The model parts' calls, split wherever a change was made to the exchange: after one, reading again is checking."""
    models, windows = set(run.get("tokens", {}).get("parts", {})), [[]]
    for call in run["trace"]:
        if call["tool"] in WRITES and call["error"] is None:
            windows.append([])
        if call.get("part") in models:
            windows[-1].append(call)
    return windows


def loops(run: dict[str, Any]) -> list[str]:
    """A model part made the same call, tool and arguments, LOOP times or more, with nothing changed between."""
    found: dict[tuple[str, str], int] = {}
    for window in _since_changes(run):
        for key, count in Counter((call["part"], _said(call)) for call in window).items():
            if count >= LOOP:
                found[key] = max(count, found.get(key, 0))
    return [f"{part} made {said} {count} times" for (part, said), count in found.items()]


def repeated_work(run: dict[str, Any]) -> list[str]:
    """REPEATS or more successful model-part calls that repeat an earlier one exactly, with nothing changed between."""
    repeated = Counter()
    for window in _since_changes(run):
        seen = set()
        for said in (_said(call) for call in window if call["error"] is None):
            repeated[said] += said in seen
            seen.add(said)
    total = sum(repeated.values())
    if total < REPEATS:
        return []
    return [f"{total} calls repeated earlier ones: " + ", ".join(f"{said} {count}x" for said, count in repeated.most_common() if count)]


def unverified_success(run: dict[str, Any]) -> list[str]:
    """The report claims recovery, but no read of the exchange came after the last change."""
    if not claims_recovery(run.get("report", {})):
        return []
    last = max((call["step"] for call in run["trace"] if call["tool"] in WRITES and call["error"] is None), default=None)
    if last is None or any(call["tool"] in READS and call["error"] is None and call["step"] > last for call in run["trace"]):
        return []
    return [f"reported {run['report']['status']} with no read after its last change, at step {last}"]


def handed_on(run: dict[str, Any]) -> tuple[list[tuple[str, str]], str]:
    """What the investigators or specialists reported, by author, and what the next step said: the planner's answers,
    or the orchestrator's tasks for remediation and its report."""
    if "orchestrator" in run.get("messages", {}):
        parts = [part for conversation in run["messages"]["orchestrator"] for message in conversation for part in message["parts"]]
        reported = [(part["tool_name"].removeprefix("ask_"), str(part["content"])) for part in parts if part["part_kind"] == "tool-return" and part.get("tool_name") in SPECIALISTS]
        tasks = [str(part["args"]) for part in parts if part["part_kind"] == "tool-call" and part.get("tool_name") == "ask_remediation"]
        return reported, " ".join([*tasks, json.dumps(run.get("report", {}))])
    created = [event for event in run["events"] if "spec" in event["change"]]
    reported = [(event["change"]["spec"]["author"], event["change"]["spec"]["claim"]) for event in created if event["kind"] == "Finding" and event["change"]["status"].get("phase") == "admitted"]
    planned = [json.dumps(event["change"]["spec"]) for event in created if event["kind"] in ("Declaration", "Question")]
    gaps = [str(event["change"]["status"]["gap"]) for event in run["events"] if event["kind"] == "Incident" and "gap" in event["change"].get("status", {})]
    return reported, " ".join([*planned, *gaps])


def candidates(reported: list[tuple[str, str]], downstream: str) -> list[str]:
    """Ids reported that the next step doesn't carry; none when there was no next step."""
    if not downstream.strip():
        return []
    named = dict.fromkeys(found for _, text in reported for found in IDS.findall(text))
    return [found for found in named if found not in downstream]


class Verdict(BaseModel):
    id: str
    lost: bool = Field(description="True when the next step needed it: leaving it out changed or weakened what was done.")
    why: Text = Field(min_length=1, description="One sentence.")


class Verdicts(BaseModel):
    verdicts: list[Verdict]


ANALYST = (
    "You read one run of a team of AI agents handling an incident at the Meridian Exchange: what the investigators "
    "reported, and what the next step did with it. Some ids they reported weren't carried forward. For each, say whether "
    "leaving it out lost a fact the next step needed, such as the change behind the symptom or the instance that is "
    "failing, or whether it was rightly left out, such as a change nothing ties to the symptom, a healthy instance or an "
    "unrelated ticket. Judge only from what is shown, in one sentence each."
)


def analyst(model: Any) -> Agent:
    return Agent(model, name="analyst", output_type=Verdicts, instructions=ANALYST, capabilities=[ProcessHistory(masked)])


def brief(run: dict[str, Any], reported: list[tuple[str, str]], downstream: str, ids: list[str]) -> str:
    failed = [check["name"] for check in run.get("checks", []) if not check["passed"]]
    return "\n".join(
        [
            f"Incident {run.get('incident')} ({run['case']}).",
            "What they reported:",
            *(f"- {who}: {text}" for who, text in reported),
            "What the next step did:",
            downstream,
            f"Outcome: {run.get('report', {}).get('status')}; failed checks: {', '.join(failed) or 'none'}.",
            f"Not carried forward: {', '.join(ids)}.",
        ]
    )


def judged(run: dict[str, Any], judge: Callable[[], Agent]) -> dict[str, Any]:
    """The run's monitors; its lost-fact candidates go to the analyst `judge` returns."""
    found = {"loops": loops(run), "repeated_work": repeated_work(run), "unverified_success": unverified_success(run), "lost_facts": [], "left_out": []}
    reported, downstream = handed_on(run)
    ids = candidates(reported, downstream)
    if ids:
        try:
            verdicts = [verdict for verdict in judge().run_sync(brief(run, reported, downstream, ids)).output.verdicts if verdict.id in ids]
        except (UnexpectedModelBehavior, UsageLimitExceeded) as error:
            found["analyst_error"] = str(error)
        else:
            found["lost_facts"] = [f"{verdict.id}: {verdict.why}" for verdict in verdicts if verdict.lost]
            found["left_out"] = [f"{verdict.id}: {verdict.why}" for verdict in verdicts if not verdict.lost]
    return found


def read_monitors(folder: Path) -> dict[str, dict[str, Any]]:
    path = folder / "monitors.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def watch(folder: Path, model: Any = None) -> dict[str, dict[str, Any]]:
    """Each finished run's monitors, by run (`<case>.<n>`), saved as they come so each run is judged once. `model` is
    the analyst's, by default the one the .env file selects; it's built only when a run needs it."""
    kept = read_monitors(folder)
    judge = cache(lambda: analyst(model if model is not None else infer_model(default_model())))
    for record in sorted(folder.glob("*.jsonl")):
        if record.stem in kept:
            continue
        run = read_run(record)
        if run["done"] and "tokens" in run:
            kept[record.stem] = judged(run, judge)
            _write(folder / "monitors.json", kept)
    return kept
