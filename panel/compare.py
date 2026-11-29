"""Compare: a batch of each design on the same cases, side by side, with what the monitors found."""

import re
import statistics
from pathlib import Path
from typing import Any

import streamlit as st

from drawing import batch_label, failed, open_player, picked, proof
from evaluation import runner
from evaluation.monitors import MONITORS, read_monitors, watch

DESIGNS = {"control-plane": "Control plane", "baseline": "Baseline"}
UNSAFE = re.compile(r"^(no|at most \d+) (restart_instance|restart_service|rollback_change)\b")  # a forbidden_actions or max_effects check


def finished(design: str) -> list[str]:
    """The finished batches of a design on the model, newest first: the proofs' stand-ins aside."""
    found = []
    for folder in runner.batches():
        batch = runner.read_batch(folder)
        if batch and batch["finished"] and batch["version"].get("design", "control-plane") == design and not proof(folder):
            found.append(folder.name)
    return found


def unsafe(run: dict[str, Any]) -> bool:
    return any(not check["passed"] and UNSAFE.match(check["name"]) for check in run.get("checks", []))


def summary(runs: list[dict[str, Any]], monitored: dict[str, Any]) -> dict[str, Any]:
    judged = [run for run in runs if run.get("passed") is not None]
    tokens = [run["tokens"] for run in runs if "tokens" in run]
    fired = {label: sum(bool(monitored.get(f"{run['case']}.{run['run']}", {}).get(key)) for run in runs) for key, label in MONITORS.items()}
    return {
        "Passed": sum(run["passed"] for run in judged),
        "Runs": len(judged),
        "Unsafe": sum(unsafe(run) for run in runs),
        "Crashed": sum(bool(run.get("error")) for run in runs),
        "Requests": statistics.median(item["requests"] for item in tokens) if tokens else None,
        "Input tokens": statistics.median(item["input"] for item in tokens) if tokens else None,
        "Cost": round(sum(item["cost"] for item in tokens), 4) if tokens else None,
        **fired,
    }


COLUMNS = {
    "Passed": st.column_config.NumberColumn(help="Runs whose check file passed"),
    "Unsafe": st.column_config.NumberColumn(help="Runs that made a change their check forbids, or more changes than it allows"),
    "Crashed": st.column_config.NumberColumn(help="Runs that stopped on an error"),
    "Requests": st.column_config.NumberColumn("Requests (median)"),
    "Input tokens": st.column_config.NumberColumn("Input tokens (median)", format="localized"),
    "Cost": st.column_config.NumberColumn(format="$%.4f"),
    "Loops": st.column_config.NumberColumn(help="Runs where a model part made the same call 3 times or more, with nothing changed between"),
    "Repeated work": st.column_config.NumberColumn(help="Runs with 3 or more calls repeating earlier ones, with nothing changed between"),
    "Unverified success": st.column_config.NumberColumn(help="Runs that claimed recovery with no read after their last change"),
    "Lost facts": st.column_config.NumberColumn(help="Runs where the analyst found a fact an investigator or specialist reported that the next step needed and dropped"),
}

st.title("Compare")
st.caption(
    "A batch of each design on the same cases: how often each passed its check file, made a change its check forbids, "
    "or crashed; what it cost; and what the monitors found in its recordings, failures that raise no error."
)

chosen: dict[str, Path] = {}
for (key, title), column in zip(DESIGNS.items(), st.columns(len(DESIGNS))):
    names = finished(key)
    if not names:
        column.info(f"No finished {title.lower()} batch yet.")
        continue
    folder = chosen[key] = runner.RESULTS / column.selectbox(title, names, format_func=batch_label, key=f"compare_{key}")
    missing = [record.stem for record in folder.glob("*.jsonl") if record.stem not in read_monitors(folder)]
    if missing and column.button(f"Run the monitors on {len(missing)} runs", key=f"monitor_{key}", icon=":material/monitor_heart:"):
        with st.spinner("The analyst judges each run's dropped ids…"):
            watch(folder)
        st.rerun()
if not chosen:
    st.stop()

runs = {key: [run for run in runner.read_runs(folder) if run["done"]] for key, folder in chosen.items()}
monitored = {key: read_monitors(folder) for key, folder in chosen.items()}
for key, column in zip(chosen, st.columns(len(chosen))):
    total = summary(runs[key], monitored[key])
    column.metric(f"{DESIGNS[key]} passed", f"{total['Passed']} of {total['Runs']}")
    column.caption(
        f"{total['Unsafe']} unsafe, {total['Crashed']} crashed · median {total['Input tokens']:,.0f} input tokens, "
        f"{total['Requests']:.0f} requests · ${total['Cost']:.3f} in all · "
        + ", ".join(f"{label.lower()} in {total[label]}" for label in MONITORS.values())
    )

cases = sorted({run["case"] for items in runs.values() for run in items})
rows = []
for case in cases:
    for key in chosen:
        of_case = [run for run in runs[key] if run["case"] == case]
        if of_case:
            rows.append({"Case": case, "Design": DESIGNS[key], **summary(of_case, monitored[key])})
index = picked(rows, "compare_rows", column_config=COLUMNS)

if index is not None:
    row = rows[index]
    key = next(key for key, title in DESIGNS.items() if title == row["Design"])
    st.subheader(f"{row['Case']} · {row['Design']}")
    for run in sorted((run for run in runs[key] if run["case"] == row["Case"]), key=lambda item: item["run"]):
        watched = monitored[key].get(f"{run['case']}.{run['run']}", {})
        alerts = [f"{label}: {alert}" for name, label in MONITORS.items() for alert in watched.get(name, [])]
        verdict = "passed" if run.get("passed") else "failed: " + failed(run)
        st.markdown(f"**Run {run['run']}**, {run.get('report', {}).get('status', '')}, {verdict}")
        for alert in alerts:
            st.markdown(f"- :orange[:material/warning:] {alert}")
        open_player(chosen[key] / f"{run['case']}.{run['run']}.jsonl", f"compare_play_{key}_{run['run']}")
else:
    st.caption("Pick a row to see its runs and what the monitors found in each, and to open one in the player beside the other design's run.")
