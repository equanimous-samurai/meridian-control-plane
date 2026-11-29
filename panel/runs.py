"""Runs: start a batch of cases on one design and follow its results as they come in."""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

from drawing import STATES, batch_label, branched, design, ended_early, left_out, open_audit, open_case, open_player, picked, plural, result_columns, verdict
from evaluation import branch, runner
from evaluation.monitors import MONITORS, read_monitors
from meridian.agent_runtime import PROVIDERS, default_model

DESIGNS = {"control-plane": "Control plane", "baseline": "Baseline: orchestrator"}


def row(run: dict[str, Any], monitored: dict[str, Any]) -> dict[str, Any]:
    tokens = run.get("tokens", {})
    return {
        "Case": run["case"],
        "Run": run["run"],
        **result_columns(run, run["done"]),
        "Input tokens": tokens.get("input"),
        "Cap": tokens.get("cap"),
        "Cost": tokens.get("cost"),
        "Seconds": run.get("seconds"),
        "Monitors": ", ".join(label for key, label in MONITORS.items() if monitored.get(key)),
        "Error": run.get("error") or "",
    }


def branching(record: Path, run: dict[str, Any], batch: dict[str, Any]) -> None:
    """Branch the planner from a recorded run of the control plane: each version as a batch of its own."""
    if batch["version"].get("design", "control-plane") != "control-plane" or "branch" in batch or "proof" in batch:
        return
    why = "Save a key on the Model page first." if not has_key else "The run is still recording." if not run["done"] else None
    if why is None and branch.cut(runner.read_events(record)) is None:
        why = "Its planner never planned: there's nothing to branch from."
    versions = " and ".join(branch.VERSIONS)
    how = f"Rebuild this run up to where its planner first planned, then run planner {versions} from there, {branch.REPEAT} times each, each as its own batch."
    if st.button("Branch the planner", icon=":material/call_split:", key=f"branch-{record.name}", disabled=why is not None, help=why or how):
        st.session_state.started = [branch.launch(record, version).name for version in branch.VERSIONS][-1]
        st.rerun(scope="app")


def details(run: dict[str, Any], folder: Path, batch: dict[str, Any], monitored: dict[str, Any]) -> None:
    st.subheader(f"{run['case']} · run {run['run']}")
    record = folder / f"{run['case']}.{run['run']}.jsonl"
    branching(record, run, batch)
    player, audit, case = st.columns(3)
    if record.is_file():
        open_player(record, f"play-{record.name}", player)
        open_audit(record, f"audit-{record.name}", audit)
    open_case(run["case"], f"case-{record.name}", case)
    if run.get("error"):
        st.error(run["error"])
    checks, reported, calls, tokens, watched = st.tabs(["Checks", "Report", "Calls", "Tokens", "Monitors"])
    with checks:
        verdict(run.get("checks", []))
        if not run.get("checks"):
            st.caption("This case has no check file.")
    with reported:
        st.json(run.get("report", {}))
    with calls:
        trace = [
            {"Step": call["step"], "Tick": call["tick"], "Part": call.get("part", call.get("caller")), "Tool": call["tool"], "Arguments": json.dumps(call["args"]), "Error": call["error"] or ""}
            for call in run.get("trace", [])
            if call["tool"] != "wait"
        ]
        st.dataframe(trace, hide_index=True)
    with tokens:
        parts = [{"Part": part, **counts} for part, counts in run.get("tokens", {}).get("parts", {}).items()]
        st.dataframe(
            parts,
            hide_index=True,
            column_config={"requests": "Requests", "input": "Input tokens", "output": "Output tokens", "cost": st.column_config.NumberColumn("Cost", format="$%.4f")},
        )
    with watched:
        if not monitored:
            st.caption("Proofs aren't monitored: their parts are scripted." if "proof" in batch else "Not monitored yet: a batch is, once it finishes.")
        for key, label in MONITORS.items():
            for alert in monitored.get(key, []):
                st.markdown(f":orange[:material/warning:] **{label}**: {alert}")
        for alert in monitored.get("left_out", []):
            st.markdown(f":gray[:material/check:] **Rightly left out**: {alert}")
        if monitored and not any(monitored.get(key) for key in MONITORS):
            st.caption("No monitor fired.")


def stopped(folder: Path) -> None:
    when = runner.stopped_from_page(folder)
    if when:
        st.warning(f"Stopped from this page at {datetime.fromisoformat(when):%H:%M:%S}. The runs recorded before then are kept.")
    else:
        ended_early(folder, "batch")


def show(folder: Path, live: bool) -> None:
    now = runner.state(folder)
    if live and now not in ("starting", "running"):
        st.rerun()
    if live and st.button("Stop", icon=":material/stop_circle:", key=f"stop-{folder.name}", help="Runs already recorded stay; the ones under way are dropped."):
        runner.stop(folder)
        st.rerun()
    batch = runner.read_batch(folder)
    if batch is None:
        if now == "stopped":
            stopped(folder)
        else:
            st.info("Starting…")
        return
    runs = runner.read_runs(folder)
    planned = len(batch["planned"])
    commit = batch["version"]["commit"][:8] + (" with uncommitted changes" if batch["version"].get("dirty") else "")
    origin = f" · {branched(batch)}, after its store event {batch['branch']['at']}" if "branch" in batch else ""
    st.markdown(f":{STATES[now]}-badge[{now}] {design(batch)}{origin} · `{batch['model']}` · commit `{commit}` · {plural(batch['repeat'], 'run')} per case, {batch['workers']} at a time")
    done = [run for run in runs if run["done"]]
    if live:
        st.progress(len(done) / max(planned, 1), text=f"{len(done)} of {planned} runs")
    judged = [run for run in done if run.get("passed") is not None]
    passed, tokens, cost, seconds = st.columns(4)
    passed.metric("Passed", f"{sum(run['passed'] for run in judged)} of {len(judged)}")
    tokens.metric("Input tokens", f"{sum(run.get('tokens', {}).get('input', 0) for run in done):,}")
    costs = [run["tokens"]["cost"] for run in done if run.get("tokens", {}).get("cost") is not None]
    cost.metric("Cost", f"${sum(costs):,.3f}" if costs else "—", help="Older batches didn't record it." if not costs else None)
    seconds.metric("Run seconds", f"{sum(run.get('seconds') or 0 for run in done):,.0f}")
    with st.expander("Limits"):
        st.json(batch["limits"])
    if now == "stopped":
        stopped(folder)
    if not runs:
        return
    monitored = read_monitors(folder)
    localized = st.column_config.NumberColumn(format="localized")
    index = picked(
        [row(run, monitored.get(f"{run['case']}.{run['run']}", {})) for run in runs],
        f"runs-{folder.name}",
        column_config={"Input tokens": localized, "Cap": localized, "Cost": st.column_config.NumberColumn(format="$%.4f")},
    )
    if index is not None:
        chosen = runs[index]
        details(chosen, folder, batch, monitored.get(f"{chosen['case']}.{chosen['run']}", {}))
    else:
        st.caption("Pick a run to see its checks, report, calls and tokens.")


st.title("Runs")
st.caption(
    "Each case runs on one design and is judged by its check file, except its token cap, shown beside the run's tokens. "
    "A batch runs the last commit in its own process, so it carries on if you leave the page."
)

provider = PROVIDERS.get(os.getenv("MODEL_PROVIDER", "openai"))
has_key = provider is not None and bool(os.getenv(provider.key_variable))
with st.form("start", border=False):
    chosen = st.radio("Design", list(DESIGNS), format_func=DESIGNS.get, horizontal=True)
    folders = st.multiselect(
        "Folders",
        runner.case_folders(),
        format_func=lambda folder: f"{folder.parent.name} · {plural(len(runner.cases_in(folder)), 'case')}",
        placeholder="The whole folder: the 20 provided cases and the 8 new ones",
    )
    cases = st.multiselect(
        "Cases",
        [case for folder in runner.case_folders() for case in runner.cases_in(folder)],
        format_func=lambda case: case.stem,
        placeholder="Or single cases, such as one to watch live in the player",
    )
    repeat = st.number_input("Runs per case", min_value=1, max_value=3, value=1)
    if st.form_submit_button("Start", type="primary", icon=":material/play_arrow:", disabled=not has_key):
        if folders or cases:
            st.session_state.batch = runner.launch([*folders, *cases], int(repeat), design=chosen).name
        else:
            st.warning("Pick a folder or a case.")
if has_key:
    st.caption(f"Runs commit `{runner.head()[:8]}` on `{default_model()}`, set on the Model page.{left_out()}")
else:
    st.page_link("model.py", label="Save a key on the Model page first", icon=":material/key:")

found = [folder.name for folder in runner.batches()]
if not found:
    st.info("No batches yet.")
    st.stop()
if "started" in st.session_state:  # a branch started from a run below: follow its batch
    st.session_state.batch = st.session_state.pop("started")
if st.session_state.get("batch") not in found:
    st.session_state.batch = found[0]
st.divider()
st.selectbox("Batch", found, key="batch", format_func=batch_label)

folder = runner.RESULTS / st.session_state.batch
live = runner.state(folder) in ("starting", "running")
st.fragment(show, run_every=2 if live else None)(folder, live)
