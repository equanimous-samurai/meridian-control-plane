"""What the panel's pages share: colours, labels, results, pickers, the buttons that open a run, and the lifecycle diagram."""

import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

from control_plane.lifecycle import Move
from evaluation import runner
from evaluation.proofs import PROOFS

PARTS = {
    "incidents": ("gray", "#6b7280"),
    "investigator": ("blue", "#1c6fd1"),
    "planner": ("violet", "#7c3aed"),
    "on-call": ("orange", "#d97706"),
    "reconciler": ("green", "#15803d"),
}
STOPS = {"rejected", "denied", "stalled", "expired", "escalated"}
RESULTS = {True: "PASS", False: "FAIL", None: "no check"}
STATES = {"starting": "blue", "running": "blue", "finished": "green", "stopped": "red"}
MARKS = {True: ":green[:material/check:]", False: ":red[:material/close:]", None: ":gray[:material/radio_button_unchecked:]"}


def label(phase: str) -> str:
    return phase.replace("_", " ")


def sentence(text: str) -> str:
    return text[:1].upper() + text[1:]


def plural(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


def design(batch: dict) -> str:
    """The design a batch ran, as people read it; batches from before the baseline ran the control plane."""
    return batch["version"].get("design", "control-plane").replace("-", " ")


def branched(batch: dict) -> str:
    """Where a branch's batch started: its planner's version, and the recorded run it was rebuilt from."""
    source = batch["branch"]["from"].removesuffix(".jsonl").replace(".", " run ")
    return f"planner {batch['version']['planner']} from {source}"


def batch_label(name: str) -> str:
    """A batch's folder name, a date and time, as people read it, and its design once it has started."""
    try:
        when = f"{datetime.strptime(name[:15], '%Y%m%d-%H%M%S'):%d %b %Y, %H:%M:%S}"
    except ValueError:
        when = name
    batch = runner.read_batch(runner.RESULTS / name)
    if batch is None:
        return when
    proof = f" · proof: {PROOFS[batch['proof']]}" if "proof" in batch else ""
    return f"{when} · {design(batch)}{proof}" + (f" · {branched(batch)}" if "branch" in batch else "")


def proof(folder: Path) -> bool:
    """A proof's batch: its parts are the stand-ins, not the model."""
    return "proof" in (runner.read_batch(folder) or {})


@st.cache_data(show_spinner=False)
def outcome(path: str, modified: float) -> dict[str, Any] | None:
    """A recording's result line, its last; None while the run is still recording."""
    last = Path(path).read_text(encoding="utf-8").rstrip("\n").rpartition("\n")[2]
    try:
        line = json.loads(last)
    except json.JSONDecodeError:
        return None
    return line if line.get("type") == "result" else None


def failed(run: dict[str, Any]) -> str:
    return ", ".join(check["name"] for check in run.get("checks", []) if not check["passed"])


def result_columns(run: dict[str, Any], done: bool = True) -> dict[str, str]:
    """A run's Result, Status and Failed checks columns."""
    return {"Result": RESULTS[run.get("passed")] if done else "running", "Status": run.get("report", {}).get("status", ""), "Failed checks": failed(run)}


def verdict(checks: list[dict[str, Any]]) -> None:
    for check in checks:
        st.markdown(f"{MARKS[check['passed']]} **{check['name']}**: {check['detail']}")


def ended_early(folder: Path, what: str) -> None:
    log = folder / "runner.log"
    st.error(f"The {what} ended before it finished. Its log:")
    st.code(log.read_text() if log.is_file() else "No log.")


def left_out() -> str:
    """What a run of the last commit leaves out, as a sentence."""
    changes = runner.uncommitted()
    return f" Uncommitted changes in {plural(len(changes), 'file')} aren't included." if changes else ""


def picked(rows: list[dict[str, Any]], key: str, **options: Any) -> int | None:
    """A table to pick one row from, without the rows' `record`; the picked row's index."""
    table = st.dataframe([{name: value for name, value in row.items() if name != "record"} for row in rows], hide_index=True, on_select="rerun", selection_mode="single-row", key=key, **options)
    return table.selection.rows[0] if table.selection.rows else None


def recorded() -> list[str]:
    """The batches with a recording, newest first."""
    return [folder.name for folder in runner.batches() if any(folder.glob("*.jsonl"))]


def pick_record(names: list[str], batch_key: str, run_key: str, batch: Any, run: Any) -> Path:
    """Batch and Run pickers, in the `batch` and `run` columns; the recording picked."""
    if st.session_state.get(batch_key) not in names:
        st.session_state[batch_key] = names[0]
    batch.selectbox("Batch", names, key=batch_key, format_func=batch_label)
    folder = runner.RESULTS / st.session_state[batch_key]
    runs = [path.name for path in runner.records(folder)]
    if st.session_state.get(run_key) not in runs:
        st.session_state[run_key] = runs[0]
    run.selectbox("Run", runs, key=run_key, format_func=lambda name: name.removesuffix(".jsonl").replace(".", " · run "))
    return folder / st.session_state[run_key]


def open_player(record: Path, key: str, where: Any = st) -> None:
    if where.button("Open in the player", icon=":material/play_circle:", key=key):
        st.session_state.player_batch, st.session_state.player_run = record.parent.name, record.name
        st.switch_page("player.py")


def open_audit(record: Path, key: str, where: Any = st) -> None:
    if where.button("Open its audit", icon=":material/fact_check:", key=key):
        st.session_state.audit_batch, st.session_state.audit_run = record.parent.name, record.name
        st.switch_page("audit.py")


def open_case(case: str, key: str, where: Any = st) -> None:
    if where.button("Open the case", icon=":material/description:", key=key):
        st.session_state.case = case
        st.switch_page("cases.py")


def opens(record: Path, key: str) -> None:
    player, audit = st.columns(2)
    open_player(record, f"{key}-player", player)
    open_audit(record, f"{key}-audit", audit)


def quoted(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def diagram(moves: list[Move], path: Sequence[str] = ()) -> str:
    """Phases as boxes, moves as arrows in their part's colour, a double border where nothing leaves.

    `path`, one object's phases from "new", draws its moves bold and the rest faded, and lights its last phase.
    """
    sources = {source for move in moves for source in move.sources}
    phases = dict.fromkeys(phase for move in moves for phase in (*move.sources, move.target) if phase != "new")
    taken = set(zip(path, path[1:]))
    lines = [
        "digraph {",
        'rankdir=LR; bgcolor="transparent"; nodesep=0.35; ranksep=0.6;',
        'node [shape=box, style="rounded,filled", fillcolor="#ffffff", color="#d1d5db", fontname="Helvetica", fontsize=12];',
        'edge [fontname="Helvetica", fontsize=10, arrowsize=0.7];',
        'new [shape=circle, label="", width=0.18, style=filled, fillcolor="#374151", color="#374151", tooltip="new"];',
    ]
    for phase in phases:
        style = ""
        if phase not in sources:
            style += f", peripheries=2, fillcolor={quoted('#fee2e2' if phase in STOPS else '#dcfce7')}"
        if path and phase == path[-1]:
            style += ', color="#1d4ed8", penwidth=2.5, fillcolor="#dbeafe", fontname="Helvetica-Bold"'
        elif phase in path:
            style += ', color="#93c5fd", penwidth=1.5'
        lines.append(f"{quoted(phase)} [label={quoted(label(phase))}{style}];")
    for move in moves:
        colour = PARTS[move.by][1]
        for source in move.sources:
            weight = ", penwidth=2.5" if (source, move.target) in taken else ""
            faded = colour + "55" if path and (source, move.target) not in taken else colour
            lines.append(
                f"{quoted(source)} -> {quoted(move.target)} [label={quoted(move.by)}, color={quoted(faded)}, "
                f"fontcolor={quoted(faded)}, tooltip={quoted(move.when)}{weight}];"
            )
    lines.append("}")
    return "\n".join(lines)
