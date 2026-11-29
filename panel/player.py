"""Player: one run, or two side by side on the same case, tick by tick, recorded or live."""

import json
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from control_plane.lifecycle import MOVES
from drawing import STOPS, batch_label, design, diagram, failed, label, pick_record, proof, recorded, sentence
from evaluation import runner
from meridian.lab import board

PARTS = {
    "control plane": {
        "incidents": "opens and closes incidents",
        "changes-and-links": "investigator · model",
        "instances-and-data": "investigator · model",
        "planner": "declares, asks or escalates · model",
        "tickets": "ties tickets, reports there",
        "on-call": "approves",
        "reconciler": "acts, then checks it holds",
    },
    "baseline": {
        "orchestrator": "asks its specialists, then reports · model",
        "network": "investigator · model",
        "database": "investigator · model",
        "remediation": "acts once approved, writes tickets · model",
    },
}
SIDES = (("blue", "#1c6fd1"), ("violet", "#7c3aed"))  # Each side's colour, on its heading and its line on the chart.
SPEEDS = {"1 tick a second": 1.0, "2 ticks a second": 0.5, "4 ticks a second": 0.25}
TIMERS = {"follow": 1.0, "step": 0.5}  # Seconds between refreshes while following a live run, or waiting for its step.
METRICS = {"error_rate": "Error rate", "latency_ms": "Latency (ms)", "queue_depth": "Queue depth"}
LEAD = 20  # Ticks of the warm-up shown before the run begins.


def short(value: Any, limit: int = 90) -> str:
    text = value if isinstance(value, str) else json.dumps(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


@st.cache_data(max_entries=16, show_spinner=False)
def load(path: str, stamp: tuple[float, int]) -> list[dict[str, Any]]:
    return runner.read_events(Path(path))


def events_of(record: Path) -> list[dict[str, Any]]:
    stat = record.stat()
    return load(str(record), (stat.st_mtime, stat.st_size))


def actor(event: dict[str, Any]) -> str | None:
    return event.get("actor") if event["type"] == "store" else event.get("part")


def run_label(record: Path) -> str:
    """A recording as people read it: its batch, then its run's number."""
    return f"{batch_label(record.parent.name)} · run {record.name.split('.')[1]}"


@dataclass
class Side:
    """One run on the page; `branched` is the tick where it branched from a recorded run, if it did."""

    record: Path
    events: list[dict[str, Any]]
    design: str
    live: bool
    first: int
    last: int
    branched: int | None = None


def side(record: Path) -> Side:
    events = events_of(record)
    live = runner.state(record.parent) in ("starting", "running") and not any(event["type"] == "result" for event in events)
    branched = next((event["tick"] for event in events if event["type"] == "branch"), None)
    return Side(record, events, design(runner.read_batch(record.parent)), live, *runner.timeline(events), branched)


def partners(record: Path) -> list[Path]:
    """The other recordings of the same case, newest batch first: on the model, or for a proof's run, the proofs'."""
    case, proved = record.name.split(".")[0], proof(record.parent)
    return [path for folder in runner.batches() if proof(folder) == proved for path in runner.records(folder, case) if path != record]


def sibling(record: Path) -> Path | None:
    """A branch's run's sibling: the other planner version's same run from the same point, from the batch launched with it, else the newest."""
    batch = runner.read_batch(record.parent)
    if batch is None or "branch" not in batch:
        return None
    found = []
    for folder in runner.batches():
        other = runner.read_batch(folder) if folder != record.parent else None
        if other and other.get("branch") == batch["branch"] and other["version"]["planner"] != batch["version"]["planner"] and (folder / record.name).is_file():
            found.append(folder / record.name)
    return next((path for path in found if path.parent.name[:15] == record.parent.name[:15]), found[0] if found else None)


def counterpart(record: Path, others: list[Path]) -> Path | None:
    """The run to open beside: a branch's sibling, a proof's uncrashed run 0, else the other design's run of the case from its newest batch, the same number if any."""
    paired = sibling(record)
    if paired is not None:
        return paired
    if proof(record.parent):
        uncrashed = record.with_name(f"{record.name.split('.')[0]}.0.jsonl")
        return uncrashed if uncrashed != record and uncrashed.is_file() else None
    designs = {folder: design(runner.read_batch(folder)) for folder in {record.parent, *(path.parent for path in others)}}
    other = [path for path in others if designs[path.parent] != designs[record.parent]]
    return next((path for path in other if path.name == record.name), other[0] if other else None)


def what(kind: str, spec: dict[str, Any], status: dict[str, Any]) -> str:
    """An object in a few words: why it stopped if it did, else what it says."""
    reasons = status.get("reasons") or status.get("gap")
    if reasons:
        return short("; ".join(reasons) if isinstance(reasons, list) else reasons)
    if kind == "Incident":
        return short(spec.get("summary", ""))
    if kind == "Finding":
        return short(spec.get("claim", ""))
    if kind == "Question":
        return short(f"to {spec.get('to')}: {spec.get('text', '')}")
    if kind == "Declaration":
        changes = ", ".join(f"{change['action']} {change['target']}" for change in spec.get("changes", [])) or "no changes"
        return short(f"{changes}: {spec.get('summary', '')}")
    if kind == "Approval":
        return short(f"{spec.get('role')} approves {spec.get('declaration')}")
    return short(spec) if spec else ""


def changed(change: dict[str, Any], kind: str) -> str:
    """A store event in a few words: as `what` describes the object, or the status it gained beside its phase."""
    status = change.get("status", {})
    if "spec" in change or status.get("reasons") or status.get("gap"):
        return what(kind, change.get("spec", {}), status)
    rest = {key: value for key, value in status.items() if key != "phase"}
    return short(rest) if rest else ""


def said(output: Any) -> str:
    """What the model answered: its tool calls and text, without its thinking."""
    said = []
    for message in output if isinstance(output, list) else []:
        for part in message.get("parts", []):
            if part.get("type") == "tool_call":
                said.append(f"{part.get('name')}({short(part.get('arguments', ''), 60)})")
            elif part.get("type") == "text" and part.get("content"):
                said.append(short(part["content"], 120))
    return "; ".join(said) or "…"


def line(event: dict[str, Any], clock: dict[int, str]) -> tuple[str, str, str, str, str] | None:
    """A console line: time, who, to what, a tag and its colour class, and the text."""
    time = clock.get(event["tick"], str(event["tick"]))
    if event["type"] == "tool":
        arguments = ", ".join(f"{key}={short(value, 40)}" for key, value in event["args"].items() if value is not None)
        error = f" → {event['error']}" if event["error"] else ""
        return time, event["part"] or "plane", "exchange", ("error", "mb-rejected") if error else (event["tool"], "mb-tool"), f"{event['tool']}({arguments}){error}"
    if event["type"] == "store":
        status = event["change"].get("status", {})
        phase = status.get("phase")
        colour = "mb-rejected" if phase in STOPS else "mb-approved" if phase else "mb-action"
        return time, event["actor"], f"{event['kind']} {event['name']}", (label(phase) if phase else "status", colour), changed(event["change"], event["kind"])
    if event["type"] == "branch":
        return time, "plane", "planner", ("branch", "mb-checkpoint"), f"Rebuilt from {event['source']} up to store event {event['at']}: planner {event['planner']} carries on from here."
    if event["type"] == "crash":
        return time, "process", "next shift", ("crash", "mb-rejected"), f"{sentence(event['reason'])}: the next shift starts {event['down_ticks']} ticks later."
    if event["type"] == "span_end" and event["operation"] == "chat":
        cost = f", ${event['cost']:.4f}" if event.get("cost") is not None else ""
        usage = f"{event['seconds']:.1f} s, {event.get('input_tokens')} in, {event.get('output_tokens')} out{cost}"
        return time, event["part"] or "?", "model", ("answer", "mb-checkpoint"), f"{said(event.get('output'))}  ({usage})"
    return None


WRAP = "<style>.mb-x{min-width:0;overflow-wrap:anywhere}</style>"  # long tool calls wrap instead of overflowing the feed


def console(events: list[dict[str, Any]], clock: dict[int, str]) -> None:
    rows = []
    for time, who, to, (tag, colour), text in reversed([item for item in (line(event, clock) for event in events) if item]):
        rows.append(
            f'<div class="mb-msg"><span class="mb-t">{escape(time[-5:])}</span><span class="mb-w">{escape(who)} → {escape(to)}</span>'
            f'<span class="mb-x"><span class="mb-k {colour}">{escape(tag.upper())}</span>{escape(text)}</span></div>'
        )
    st.html(board.STYLE + WRAP + f'<div class="mb-feed" style="max-height:420px">{"".join(rows) or "<div class=mb-msg>Nothing yet.</div>"}</div>')


def doing(event: dict[str, Any]) -> str:
    if event["type"] == "tool":
        return f"{event['tool']}({', '.join(f'{key}={short(value, 30)}' for key, value in event['args'].items() if value is not None)})"
    if event["type"] == "store":
        phase = event["change"].get("status", {}).get("phase")
        return f"{event['kind']} {event['name']}" + (f" → {label(phase)}" if phase else "")
    return f"Got the model's answer: {said(event.get('output'))}"


def cards(parts: dict[str, str], now: dict[str, Any], used: set[str]) -> None:
    last: dict[str, dict[str, Any]] = {}
    for event in now["so_far"]:
        part = actor(event)
        if part and (event["type"] in ("tool", "store") or (event["type"] == "span_end" and event.get("operation") == "chat")):
            last[part] = event
    items = []
    for part, role in parts.items():
        if part in now["thinking"]:
            status, activity = "working", "Asking the model…"
        elif part in now["doing"]:
            status, activity = "working", doing(now["doing"][part])
        elif part in used:
            status, activity = "idle", f"Last: {doing(last[part])}" if part in last else ""
        else:
            status, activity = "unused", ""
        items.append({"name": part, "role": role, "status": status, "activity": activity})
    board.cards(items)


def store(now: dict[str, Any]) -> None:
    objects = now["objects"]
    if not objects:
        st.caption("The store is empty.")
        return
    st.dataframe([{"Object": f"{item['kind']} {item['name']}", "Phase": label(item["phases"][-1])} for item in objects], hide_index=True, width="stretch")


def lifecycle(now: dict[str, Any], place: int) -> None:
    """One object's path through its lifecycle so far, the one changed last unless another is picked."""
    objects = now["objects"]
    if not objects:
        return
    latest = max(range(len(objects)), key=lambda index: objects[index]["changed"])
    left, right = st.columns([2, 3], vertical_alignment="bottom")
    # Keyed by side, and new whenever the default moves, as an unkeyed picker would be: two sides' pickers can match.
    key = f"player_object_{place}_{len(objects)}_{latest}"
    picked = left.selectbox("Object", range(len(objects)), index=latest, key=key, format_func=lambda index: f"{objects[index]['kind']} {objects[index]['name']}")
    item = objects[picked]
    right.caption(what(item["kind"], item["spec"], item["status"]) or " ")
    st.graphviz_chart(diagram([move for move in MOVES if move.kind == item["kind"]], item["phases"]))


def exchange(sides: list[Side], nows: list[dict[str, Any]], first: int, last: int) -> None:
    """The exchange's metrics on each side, a line per side, and each side's links now."""
    names = [next((f"planner {event['planner']}" for event in item.events if event["type"] == "branch"), item.design) for item in sides]
    if len(set(names)) < len(names):
        names = [run_label(item.record) for item in sides]
    snapshots = {name: [event for event in item.events if event["type"] == "metrics" and first - LEAD <= event["tick"] <= last] for name, item in zip(names, sides)}
    if not any(snapshots.values()):
        return
    components = list(next(rows for rows in snapshots.values() if rows)[-1]["components"])
    incident = next((item["spec"].get("component") for now in nows for item in now["objects"] if item["kind"] == "Incident"), None)
    left, right = st.columns([2, 3])
    component = left.selectbox("Component", components, index=components.index(incident) if incident in components else 0)
    metric = right.segmented_control("Metric", list(METRICS), format_func=METRICS.get, default="error_rate", required=True)
    data = pd.DataFrame(
        [{"tick": row["tick"], "value": row["components"][component][metric], "run": name} for name, rows in snapshots.items() for row in rows if component in row["components"]]
    )
    colour = alt.Color("run:N", scale=alt.Scale(domain=names, range=[hex_ for _, hex_ in SIDES[: len(names)]]), legend=alt.Legend(title=None, orient="bottom") if len(names) > 1 else None)
    curve = alt.Chart(data).mark_line().encode(x=alt.X("tick:Q", title="Tick", scale=alt.Scale(domain=[data.tick.min(), data.tick.max()])), y=alt.Y("value:Q", title=METRICS[metric]), color=colour)
    start = alt.Chart(pd.DataFrame({"tick": [first]})).mark_rule(color="#9ca3af", strokeDash=[4, 4]).encode(x="tick:Q")
    cursor = alt.Chart(pd.DataFrame({"tick": [nows[0]["tick"]]})).mark_rule(color="#d97706", strokeWidth=2).encode(x="tick:Q")
    splits = sorted({item.branched for item in sides if item.branched is not None})
    split = alt.Chart(pd.DataFrame({"tick": splits})).mark_rule(color="#374151", strokeDash=[2, 3], strokeWidth=2).encode(x="tick:Q")
    st.altair_chart((curve + start + split + cursor).properties(height=220), width="stretch")
    branched = f"; the dark dotted one where {'they' if len(sides) > 1 else 'it'} branched" if splits else ""
    st.caption(f"The dashed line is where {'the runs' if len(sides) > 1 else 'the run'} began{branched}; the orange one is now.")
    for name, now in zip(names, nows):
        links = (now["metrics"] or {}).get("links", {})
        badges = " ".join(f":{'green' if state == 'up' else 'red' if state == 'down' else 'orange'}-badge[{link} {state}]" for link, state in links.items())
        st.markdown(f"{sentence(name)}: {badges}" if len(sides) > 1 else badges)


def result(events: list[dict[str, Any]]) -> None:
    ended = next((event for event in events if event["type"] == "result"), None)
    if ended is None:
        return
    names = failed(ended)
    verdict = {True: "passed its check file", False: "failed its check file", None: "has no check file"}[ended.get("passed")]
    text = f"The run {verdict}" + (f": {names}." if names else ".") + (f" {ended['error']}" if ended.get("error") else "")
    (st.success if ended.get("passed") else st.warning)(text)


def show(item: Side, now: dict[str, Any], place: int, alone: bool, clock: dict[int, str], shared: bool) -> None:
    """One side; `shared`: both sides branched from the same point of one recorded run."""
    st.subheader(sentence(item.design), divider=SIDES[place][0])
    state = ""
    if item.live:
        state = " :orange-badge[held before its next tool call]" if runner.held(item.record) else " :blue-badge[live]"
    st.caption(f"{run_label(item.record)}{state}")
    if item.branched is not None:
        when = clock.get(item.branched, f"tick {item.branched}")
        st.caption(f"Branched at {when}: " + ("both sides share everything before it." if shared else "everything before it is the recorded run's."))
    requests, tokens, cost = st.columns([2, 3, 3])  # with two sides, equal thirds cut $0.0034 and 154,740 short
    requests.metric("Requests", now["requests"], border=True)
    tokens.metric("Input tokens", f"{now['input_tokens']:,}", help=f"{now['output_tokens']:,} output tokens", border=True)
    cost.metric("Cost so far", f"${now['cost']:.4f}", border=True)
    cards(PARTS[item.design], now, {actor(event) for event in item.events})
    if now["tick"] >= item.last:
        result(item.events)
    stored = item.design == "control plane"
    left, right = st.columns([3, 2]) if alone and stored else (st.container(), st.container())
    with left:
        st.markdown("**Console**")
        console(now["so_far"], clock)
    if stored:
        with right:
            st.markdown("**Store**")
            store(now)
        st.markdown("**Lifecycle**")
        lifecycle(now, place)


def set_mode(mode: str, tick: int | None = None, records: tuple[Path, ...] = (), action: str | None = None) -> None:
    st.session_state.player_mode = mode
    if tick is not None:
        st.session_state.player_tick = tick
    for record in records:
        getattr(runner, action)(record)


def step_forward(live: tuple[Path, ...], last: int) -> None:
    if st.session_state.player_tick < last:
        set_mode("pause", st.session_state.player_tick + 1)
    elif live:  # Let each held run make one more tool call, and show it when it lands.
        for record in live:
            if not runner.held(record):
                runner.hold(record)
            runner.step(record)
        set_mode("step")


def controls(live: tuple[Path, ...], first: int, last: int, clock: dict[int, str]) -> None:
    mode, tick = st.session_state.player_mode, st.session_state.player_tick
    moving = mode in ("play", "follow", "step")
    row = st.container(horizontal=True, vertical_alignment="center", gap="small")
    row.button("", key="player_first", icon=":material/skip_previous:", help="To the start", on_click=set_mode, args=("pause", first))
    row.button("", key="player_back", icon=":material/chevron_left:", help="One tick back", on_click=set_mode, args=("pause", max(first, tick - 1)))
    if moving:
        pause_help = "Pause: hold each live run before its next tool call" if live else "Pause"
        row.button("", key="player_pause", icon=":material/pause:", help=pause_help, type="primary", on_click=set_mode, args=("pause", None, live, "hold"))
    else:
        play_help = "Play: release each live run and follow it" if live else "Play"
        row.button("", key="player_play", icon=":material/play_arrow:", help=play_help, type="primary", on_click=set_mode, args=("play", None, live, "release"))
    step_help = "One tick on; at the last tick, let each held run make one more tool call" if live else "One tick on"
    row.button("", key="player_on", icon=":material/chevron_right:", help=step_help, on_click=step_forward, args=(live, last))
    row.button("", key="player_last", icon=":material/skip_next:", help="To the last tick" + (" and follow the live runs" if live else ""), on_click=set_mode, args=("follow" if live else "pause", last))
    row.markdown(f"Exchange time **{clock.get(tick, '–')}**", help=f"Tick {tick} of {first}–{last}")
    if first < last:
        st.slider("Tick", first, last, key="player_tick", on_change=set_mode, args=("pause",), label_visibility="collapsed")


def view(records: list[Path], started_as: str) -> None:
    sides = [side(record) for record in records]
    live = tuple(item.record for item in sides if item.live)
    first, last = min(item.first for item in sides), max(item.last for item in sides)
    mode, tick = st.session_state.player_mode, st.session_state.get("player_tick", first)
    if mode == "follow":
        tick = last
        mode = mode if live else "pause"
    elif mode == "play":
        tick = min(tick + 1, last)
        if tick >= last:
            mode = "follow" if live else "pause"
    elif mode == "step" and (last > tick or not live):
        tick, mode = last, "pause"
    st.session_state.player_tick = max(first, min(tick, last))
    st.session_state.player_mode = mode
    if mode != started_as:  # The refresh timer belongs to the mode, so a new mode needs the page drawn again.
        st.rerun()

    clock = {event["tick"]: event["time"] for item in sides for event in item.events if event["type"] == "metrics"}
    controls(live, first, last, clock)
    nows = [runner.moment(item.events, st.session_state.player_tick) for item in sides]
    points = [(runner.read_batch(item.record.parent) or {}).get("branch") for item in sides]
    shared = len(sides) > 1 and points[0] is not None and points[0] == points[1]
    for place, (column, item, now) in enumerate(zip(st.columns(len(sides), gap="large"), sides, nows)):
        with column:
            show(item, now, place, len(sides) == 1, clock, shared)
    st.subheader("Exchange")
    exchange(sides, nows, first, last)


st.title("Player")
st.caption(
    "One run, or two side by side on the same case, tick by tick from their recordings. The exchange's time moves only "
    "on tool calls, and one slider moves both runs. A run still recording plays live: Pause holds it, and its exchange, "
    "before its next tool call."
)

names = recorded()
if not names:
    st.info("No recordings yet: start a batch on the Runs page.")
    st.stop()
batch, run, beside, speed = st.columns([3, 3, 4, 2])
record = pick_record(names, "player_batch", "player_run", batch, run)
speed.selectbox("Speed", list(SPEEDS), key="player_speed")
others = partners(record)
choices = ["", *(str(path.relative_to(runner.RESULTS)) for path in others)]  # "": this run alone.
loading = st.session_state.get("player_loaded") != str(record)
if loading or st.session_state.get("player_beside") not in choices:
    paired = counterpart(record, others)
    st.session_state.player_beside = str(paired.relative_to(runner.RESULTS)) if paired else ""
beside.selectbox("Beside it", choices, key="player_beside", format_func=lambda choice: run_label(runner.RESULTS / choice) if choice else "Nothing")
records = [record, *([runner.RESULTS / st.session_state.player_beside] if st.session_state.player_beside else [])]
if loading:
    sides = [side(path) for path in records]
    st.session_state.player_loaded = str(record)
    if any(item.live for item in sides):
        st.session_state.player_tick, st.session_state.player_mode = max(item.last for item in sides), "follow"
    elif all(item.branched is not None for item in sides):  # Before the split, branches show the same run.
        st.session_state.player_tick, st.session_state.player_mode = max(item.branched for item in sides), "pause"
    else:
        st.session_state.player_tick, st.session_state.player_mode = min(item.first for item in sides), "pause"

mode = st.session_state.player_mode
timer = SPEEDS[st.session_state.player_speed] if mode == "play" else TIMERS.get(mode)
st.fragment(view, run_every=timer)(records, mode)
