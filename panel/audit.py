"""Audit: who did what in a run, in order: the control plane's store events, and every tool call either design made."""

import json
from typing import Any

import streamlit as st

from drawing import design, label, open_case, open_player, pick_record, recorded
from evaluation import runner


def wrote(change: dict[str, Any]) -> str:
    """What an event wrote: a new object's spec, or the status fields it changed besides the phase."""
    if "spec" in change:
        spec = change["spec"]
        return spec.get("summary") or spec.get("claim") or spec.get("text") or json.dumps(spec, default=str)
    return json.dumps({key: value for key, value in change.get("status", {}).items() if key != "phase"}, default=str)


st.title("Audit")
st.caption(
    "Who did what in a run, in order: on the control plane, every write to the store (which part created or changed "
    "which object, to which phase, when); on either design, every tool call and the part that made it."
)

names = recorded()
if not names:
    st.info("No recorded run yet.")
    st.stop()
record = pick_record(names, "audit_batch", "audit_run", *st.columns(2))

events = runner.read_events(record)
clock = {event["tick"]: event["time"] for event in events if event["type"] == "metrics"}
stored = [event for event in events if event["type"] == "store"]
calls = [event for event in events if event["type"] == "tool" and event["tool"] != "wait"]
ran = runner.read_batch(record.parent)
st.caption(f"{design(ran) if ran else ''} · {len(stored)} store events · {len(calls)} tool calls")

player, case = st.columns(2)
open_player(record, "audit-player", player)
open_case(record.name.split(".")[0], "audit-case", case)

store, tools = st.tabs(["Store events", "Tool calls"])
with store:
    if not stored:
        st.caption("No store events: the baseline keeps no store, so its tool calls are its record.")
    else:
        kinds = st.multiselect("Kinds", sorted({event["kind"] for event in stored}), placeholder="Every kind")
        parts = st.multiselect("Parts", sorted({event["actor"] for event in stored}), placeholder="Every part", key="audit_store_parts")
        st.dataframe(
            [
                {
                    "Seq": event["seq"],
                    "Time": clock.get(event["tick"], str(event["tick"])),
                    "Part": event["actor"],
                    "Object": f"{event['kind']} {event['name']}",
                    "Version": event["version"],
                    "Phase": label(event["change"].get("status", {}).get("phase", "")),
                    "Wrote": wrote(event["change"]),
                }
                for event in stored
                if (not kinds or event["kind"] in kinds) and (not parts or event["actor"] in parts)
            ],
            hide_index=True,
        )
with tools:
    parts = st.multiselect("Parts", sorted({event["part"] or "plane" for event in calls}), placeholder="Every part", key="audit_tool_parts")
    st.dataframe(
        [
            {
                "Step": event["step"],
                "Time": clock.get(event["tick"], str(event["tick"])),
                "Part": event["part"] or "plane",
                "Tool": event["tool"],
                "Arguments": ", ".join(f"{key}={value}" for key, value in event["args"].items() if value is not None),
                "Error": event["error"] or "",
            }
            for event in calls
            if not parts or (event["part"] or "plane") in parts
        ],
        hide_index=True,
    )
