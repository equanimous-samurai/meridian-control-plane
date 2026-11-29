"""Cases: a case's input (its case file), what's expected (its check file), and what every recorded run obtained."""

from typing import Any

import streamlit as st

from drawing import batch_label, design, opens, outcome, picked, proof, result_columns
from evaluation import runner
from evaluation.monitors import MONITORS, read_monitors
from meridian import load_scenario
from meridian.agent_runtime import find_solution


def obtained(case: str) -> list[dict[str, Any]]:
    """Every finished recording of the case on the model, proofs aside, newest batch first."""
    rows = []
    for folder in runner.batches():
        records = runner.records(folder, case)
        if not records or proof(folder):
            continue
        batch, monitored = runner.read_batch(folder), read_monitors(folder)
        for record in records:
            result = outcome(str(record), record.stat().st_mtime)
            if result is None:
                continue
            watched = monitored.get(record.stem, {})
            rows.append(
                {
                    "Batch": batch_label(folder.name),
                    "Design": design(batch) if batch else "",
                    "Run": int(record.stem.rpartition(".")[2]),
                    **result_columns(result),
                    "Input tokens": result.get("tokens", {}).get("input"),
                    "Cost": result.get("tokens", {}).get("cost"),
                    "Monitors": ", ".join(label for key, label in MONITORS.items() if watched.get(key)),
                    "record": record,
                }
            )
    return rows


st.title("Cases")
st.caption("A case's input (its case file), what's expected (its check file), and what every recorded run of it obtained on the model, on either design.")

paths = {path.stem: path for folder in runner.case_folders() for path in runner.cases_in(folder)}
if st.session_state.get("case") not in paths:
    st.session_state.case = next(iter(paths))
st.selectbox("Case", list(paths), key="case")
path = paths[st.session_state.case]
scenario = load_scenario(path)
st.subheader(scenario.title)
st.caption(f"`{path.relative_to(runner.REPO_ROOT)}` · {scenario.date} at {scenario.start_time} · incident {scenario.incident['id']}: {scenario.incident['summary']}")

given, expected, got = st.tabs(["Input", "Expected", "Obtained"])
with given:
    st.code(path.read_text(encoding="utf-8"), language="yaml")
with expected:
    check = find_solution(scenario.scenario_id, scenario_path=path)
    if check is None:
        st.caption("This case has no check file.")
    else:
        st.caption(f"`{check.relative_to(runner.REPO_ROOT)}`")
        st.code(check.read_text(encoding="utf-8"), language="yaml")
with got:
    rows = obtained(st.session_state.case)
    if not rows:
        st.info("No recorded run of this case yet.")
    else:
        index = picked(rows, "case_runs", column_config={"Input tokens": st.column_config.NumberColumn(format="localized"), "Cost": st.column_config.NumberColumn(format="$%.4f")})
        if index is not None:
            row = rows[index]
            st.markdown(f"**{row['Batch']}, run {row['Run']}**: {row['Result']}, {row['Status']}")
            opens(row["record"], "case")
        else:
            st.caption("Pick a run to open it in the player or see its audit.")
