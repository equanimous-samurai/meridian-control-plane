"""Proofs: the deterministic proofs, run from the panel on the stand-ins, each run opening in the player."""

from pathlib import Path
from typing import Any

import streamlit as st

from drawing import STATES, batch_label, ended_early, left_out, opens, outcome, picked, result_columns, sentence, verdict
from evaluation import proofs, runner


def run_label(proof: str, batch: dict[str, Any], record: Path) -> str:
    case, _, number = record.stem.rpartition(".")
    if proof == "crash":
        return f"{number} · " + ("no crash" if number == "0" else f"crashes after operation {number}")
    if "branch" in batch:
        return f"planner {batch['version']['planner']}, branched"
    return "the recorded run" if proof == "branch" else case


def runs(proof: str, folders: list[Path]) -> None:
    """Each recorded run of the proof, to open in the player or its audit."""
    rows = []
    for folder in folders:
        batch = runner.read_batch(folder) or {}
        for record in runner.records(folder):
            result = outcome(str(record), record.stat().st_mtime) or {}
            rows.append({"Run": run_label(proof, batch, record), **result_columns(result, bool(result)), "record": record})
    if not rows:
        return
    index = picked(rows, f"proof_runs_{proof}", height=min(36 * (len(rows) + 1), 300))
    if index is not None:
        opens(rows[index]["record"], f"proof-{proof}")
    else:
        st.caption("Pick a run to open it in the player or see its audit.")


def section(proof: str, live: bool) -> None:
    folder = proofs.latest(proof)
    now = runner.state(folder) if folder else None
    if live != (now in ("starting", "running")):  # The refresh timer belongs to the state: draw the page again.
        st.rerun(scope="app")
    if live:
        st.markdown(f":blue-badge[{now}] {batch_label(folder.name)}")
        st.caption(f"{sum(len(runner.records(item)) for item in proofs.folders(proof))} runs recorded so far.")
        return
    if st.button("Run" if folder is None else "Run again", key=f"run_{proof}", icon=":material/play_arrow:"):
        proofs.launch(proof)
        st.rerun(scope="app")
    if folder is None:
        st.caption("Not run yet.")
        return
    batch = runner.read_batch(folder)
    commit = (batch or {}).get("version", {}).get("commit", "")[:8]
    st.markdown(f":{STATES[now]}-badge[{now}] {batch_label(folder.name)}" + (f" · commit `{commit}`" if commit else ""))
    if now == "stopped":
        ended_early(folder, "proof")
    verdict((batch or {}).get("verdict", []))
    runs(proof, proofs.folders(proof))


@st.cache_data(show_spinner=False)
def grants() -> dict[str, list[str]]:
    return proofs.grants()


def writers() -> None:
    granted = grants()
    st.dataframe(
        [{"Part": part, "Tools": ", ".join(sorted(set(allowed) - proofs.CHANGES)), "Changes the exchange": ", ".join(sorted(set(allowed) & proofs.CHANGES))} for part, allowed in granted.items()],
        hide_index=True,
    )
    finished = [found for proof in proofs.RUNS for found in proofs.folders(proof) if runner.state(found) == "finished"]
    verdict(proofs.writers(granted, finished))


st.title("Proofs")
st.caption(
    "The control plane's mechanisms, proved on the real simulator with scripted stand-ins for the models: no key, no "
    "cost, the same outcome every time. Each proof runs the last commit in its own process as a batch of its own; its "
    "verdict checks the recordings, and each run opens in the player."
)
st.caption(f"Proofs run commit `{runner.head()[:8]}`.{left_out()}")

for proof, prove in proofs.RUNS.items():
    st.subheader(sentence(proofs.PROOFS[proof]), divider="gray")
    st.caption(" ".join(prove.__doc__.split()))
    folder = proofs.latest(proof)
    live = folder is not None and runner.state(folder) in ("starting", "running")
    st.fragment(section, run_every=1 if live else None)(proof, live)

st.subheader("Who can write", divider="gray")
st.caption("What each part of the plane may call, read from the code, and every change in the newest finished proofs above. Runs nothing.")
writers()
