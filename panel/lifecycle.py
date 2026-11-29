"""Lifecycle: each kind of object's phases and moves, drawn from the table the store enforces."""

import streamlit as st

from control_plane.lifecycle import MOVES
from drawing import PARTS, diagram, label

st.title("Lifecycle")
st.caption("Every phase change an object can make, which part makes it, and when, read from `control_plane/lifecycle.py`. The store refuses any other move.")
kinds = list(dict.fromkeys(move.kind for move in MOVES))
kind = st.segmented_control("Object", kinds, default="Declaration", required=True)
moves = [move for move in MOVES if move.kind == kind]

st.graphviz_chart(diagram(moves))
st.caption("Arrows take the colour of the part that makes the move. A double border ends the object's life: green as hoped, red when it stops.")
st.table(
    [
        {"From": " or ".join(label(source) for source in move.sources), "To": label(move.target), "By": f":{PARTS[move.by][0]}-badge[{move.by}]", "When": move.when}
        for move in moves
    ],
    border="horizontal",
    hide_index=True,
)
if any(move.target == "rejected" for move in moves):
    st.page_link("admission.py", label="The rules that decide between admitted and rejected", icon=":material/rule:")
