"""Admission: the rules every finding and declaration must pass before it is stored, read from the code."""

import streamlit as st

from control_plane.admission import RULES

KINDS = {"Finding": "blue", "Declaration": "violet", "Tickets": "orange"}


def title(name: str) -> str:
    return name.replace("_", " ").capitalize()


st.title("Admission")
st.caption(
    "The rules a proposal must pass to be stored, in the order they run, read from `control_plane/admission.py`. "
    "One that breaks a rule is stored as rejected, with the rule's reason."
)
st.page_link("lifecycle.py", label="Admission decides each finding's and declaration's first move: admitted or rejected", icon=":material/account_tree:")

numbered = list(enumerate(RULES, start=1))
for row in range(0, len(numbered), 2):
    for column, (number, (applies_to, check)) in zip(st.columns(2), numbered[row : row + 2]):
        with column.container(border=True):
            st.markdown(f"**{number} · {title(check.__name__)}**")
            st.write(check.__doc__)
            st.markdown(" ".join(f":{KINDS[kind.__name__]}-badge[{kind.__name__}]" for kind in applies_to))
