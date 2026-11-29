"""The panel: the one place to run and watch the system. Start it with `uv run streamlit run panel/app.py`."""

import os

import streamlit as st
from dotenv import load_dotenv

from meridian.agent_runtime import PROVIDERS, REPO_ROOT

st.set_page_config(page_title="Meridian control plane", page_icon=":material/hub:", layout="wide")

load_dotenv(REPO_ROOT / ".env")
provider = PROVIDERS.get(os.getenv("MODEL_PROVIDER", "openai"))
# Once per session: a default that flipped on saving a key would move the reader off the Model page.
st.session_state.setdefault("start_on_model", provider is None or not os.getenv(provider.key_variable))

st.navigation(
    {
        "How it works": [
            st.Page("lifecycle.py", title="Lifecycle", icon=":material/account_tree:", default=not st.session_state.start_on_model),
            st.Page("admission.py", title="Admission", icon=":material/rule:"),
        ],
        "Evaluate": [
            st.Page("runs.py", title="Runs", icon=":material/play_circle:"),
            st.Page("proofs.py", title="Proofs", icon=":material/verified:"),
            st.Page("player.py", title="Player", icon=":material/slideshow:"),
            st.Page("compare.py", title="Compare", icon=":material/compare_arrows:"),
            st.Page("cases.py", title="Cases", icon=":material/description:"),
            st.Page("audit.py", title="Audit", icon=":material/fact_check:"),
        ],
        "Setup": [st.Page("model.py", title="Model", icon=":material/smart_toy:", default=st.session_state.start_on_model)],
    }
).run()
