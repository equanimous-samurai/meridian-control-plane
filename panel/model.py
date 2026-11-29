"""Model: the provider and model that run the agents, and the provider's key, saved to the repository's .env."""

import os

import streamlit as st
from dotenv import set_key

from meridian.agent_runtime import PROVIDERS, REPO_ROOT

ENV_FILE = REPO_ROOT / ".env"

st.title("Model")
st.caption("The provider and model that run the agents. Saving writes them to the repository's `.env`, which git ignores, and uses them at once.")

names = list(PROVIDERS)
saved = os.getenv("MODEL_PROVIDER", "openai")
if saved not in PROVIDERS:
    st.warning(f"`.env` names an unknown provider, `{saved}`: pick one and save.")
name = st.radio("Provider", names, index=names.index(saved) if saved in PROVIDERS else 0, horizontal=True, help="`MODEL_PROVIDER` in `.env`.")
provider = PROVIDERS[name]

with st.form("model", clear_on_submit=True, border=False):
    model = st.text_input("Model", os.getenv(provider.model_variable, provider.default),
                          help=f"`{provider.model_variable}` in `.env`. Default: `{provider.default}`.")
    key = st.text_input("API key", type="password", help=f"`{provider.key_variable}` in `.env`. A saved key is never shown.",
                        placeholder="A key is saved: type another to replace it" if os.getenv(provider.key_variable) else "Not saved yet").strip()
    if st.form_submit_button("Save", type="primary"):
        values = {"MODEL_PROVIDER": name, provider.model_variable: model.strip() or provider.default}
        if key:
            values[provider.key_variable] = key
        for variable, value in values.items():
            set_key(ENV_FILE, variable, value)
            os.environ[variable] = value
        st.success(f"Saved: {name}, {values[provider.model_variable]}" + (", and the key." if key else "."))

if not os.getenv(provider.key_variable):
    st.info(f"No `{provider.key_variable}` yet: the agents can't run on {name} until one is saved.")
