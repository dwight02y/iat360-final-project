"""Web UI for the Gen Z Slang Translator (Streamlit Community Cloud).

Local run:   GEMINI_API_KEY=... streamlit run streamlit_app.py
Cloud:       put  GEMINI_API_KEY = "..."  in the app's Secrets settings.
"""
import os

import pandas as pd
import streamlit as st

# Streamlit secrets -> environment variables read by core.py (must run before importing core)
for _name in ("GEMINI_API_KEY", "GEMINI_MODEL"):
    try:
        if _name in st.secrets and not os.getenv(_name):
            os.environ[_name] = str(st.secrets[_name])
    except FileNotFoundError:  # no secrets file when running locally with env vars
        break

import core  # noqa: E402

st.set_page_config(page_title="Gen Z Slang Translator", page_icon="💬")


@st.cache_resource(show_spinner="Loading the slang database (first start takes a minute)...")
def load_retriever():
    return core.get_retriever()


load_retriever()

EXAMPLES = [
    "ngl that exam had me cooked fr",
    "She ate that presentation, no crumbs left 💅",
    "bro is lowkey down bad for the barista",
    "what does rizz mean?",
    "wyd rn, wanna grab boba after class?",
]

st.title("💬 Gen Z Slang Translator")
st.write("Type a sentence with Gen Z or internet slang and get it in plain, standard English, "
         "with a short explanation of each term.")
st.caption("Your text is sent to the Google Gemini API (free tier) to generate the answer. This app "
           "does not store it, but Google may use free-tier inputs to improve its products, so do not "
           "enter personal information. Slang changes fast and meanings depend on context, so answers "
           "can be wrong.")

if "text" not in st.session_state:
    st.session_state.text = ""


def _use_example():
    if st.session_state.example:
        st.session_state.text = st.session_state.example


st.pills("Try an example:", EXAMPLES, key="example", on_change=_use_example, wrap=True)

with st.form("translate"):
    text = st.text_area("Slang sentence", key="text", max_chars=core.MAX_CHARS, height=100,
                        placeholder="e.g. ngl that exam had me cooked fr")
    use_rag = st.checkbox("Use retrieved examples (RAG)", value=True)
    submitted = st.form_submit_button("Translate", type="primary")

if submitted:
    with st.spinner("Translating..."):
        r = core.translate(text, k=core.TOP_K if use_rag else 0)

    if r["error"]:
        st.warning(r["error"])
    else:
        st.subheader("Standard English")
        st.markdown(f"### {r['translation']}")
        if r["low_confidence"]:
            st.info("Low confidence: no close examples were found in the database.")
        if r["slang"]:
            st.subheader("Slang explained")
            st.markdown(r["slang"])

    if r["examples"]:
        with st.expander("Retrieved examples"):
            st.table(pd.DataFrame([{"slang example": e["slang"],
                                    "standard English": e["standard"],
                                    "similarity": round(e["score"], 2)}
                                   for e in r["examples"]]),
                     hide_index=True)