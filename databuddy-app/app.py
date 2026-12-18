"""DataBuddy Streamlit app: chat with the single agent, the supervisor team or the swarm.

Run:  streamlit run app.py
"""
import asyncio
import os
import re
import threading

import streamlit as st

from src import config
from src.data.sample_data import generate_sales_csv

st.set_page_config(page_title="DataBuddy", page_icon="📊", layout="wide")
generate_sales_csv(config.DATA_PATH)

EXAMPLES = [
    "Which region has the highest total revenue?",
    "Compare total revenue of Cairo and Delta.",
    "When does our fiscal year start?",
    "Which region is our top performer by the official definition, and how much revenue did it make?",
    "Plot revenue by category as a bar chart.",
    "What is the profit margin of laptops?",
    "I need a ticket for the data team: we want customer counts per region.",
]


class LoopRunner:
    """One asyncio loop in a background thread. Agents keep their Context on this loop across questions."""

    def __init__(self):
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()

    def run(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result()


@st.cache_resource
def get_runner() -> LoopRunner:
    return LoopRunner()


async def _build(mode: str):
    from src.agents.teams import build_team

    return build_team(mode)


def api_key() -> str:
    key = os.getenv("GROQ_API_KEY", "")
    if not key:
        try:
            key = st.secrets.get("GROQ_API_KEY", "")
        except Exception:
            key = ""
    return key


# ---------------- sidebar ----------------
with st.sidebar:
    st.title("📊 DataBuddy")
    st.caption("A team of agents that answers questions about a sales CSV.")
    key = api_key() or st.text_input("Groq API key", type="password", help="Free key at console.groq.com/keys")
    if key:
        os.environ["GROQ_API_KEY"] = key
    mode = st.radio("System", ["supervisor", "swarm", "single"], horizontal=True,
                    help="supervisor: a coordinator delegates. swarm: peers hand off. single: one agent with all tools.")
    st.caption(f"Model: `{config.get_model_name()}`")
    if st.button("New conversation", use_container_width=True):
        st.session_state.pop("teams", None)
        st.session_state.messages = {}
        st.rerun()
    st.subheader("Try")
    for q in EXAMPLES:
        if st.button(q, key=f"ex-{q}", use_container_width=True):
            st.session_state.pending = q
    st.subheader("Tickets")
    try:
        import pandas as pd

        from src.tools import ticket_tools

        tickets = ticket_tools._read()
        if tickets:
            st.dataframe(pd.DataFrame(tickets)[["id", "status", "priority", "title"]], hide_index=True)
        else:
            st.caption("No tickets yet.")
    except Exception as e:  # never break the page because of the side panel
        st.caption(f"(tickets unavailable: {e})")

# ---------------- chat ----------------
st.header(f"Chat with the {mode}")
st.session_state.setdefault("messages", {})
st.session_state.setdefault("teams", {})
history = st.session_state.messages.setdefault(mode, [])

for m in history:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        for img in m.get("images", []):
            st.image(img)
        if m.get("trace"):
            with st.expander("How the team worked"):
                st.code(m["trace"])

prompt = st.chat_input("Ask about the sales data...") or st.session_state.pop("pending", None)
if prompt:
    if not key:
        st.warning("Add your Groq API key in the sidebar first.")
        st.stop()
    history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    runner = get_runner()
    with st.chat_message("assistant"):
        with st.spinner("The team is working (the first question also builds the knowledge base index)..."):
            if mode not in st.session_state.teams:
                st.session_state.teams[mode] = runner.run(_build(mode))
            result = runner.run(st.session_state.teams[mode].ask(prompt))
        st.markdown(result.answer)
        images = [p for p in dict.fromkeys(re.findall(r"outputs/[\w\-.]+\.png", result.answer))
                  if (config.ROOT / p).exists()]
        for img in images:
            st.image(str(config.ROOT / img))
        lines = [result.summary()] + [f"{a:17} -> {t}({kw})" for a, t, kw in result.tool_calls]
        with st.expander("How the team worked"):
            st.code("\n".join(lines))
    history.append({"role": "assistant", "content": result.answer,
                    "images": [str(config.ROOT / i) for i in images], "trace": "\n".join(lines)})
    st.rerun()
