import os
import streamlit as st
from agent import run_agent
from tools import SAMPLES, OUTPUTS, list_documents

st.set_page_config(page_title="AI Operations Agent", page_icon="🤖", layout="centered")

st.markdown(
    """<div style="background:linear-gradient(135deg,#0b5cab,#0a8fd0);padding:22px;
    border-radius:16px;color:white;margin-bottom:12px">
    <h2 style="margin:0">🤖 AI Operations Agent</h2>
    <div>Task 4 | A tool-using agent that plans and performs multi-step tasks</div></div>""",
    unsafe_allow_html=True,
)

with st.expander("Tools & documents", expanded=False):
    st.write("**Tools:** list_documents, read_document, search_in_document, "
             "calculator, get_current_datetime, save_report")
    up = st.file_uploader("Add a document", type=["pdf", "docx", "txt", "md"])
    if up:
        with open(os.path.join(SAMPLES, up.name), "wb") as f:
            f.write(up.getbuffer())
        st.success(f"Added {up.name}")
    st.write("**Available documents:**", list_documents() or "none yet")

examples = [
    "-",
    "List the documents, read the email and give me all action items with owners.",
    "Summarize the first document in 5 bullets and save it as summary.md",
    "What is today's date? Then calculate how many days are left until 31 December 2026.",
]
choice = st.selectbox("Try an example goal", examples)
goal = st.text_area("Your goal", value="" if choice == "-" else choice, height=100)

if st.button("Run agent", type="primary"):
    if not goal.strip():
        st.warning("Enter a goal first.")
    else:
        box = st.container()
        with st.spinner("Agent is working..."):
            def show(step):
                with box.expander(f"Step {step['step']}: 🔧 {step['tool']}", expanded=False):
                    st.json(step["args"])
                    st.code(step["result"])
            try:
                out = run_agent(goal, on_step=show)
                st.success(f"Done in {len(out['steps'])} tool call(s)")
                st.subheader("Final answer")
                st.write(out["answer"])
            except Exception as e:
                st.error(f"Error: {e}")

saved = sorted(os.listdir(OUTPUTS))
if saved:
    st.divider()
    st.caption("Saved reports")
    for name in saved:
        with open(os.path.join(OUTPUTS, name), encoding="utf-8") as f:
            st.download_button(f"⬇ {name}", f.read(), file_name=name, key=name)