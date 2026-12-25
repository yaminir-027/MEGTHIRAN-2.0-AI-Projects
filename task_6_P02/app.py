"""P02 - Megthiran AI Support Agent (end-to-end): chat UI + RAG + tools + escalation + evaluation."""
import os
import pandas as pd
import streamlit as st

import tools
from agent import run_agent, friendly_error
from evaluation import TEST_SET, run_evaluation
from rag import Retriever, load_folder, read_pdf_bytes

BASE = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(page_title="Megthiran AI Support Agent", page_icon="🛟", layout="centered",
                   initial_sidebar_state="collapsed")
st.markdown(
    """
<style>
[data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"] { display: none; }
.stApp { background: linear-gradient(180deg, #EAF0F9 0%, #F8FAFD 45%, #FFFFFF 100%); }
.hero { background: linear-gradient(120deg, #0B2545 0%, #13508F 60%, #1D7FB8 100%);
        padding: 24px 28px; border-radius: 16px; color: #fff; margin-bottom: 14px;
        box-shadow: 0 8px 24px rgba(11,37,69,.25); }
.hero h1 { color: #fff; margin: 0; font-size: 1.7rem; }
.hero p { color: #D6E4F5; margin: 6px 0 0 0; font-size: .93rem; }
[data-testid="stChatMessage"] { background: #fff; border: 1px solid #DCE5F2; border-radius: 14px;
        padding: 14px 16px; box-shadow: 0 2px 8px rgba(19,80,143,.07); }
.badge { display:inline-block; padding:3px 11px; border-radius:999px; font-size:.78rem;
         font-weight:600; margin:2px 6px 2px 0; background:#E3EEFB; color:#0F4C81; }
.badge.warn { background:#FFF1D6; color:#8A5A00; }
</style>
""",
    unsafe_allow_html=True,
)

if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
    from dotenv import load_dotenv
    load_dotenv()
if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
    st.error("GEMINI_API_KEY not found. Add it to your .env file.")
    st.stop()

st.markdown(
    """<div class="hero"><h1>🛟 Megthiran AI Support Agent</h1>
<p>P02 &nbsp;|&nbsp; Answers from official documents, uses tools, and escalates what it cannot solve</p></div>""",
    unsafe_allow_html=True,
)


@st.cache_resource
def build_retriever(extra: tuple) -> Retriever:
    return Retriever(load_folder(os.path.join(BASE, "docs")) + list(extra))


with st.expander("⚙️ Settings and documents"):
    tools.TOP_K = st.slider("Passages to retrieve (top-k)", 2, 10, 6)
    temperature = st.slider("Creativity (temperature)", 0.0, 1.0, 0.1, 0.1)
    uploads = st.file_uploader("Add internship documents (.txt, .md, .pdf)", type=["txt", "md", "pdf"],
                               accept_multiple_files=True)
    extra = []
    for f in uploads or []:
        data = f.getvalue()
        text = read_pdf_bytes(data) if f.name.lower().endswith(".pdf") else data.decode("utf-8", "ignore")
        extra.append((f.name, text))
    retriever = build_retriever(tuple(extra))
    tools.set_retriever(retriever)
    st.caption(f"Indexed {len(retriever.chunks)} passages from {len(retriever.doc_names)} documents: "
               + ", ".join(retriever.doc_names))
    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []


def render(res: dict):
    st.write(res["answer"])
    if res.get("ticket"):
        st.warning(f"🎫 Escalated to the mentor team. Ticket ID: **{res['ticket']}**")
    names = res.get("cited") or sorted({s["source"] for s in res.get("sources", [])})
    if names:
        st.markdown("".join(f'<span class="badge">📄 {n}</span>' for n in names), unsafe_allow_html=True)
    if res.get("steps"):
        with st.expander(f"🔧 Agent steps ({len(res['steps'])} tool calls)"):
            for s in res["steps"]:
                st.markdown(f"**Step {s['step']}: `{s['tool']}`**")
                st.json(s["args"])
                st.code(s["result"])


tab_chat, tab_tickets, tab_eval = st.tabs(["💬 Support chat", "🎫 Escalations", "🧪 Evaluation"])

# ------------------------------------------------------------------ chat
with tab_chat:
    EXAMPLES = ["How long is the internship and how many tasks?",
                "Explain task T4 in AI/ML & Generative AI",
                "I start on 21 Dec 2026. When does my internship end?",
                "What is the monthly stipend?"]
    if not st.session_state.messages:
        st.info("👋 Hi intern! Ask about tasks, projects, submission or the program. "
                "If I cannot find the answer in the documents, I will escalate it to the mentor team.")
        cols = st.columns(2)
        for i, ex in enumerate(EXAMPLES):
            if cols[i % 2].button(ex, key=f"ex{i}", use_container_width=True):
                st.session_state.pending = ex
                st.rerun()

    for m in st.session_state.messages:
        with st.chat_message(m["role"], avatar="🧑‍🎓" if m["role"] == "user" else "🛟"):
            if m["role"] == "user":
                st.write(m["content"])
            else:
                render(m["result"])

    question = st.chat_input("e.g. Which task is the AI agent?") or st.session_state.pop("pending", None)
    if question:
        history = [{"role": m["role"], "text": m["content"]} for m in st.session_state.messages]
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user", avatar="🧑‍🎓"):
            st.write(question)
        with st.chat_message("assistant", avatar="🛟"):
            with st.spinner("Agent is searching and thinking..."):
                try:
                    result = run_agent(question, history, temperature)
                except Exception as e:
                    result = {"answer": f"Sorry, something went wrong: {friendly_error(e)}",
                              "steps": [], "sources": [], "ticket": None}
            render(result)
        st.session_state.messages.append({"role": "assistant", "content": result["answer"], "result": result})
        st.rerun()

# ------------------------------------------------------------------ tickets
with tab_tickets:
    st.caption("Queries the agent could not answer from the documents are logged here for a human mentor.")
    if os.path.exists(tools.TICKETS_CSV):
        df = pd.read_csv(tools.TICKETS_CSV)
        st.metric("Open tickets", int((df["status"] == "Open").sum()))
        st.dataframe(df, use_container_width=True)
        st.download_button("⬇ Download escalations.csv", df.to_csv(index=False), file_name="escalations.csv")
    else:
        st.info("No escalations yet. Ask something that is not in the documents (for example the stipend).")

# ------------------------------------------------------------------ evaluation
with tab_eval:
    st.caption("Runs test questions through the agent and checks: correct escalation, expected facts, "
               "and hallucination (every claim verified against the retrieved passages).")
    chosen = st.multiselect("Test questions", [c["q"] for c in TEST_SET],
                            default=[TEST_SET[i]["q"] for i in (0, 3, 5)])
    st.caption("Each question uses several API calls. On the free tier, run a few at a time.")
    if st.button("Run evaluation", type="primary"):
        cases = [c for c in TEST_SET if c["q"] in chosen]
        if not cases:
            st.warning("Select at least one question.")
        else:
            bar = st.progress(0.0)
            rows = run_evaluation(cases, progress=bar.progress)
            df = pd.DataFrame(rows)
            c1, c2, c3 = st.columns(3)
            c1.metric("Escalation correct", f"{int(df['escalation_ok'].sum())}/{len(df)}")
            c2.metric("Facts correct", f"{int(df['facts_ok'].sum())}/{len(df)}")
            f = df["faithfulness"].dropna()
            c3.metric("Avg faithfulness", round(float(f.mean()), 2) if len(f) else "n/a")
            st.dataframe(df, use_container_width=True)
            st.download_button("⬇ Download results (CSV)", df.to_csv(index=False),
                               file_name="agent_evaluation.csv")