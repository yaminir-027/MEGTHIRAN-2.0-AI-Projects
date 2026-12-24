"""Task 2 - Domain-specific RAG knowledge assistant (grounded Q&A over documents).
Flow: question -> retrieve top chunks from docs/ -> Gemini answers ONLY from those chunks -> cited answer."""
import json
import os
import re
import time

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

from rag import Retriever, load_folder, read_pdf_bytes

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

SYSTEM_PROMPT = """
You are the Megthiran Knowledge Assistant (RAG). Answer ONLY from the numbered CONTEXT passages.
Rules:
- If the answer is not in the context, set "found" to false and say you could not find it. Never guess.
- Cite the passages you used with their numbers, like [1] or [2][3], inside the answer.
- Put lists in "items" IN ORDER, one short item each. List EVERY item that appears in the context
  (for example all six tasks T1-T6 and all three projects P01-P03 when present).
- Use the labels T1.. / P01.. ONLY for real tasks and projects written that way in the context.
  For other topics (benefits, steps, packages) use a plain topic title with no T/P label.
- Do NOT say how many items exist (like "four tasks") unless the context says it. If a list in the
  context looks cut off, say that more items may exist in the documents.
- For broad questions (like "tell about internship") prefer the MEGTHIRAN 2.0 information
  (25 days, 6 tasks, 2 projects) over general website text.
- "answer" is a short 1-2 sentence summary. Use simple English.
Return ONLY valid JSON:
{
  "answer": "short summary with [1] style citations",
  "items": [{"title": "T1 - short title", "detail": "one clear sentence [1]"}],
  "found": true or false,
  "citations": [1, 2]
}
"""

st.set_page_config(page_title="Megthiran Knowledge Assistant", page_icon="📚", layout="centered",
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
.item { background:#F3F7FD; border-left:4px solid #13508F; border-radius:8px; padding:9px 13px; margin:7px 0; }
.item b { color:#0B2545; }
.badge { display:inline-block; padding:3px 11px; border-radius:999px; font-size:.78rem;
         font-weight:600; margin:2px 6px 2px 0; background:#E3EEFB; color:#0F4C81; }
.badge.ok { background:#DDF4E4; color:#17703A; }
.badge.no { background:#FDE0E0; color:#A12626; }
</style>
""",
    unsafe_allow_html=True,
)

if not API_KEY:
    st.error("GEMINI_API_KEY not found. Add it to your .env file.")
    st.stop()

st.markdown(
    """<div class="hero"><h1>📚 Megthiran Knowledge Assistant</h1>
<p>Task 2 &nbsp;|&nbsp; RAG: answers only from your documents, with sources</p></div>""",
    unsafe_allow_html=True,
)


@st.cache_resource
def build_retriever(extra: tuple) -> Retriever:
    return Retriever(load_folder("docs") + list(extra))


with st.expander("⚙️ Settings and documents"):
    top_k = st.slider("Passages to retrieve (top-k)", 2, 10, 6)
    temperature = st.slider("Creativity (temperature)", 0.0, 1.0, 0.1, 0.1)
    uploads = st.file_uploader("Add your own documents (.txt, .md, .pdf)", type=["txt", "md", "pdf"],
                               accept_multiple_files=True)
    extra = []
    for f in uploads or []:
        data = f.getvalue()
        text = read_pdf_bytes(data) if f.name.lower().endswith(".pdf") else data.decode("utf-8", "ignore")
        extra.append((f.name, text))
    retriever = build_retriever(tuple(extra))
    st.caption(f"Indexed {len(retriever.chunks)} passages from {len(retriever.doc_names)} documents: "
               + ", ".join(retriever.doc_names))
    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []


def parse_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(), flags=re.MULTILINE).strip()
    try:
        return json.loads(text)
    except Exception:
        a, b = text.find("{"), text.rfind("}")
        if a != -1 and b > a:
            try:
                return json.loads(text[a:b + 1])
            except Exception:
                pass
    return {"answer": text, "items": [], "found": True, "citations": []}


def ask_with_context(question: str, hits: list[dict], temp: float) -> dict:
    context = "\n\n".join(f"[{i}] (source: {h['source']})\n{h['text']}" for i, h in enumerate(hits, 1))
    client = genai.Client(api_key=API_KEY)
    config = types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=temp,
                                         response_mime_type="application/json")
    for attempt in range(4):  # retry when Google is busy (503)
        try:
            response = client.models.generate_content(
                model=MODEL, contents=f"CONTEXT:\n{context}\n\nQUESTION: {question}", config=config)
            return parse_json(response.text)
        except Exception as e:
            msg = str(e)
            if ("503" in msg or "UNAVAILABLE" in msg) and attempt < 3:
                time.sleep(2 * (attempt + 1))
                continue
            raise


def render(msg: dict):
    data, hits = msg["data"], msg["hits"]
    if data.get("answer"):
        st.write(data["answer"])
    for i, item in enumerate(data.get("items", []), 1):
        st.markdown(f'<div class="item"><b>{i}. {item.get("title", "")}</b><br>{item.get("detail", "")}</div>',
                    unsafe_allow_html=True)
    found = data.get("found", True)
    badges = f'<span class="badge {"ok" if found else "no"}">{"✔ grounded in documents" if found else "✖ not found in documents"}</span>'
    used = data.get("citations") or []
    for n in used:
        if isinstance(n, int) and 1 <= n <= len(hits):
            badges += f'<span class="badge">[{n}] {hits[n - 1]["source"]}</span>'
    st.markdown(badges, unsafe_allow_html=True)
    if hits:
        with st.expander(f"📎 Retrieved passages ({len(hits)}) - proof of grounding"):
            for i, h in enumerate(hits, 1):
                st.markdown(f"**[{i}] {h['source']}** &nbsp; relevance {h['score']:.2f}")
                st.caption(h["text"])


if not st.session_state.messages:
    st.info("👋 Ask anything about the Megthiran program. Answers come only from the documents in the docs folder.")
for m in st.session_state.messages:
    with st.chat_message(m["role"], avatar="🧑‍🎓" if m["role"] == "user" else "📚"):
        if m["role"] == "user":
            st.write(m["content"])
        else:
            render(m)

question = st.chat_input("e.g. Which task is the RAG assistant?")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.write(question)
    with st.chat_message("assistant", avatar="📚"):
        with st.spinner("Searching documents..."):
            hits = retriever.search(question, k=top_k)
            if not hits:
                data = {"answer": "I could not find this in the documents.", "items": [], "found": False, "citations": []}
            else:
                try:
                    data = ask_with_context(question, hits, temperature)
                except Exception as e:
                    msg = str(e)
                    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                        msg = "Gemini free quota is used up for now. Wait 1-2 minutes and try again."
                    elif "503" in msg or "UNAVAILABLE" in msg:
                        msg = "Google's AI model is busy. Please wait a minute and ask again."
                    data = {"answer": f"Sorry, something went wrong: {msg}", "items": [], "found": False, "citations": []}
        message = {"role": "assistant", "content": data.get("answer", ""), "data": data, "hits": hits}
        render(message)
    st.session_state.messages.append(message)