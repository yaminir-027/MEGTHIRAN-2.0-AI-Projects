"""Task 1 (Upgraded v3) - Megthiran Intern Helper.
Structured prompting, prompt modes, chat history, ordered answers, and a
knowledge/ folder that you can fill with text from the Megthiran website."""
import json
import os
import re
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
KNOWLEDGE_DIR = Path(__file__).parent / "knowledge"


@st.cache_data
def load_knowledge() -> str:
    """Read every .txt/.md file in the knowledge folder."""
    parts = []
    for p in sorted(KNOWLEDGE_DIR.glob("*")):
        if p.suffix.lower() in (".txt", ".md"):
            parts.append(f"--- FILE: {p.name} ---\n{p.read_text(encoding='utf-8')}")
    return "\n\n".join(parts)


BASE_PROMPT = """
ROLE: You are the Megthiran Intern Helper for the MEGTHIRAN 2.0 internship program by
Megsyra Solutions (25 days, 6 tasks, choose any 2 of 3 projects, then submission and evaluation).

RULES:
- For Megthiran / Megsyra program facts (tasks, projects, packages, prices, deadlines,
  contacts), use ONLY the KNOWLEDGE below. If it is not there, say you don't have it and
  suggest checking the Drive folder or contacting the coordinator. Never guess or invent
  deadlines, links, fees or policies.
- For general questions (concepts, tools, tutorials, how to build something, other topics),
  you may use Google Search when it is available, and answer clearly.
- If the website (MEGTHIRAN 1.0) info conflicts with the MEGTHIRAN 2.0 email/Drive info, use the 2.0 info and briefly mention the difference.
- Use simple, clear English. Keep it short and well organised.
- ALWAYS put lists in the "items" array, IN ORDER (T1 to T6, P01 to P03, step 1, 2, 3...),
  one item per task/project/step. Never squeeze a list into the "answer" text.
- "answer" is a short 1-2 sentence summary only.
- Use earlier messages in the conversation for context.
- If unsure or it needs program staff, set needs_escalation to true.

OUTPUT FORMAT: Return ONLY valid JSON:
{
  "answer": "short summary",
  "items": [{"title": "T1 - short title", "detail": "one clear sentence"}],
  "category": "task | project | submission | technical | other",
  "confidence": "high | medium | low",
  "next_steps": ["string", "string"],
  "needs_escalation": true or false
}
"""

MODES = {
    "Task Helper": {
        "icon": "🧩",
        "desc": "Understand and complete the 6 tasks (T1-T6).",
        "prompt": "MODE: TASK HELPER. Explain tasks in order with a simple approach, tools and the deliverable.",
        "placeholder": "e.g. Tell me the tasks for the UI/UX domain",
    },
    "Project Guide": {
        "icon": "🚀",
        "desc": "Compare projects and plan the chosen two.",
        "prompt": "MODE: PROJECT GUIDE. Help choose and plan projects: compare options, features and a timeline.",
        "placeholder": "e.g. Which two projects are easiest to combine?",
    },
    "Submission Helper": {
        "icon": "📤",
        "desc": "Prepare reports, screenshots and final submission.",
        "prompt": "MODE: SUBMISSION HELPER. Give an ordered checklist for deliverables, README, screenshots and report. Do not invent links or deadlines.",
        "placeholder": "e.g. What should I include in my final submission?",
    },
}

st.set_page_config(
    page_title="Megthiran Intern Helper",
    page_icon="🎓",
    layout="centered",
    initial_sidebar_state="collapsed",
)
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
.item { background:#F3F7FD; border-left:4px solid #13508F; border-radius:8px;
        padding:9px 13px; margin:7px 0; }
.item b { color:#0B2545; }
.badge { display:inline-block; padding:3px 11px; border-radius:999px; font-size:.78rem;
         font-weight:600; margin-right:6px; background:#E3EEFB; color:#0F4C81; }
.badge.high { background:#DDF4E4; color:#17703A; }
.badge.medium { background:#FFF1D6; color:#8A5A00; }
.badge.low { background:#FDE0E0; color:#A12626; }
</style>
""",
    unsafe_allow_html=True,
)

if not API_KEY:
    st.error("GEMINI_API_KEY not found. Add it to your .env file.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------- Controls on the main page (no sidebar) ----------
mode_name = st.radio(
    "Mode",
    list(MODES),
    format_func=lambda m: f"{MODES[m]['icon']} {m}",
    horizontal=True,
    label_visibility="collapsed",
)
mode = MODES[mode_name]
st.markdown(
    f"""<div class="hero"><h1>🎓 Megthiran Intern Helper</h1>
<p>{mode['icon']} {mode_name} &nbsp;|&nbsp; {mode['desc']}</p></div>""",
    unsafe_allow_html=True,
)

with st.expander("⚙️ Settings"):
    temperature = st.slider("Creativity (temperature)", 0.0, 1.0, 0.2, 0.1)
    use_web = st.checkbox("🌐 Use Google Search for general questions", value=True)
    st.caption(f"Knowledge files loaded: {len(list(KNOWLEDGE_DIR.glob('*.txt')))} (folder: knowledge/)")
    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()


def parse_json(text: str) -> dict:
    """Parse the model's JSON, even if it is wrapped in text or code fences."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    try:
        return json.loads(text)
    except Exception:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except Exception:
                pass
    return {"answer": text, "items": [], "category": "other", "confidence": "medium",
            "next_steps": [], "needs_escalation": False}


def ask_llm(history: list[dict], mode_prompt: str, temp: float, use_web: bool) -> dict:
    contents = []
    for m in history[-12:]:
        role = "user" if m["role"] == "user" else "model"
        contents.append(types.Content(role=role, parts=[types.Part(text=m["content"])]))
    system = BASE_PROMPT + "\n" + mode_prompt + "\n\nKNOWLEDGE:\n" + load_knowledge()
    if use_web:
        system += "\n\nGoogle Search is ON. Reply with ONLY the JSON object, nothing else."
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=temp,
            tools=[types.Tool(google_search=types.GoogleSearch())],
        )
    else:
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=temp,
            response_mime_type="application/json",
        )
    client = genai.Client(api_key=API_KEY)
    try:
        response = client.models.generate_content(model=MODEL, contents=contents, config=config)
    except Exception as e:
        # Google Search often has no free quota: retry once without it
        if use_web and ("429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)):
            return ask_llm(history, mode_prompt, temp, use_web=False)
        raise
    data = parse_json(response.text or "")

    # Collect Google sources (if the search tool was used)
    sources = []
    try:
        meta = response.candidates[0].grounding_metadata
        for ch in (meta.grounding_chunks or [])[:5]:
            if ch.web and ch.web.uri:
                sources.append({"title": ch.web.title or ch.web.uri, "uri": ch.web.uri})
    except Exception:
        pass
    data["sources"] = sources
    return data


def render_assistant(data: dict):
    if data.get("answer"):
        st.write(data["answer"])
    for i, item in enumerate(data.get("items", []), start=1):
        st.markdown(
            f'<div class="item"><b>{i}. {item.get("title", "")}</b><br>{item.get("detail", "")}</div>',
            unsafe_allow_html=True,
        )
    conf = data.get("confidence", "medium")
    st.markdown(
        f'<span class="badge">{data.get("category", "other")}</span>'
        f'<span class="badge {conf}">confidence: {conf}</span>',
        unsafe_allow_html=True,
    )
    steps = data.get("next_steps", [])
    if steps:
        st.markdown("**Next steps**")
        for n, s in enumerate(steps, start=1):
            st.markdown(f"{n}. {s}")
    if data.get("needs_escalation"):
        st.warning("This may need help from the program coordinator.")
    if data.get("sources"):
        st.markdown("**🌐 Sources**")
        for src in data["sources"]:
            st.markdown(f"- [{src['title']}]({src['uri']})")


if not st.session_state.messages:
    st.info(f"👋 Hi! You're in **{mode_name}** mode. Type your question below and press Enter.")

for m in st.session_state.messages:
    with st.chat_message(m["role"], avatar="🧑‍🎓" if m["role"] == "user" else "🎓"):
        if m["role"] == "user":
            st.write(m["content"])
        else:
            render_assistant(m["data"])

question = st.chat_input(mode["placeholder"])
if question:
    st.session_state.messages.append({"role": "user", "content": question, "data": None})
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.write(question)
    with st.chat_message("assistant", avatar="🎓"):
        with st.spinner("Thinking..."):
            try:
                data = ask_llm(st.session_state.messages, mode["prompt"], temperature, use_web)
            except Exception as e:
                msg = str(e)
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    msg = "Gemini free quota is used up for now. Wait 1-2 minutes and try again. If it keeps happening, wait until tomorrow or use a new API key."
                data = {
                    "answer": f"Sorry, something went wrong: {msg}",
                    "items": [],
                    "category": "other",
                    "confidence": "low",
                    "next_steps": ["Wait a minute, then ask again.", "Check your API key and internet if it keeps failing."],
                    "needs_escalation": False,
                }
        render_assistant(data)
    st.session_state.messages.append({"role": "assistant", "content": json.dumps(data), "data": data})