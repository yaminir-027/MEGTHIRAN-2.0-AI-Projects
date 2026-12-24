"""Task 3 - AI Document Intelligence Pipeline: upload a document -> structured insights."""
import json
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from pipeline import STYLES, ENTITY_KEYS, analyze_document, make_llm, read_document, to_markdown

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
SAMPLES = Path(__file__).parent / "samples"

st.set_page_config(page_title="Document Intelligence", page_icon="🧠", layout="centered",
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
.card { background:#fff; border:1px solid #DCE5F2; border-radius:14px; padding:16px 18px;
        box-shadow: 0 2px 8px rgba(19,80,143,.07); margin-bottom:10px; }
.point { background:#F3F7FD; border-left:4px solid #13508F; border-radius:8px; padding:8px 13px; margin:6px 0; }
.chip { display:inline-block; padding:3px 11px; border-radius:999px; font-size:.8rem; font-weight:600;
        margin:3px 5px 3px 0; background:#E3EEFB; color:#0F4C81; }
.chip.green { background:#DDF4E4; color:#17703A; } .chip.amber { background:#FFF1D6; color:#8A5A00; }
.chip.red { background:#FDE0E0; color:#A12626; }
</style>
""",
    unsafe_allow_html=True,
)

if not API_KEY:
    st.error("GEMINI_API_KEY not found. Add it to your .env file.")
    st.stop()

st.markdown(
    """<div class="hero"><h1>🧠 Document Intelligence</h1>
<p>Task 3 &nbsp;|&nbsp; Upload a document and get a summary, key details, entities and action items</p></div>""",
    unsafe_allow_html=True,
)

with st.expander("⚙️ Settings"):
    style = st.selectbox("Summary style", list(STYLES), index=1)
    temperature = st.slider("Creativity (temperature)", 0.0, 1.0, 0.1, 0.1)

# ---------- Input ----------
uploaded = st.file_uploader("Upload a document (PDF, DOCX, TXT, MD)", type=["pdf", "docx", "txt", "md"])
sample_names = sorted(p.name for p in SAMPLES.glob("*") if p.is_file())
sample = st.selectbox("...or try a sample document", ["-"] + sample_names)

name, data = None, None
if uploaded is not None:
    name, data = uploaded.name, uploaded.getvalue()
elif sample != "-":
    name, data = sample, (SAMPLES / sample).read_bytes()

if "result" not in st.session_state:
    st.session_state.result = None

if name and st.button("🔍 Analyze document", type="primary"):
    st.session_state.result = None
    with st.status(f"Analyzing {name} ...", expanded=True) as status:
        try:
            doc = read_document(name, data)
            pages = f", {doc['pages']} page(s)" if doc["pages"] else ""
            st.write(f"📄 Read {doc['kind']} file{pages}: {len(doc['text']):,} characters")
            llm = make_llm(API_KEY, MODEL)
            result = analyze_document(doc["text"], style, llm, temperature, log=st.write)
            st.session_state.result = {"name": name, "data": result, "text": doc["text"]}
            status.update(label="Done! Your insights are ready below.", state="complete")
        except Exception as e:
            msg = str(e)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                msg = "Gemini free quota is used up for now. Wait 1-2 minutes and try again."
            elif "503" in msg or "UNAVAILABLE" in msg:
                msg = "Google's AI model is busy. Please wait a minute and try again."
            status.update(label="Something went wrong", state="error")
            st.error(msg)

# ---------- Results ----------
res = st.session_state.result
if res:
    r, fname = res["data"], res["name"]
    meta = r.get("_meta", {})
    conf = r.get("confidence", "medium")
    cls = {"high": "green", "medium": "amber", "low": "red"}.get(conf, "")
    st.markdown(f"### {r.get('title') or fname}")
    st.markdown(
        f'<span class="chip">{r.get("document_type", "other")}</span>'
        f'<span class="chip {cls}">confidence: {conf}</span>'
        f'<span class="chip">tone: {r.get("tone", "-")}</span>'
        f'<span class="chip">{meta.get("characters", 0):,} characters</span>',
        unsafe_allow_html=True,
    )

    t1, t2, t3, t4, t5, t6 = st.tabs(["📝 Summary", "🔑 Key details", "🏷️ Entities", "✅ Actions", "🧾 Text", "🧩 JSON"])
    with t1:
        st.markdown(f'<div class="card">{r.get("summary", "")}</div>', unsafe_allow_html=True)
        if r.get("topics"):
            st.markdown("".join(f'<span class="chip">{t}</span>' for t in r["topics"]), unsafe_allow_html=True)
        if r.get("missing_info"):
            st.markdown("**Not stated in the document**")
            for m in r["missing_info"]:
                st.markdown(f"- {m}")
    with t2:
        st.markdown("**Key points**")
        for i, p in enumerate(r.get("key_points", []), 1):
            st.markdown(f'<div class="point"><b>{i}.</b> {p}</div>', unsafe_allow_html=True)
        if r.get("important_facts"):
            st.markdown("**Important facts**")
            st.table([{"Fact": f.get("label", ""), "Value": f.get("value", "")} for f in r["important_facts"]])
    with t3:
        ents = r.get("entities", {})
        if not any(ents.values()):
            st.info("No entities found.")
        for k in ENTITY_KEYS:
            if ents.get(k):
                st.markdown(f"**{k.title()}**")
                st.markdown("".join(f'<span class="chip">{v}</span>' for v in ents[k]), unsafe_allow_html=True)
        st.caption(f"Validation: {meta.get('unsupported_removed', 0)} unsupported AI detail(s) removed; "
                   f"{meta.get('regex_found', 0)} rule-based detail(s) added.")
    with t4:
        items = r.get("action_items", [])
        if items:
            st.table([{"Task": a.get("task", ""), "Owner": a.get("owner", ""), "Deadline": a.get("deadline", "")} for a in items])
        else:
            st.info("No action items found in this document.")
    with t5:
        st.text_area("Extracted text (first 6,000 characters)", res["text"][:6000], height=300)
    with t6:
        st.json(r)

    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Download JSON", json.dumps(r, indent=2, ensure_ascii=False),
                       file_name=f"{Path(fname).stem}_insights.json", mime="application/json")
    c2.download_button("⬇️ Download report (.md)", to_markdown(r, fname),
                       file_name=f"{Path(fname).stem}_report.md", mime="text/markdown")