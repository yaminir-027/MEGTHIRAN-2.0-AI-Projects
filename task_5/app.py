import json
import os
import pandas as pd
import streamlit as st
from evaluator import generate, judge_response, check_hallucination, run_prompt_test

st.set_page_config(page_title="AI Evaluation Framework", page_icon="🧪", layout="centered")
BASE = os.path.dirname(os.path.abspath(__file__))

st.markdown(
    """<div style="background:linear-gradient(135deg,#0b5cab,#0a8fd0);padding:22px;
    border-radius:16px;color:white;margin-bottom:12px">
    <h2 style="margin:0">🧪 AI Evaluation Framework</h2>
    <div>Task 5 | Response evaluation, prompt testing and hallucination checks</div></div>""",
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(["✅ Evaluate answer", "🔍 Hallucination check", "⚖️ Prompt A/B test"])

# ---------------- helpers: examples (boxes stay empty until the user asks) ----------------
def load_example_1():
    st.session_state.update(
        q1="What is the penalty for late submission?",
        c1="Interns submit weekly tasks every Friday before 6 PM. Late submissions lose 10% marks.",
        r1="10% marks are deducted.",
        a1="Late submissions lose 10% of the marks.")


def clear_1():
    st.session_state.update(q1="", c1="", r1="", a1="")


def load_example_2():
    st.session_state.update(
        c2="MEGTHIRAN 2.0 is a 25-day internship with 6 tasks and 2 projects.",
        a2="MEGTHIRAN 2.0 is a 25-day internship with 6 tasks. Interns get a stipend of 5000 rupees and a laptop.")


def clear_2():
    st.session_state.update(c2="", a2="")


# ---------------- Tab 1 ----------------
with tab1:
    st.caption("Type your own question and answer, or click 'Try an example'.")
    b1, b2 = st.columns(2)
    b1.button("✨ Try an example", on_click=load_example_1, key="ex1")
    b2.button("🧹 Clear", on_click=clear_1, key="cl1")
    q = st.text_input("Question", key="q1", placeholder="Type the question asked to the AI")
    ctx = st.text_area("Context (optional source text)", height=100, key="c1",
                       placeholder="Paste the source text the answer should be based on (optional)")
    ref = st.text_input("Reference answer (optional)", key="r1",
                        placeholder="The correct answer, if you know it (optional)")
    ans = st.text_area("Answer to evaluate (leave empty to let Gemini answer)", height=90, key="a1",
                       placeholder="Paste the AI answer you want to score")
    if st.button("Evaluate", type="primary", key="b1"):
        if not q.strip():
            st.warning("Please enter a question first.")
        else:
            try:
                with st.spinner("Evaluating..."):
                    if not ans.strip():
                        ans = generate(f"Context: {ctx}\n\nQuestion: {q}\nAnswer briefly.")
                        st.info(f"Generated answer: {ans}")
                    res = judge_response(q, ans, ref, ctx)
                if "error" in res:
                    st.error(res["error"])
                else:
                    st.metric("Overall score (1-5)", res["overall"])
                    cols = st.columns(4)
                    for col, k in zip(cols, ["relevance", "accuracy", "completeness", "clarity"]):
                        col.metric(k.title(), res.get(k))
                    st.write("**Judge reasoning:**", res.get("reasoning"))
            except Exception as e:
                st.error(f"Error: {e}")

# ---------------- Tab 2 ----------------
with tab2:
    st.caption("Check whether an AI answer contains facts that are NOT in the source text.")
    b1, b2 = st.columns(2)
    b1.button("✨ Try an example", on_click=load_example_2, key="ex2")
    b2.button("🧹 Clear", on_click=clear_2, key="cl2")
    ctx2 = st.text_area("Source context (ground truth)", height=110, key="c2",
                        placeholder="Paste the true source text here")
    ans2 = st.text_area("AI answer to check", height=90, key="a2",
                        placeholder="Paste the AI answer to verify against the source")
    if st.button("Check hallucination", type="primary", key="b2"):
        if not ctx2.strip() or not ans2.strip():
            st.warning("Please fill both the source context and the AI answer.")
        else:
            try:
                with st.spinner("Verifying claims..."):
                    res = check_hallucination(ctx2, ans2)
                c1, c2, c3 = st.columns(3)
                c1.metric("Faithfulness", res["faithfulness"])
                c2.metric("Hallucinated claims", res["hallucinated_claims"])
                c3.metric("Word overlap", res["overlap"])
                icon = {"supported": "🟢", "unsupported": "🟡", "contradicted": "🔴"}
                for c in res.get("claims", []):
                    st.write(f"{icon.get(c.get('verdict'), '⚪')} **{c.get('verdict')}**: {c.get('claim')}")
                    st.caption(f"Evidence: {c.get('evidence')}")
            except Exception as e:
                st.error(f"Error: {e}")

# ---------------- Tab 3 ----------------
with tab3:
    st.caption("Compare two prompt styles on the same test cases. Sample test cases and prompts are pre-loaded; edit them or just click Run prompt test. Use {context} and {question}.")
    with open(os.path.join(BASE, "test_cases.json"), encoding="utf-8") as f:
        default_cases = json.load(f)
    cases_txt = st.text_area("Test cases (JSON)", json.dumps(default_cases, indent=2), height=180)
    pa = st.text_area("Prompt A (basic)",
                      "You are a helpful assistant. Answer the question as helpfully as you can.\n\n"
                      "Context: {context}\n\nQuestion: {question}\nAnswer:", height=110)
    pb = st.text_area(
        "Prompt B (strict)",
        "Answer ONLY using the context below. If the answer is not in the context, say "
        "'The information is not available in the provided context.'\n\n"
        "Context: {context}\n\nQuestion: {question}\nShort answer:", height=130)
    n_cases = st.number_input("How many test cases to run (from the top)", 1, 10, 2,
                              help="Free Gemini tier allows 15 requests/minute. Each case uses 6 calls "
                                   "(2 prompts x answer, judge, hallucination check), so 2 cases take about 1 minute.")
    if st.button("Run prompt test", type="primary", key="b3"):
        try:
            cases = json.loads(cases_txt)[:int(n_cases)]
            bar = st.progress(0.0)
            rows = run_prompt_test({"A (basic)": pa, "B (strict)": pb}, cases, progress=bar.progress)
            df = pd.DataFrame(rows)
            st.subheader("Average scores")
            avg = df.groupby("prompt")[["overall", "accuracy", "faithfulness"]].mean().round(2)
            st.dataframe(avg)
            try:
                st.bar_chart(avg, stack=False)
            except TypeError:
                st.bar_chart(avg)
            rank = avg.fillna(0).sort_values(["overall", "faithfulness"], ascending=False)
            top, second = rank.iloc[0], rank.iloc[1]
            if top["overall"] == second["overall"] and top["faithfulness"] == second["faithfulness"]:
                st.info("It is a tie: both prompts performed equally on these test cases. "
                        "Add harder cases, for example a question whose answer is NOT in the context.")
            else:
                st.success(f"Best prompt (by overall score, then faithfulness): {rank.index[0]}")
            st.subheader("Detailed results")
            st.dataframe(df)
            st.download_button("⬇ Download results (CSV)", df.to_csv(index=False),
                               file_name="evaluation_results.csv")
        except json.JSONDecodeError:
            st.error("Test cases JSON is invalid.")
        except Exception as e:
            st.error(f"Error: {e}")