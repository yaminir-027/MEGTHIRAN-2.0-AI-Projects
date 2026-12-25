"""Quality checks for the agent: escalation correctness, expected facts, hallucination (faithfulness)."""
import json
import re
import time
from google.genai import types
import agent
import tools

TEST_SET = [
    {"q": "How long is the MEGTHIRAN 2.0 internship and how many tasks and projects are there?",
     "escalate": False, "keywords": ["25", "6", "2"]},
    {"q": "What is task T4 in AI/ML & Generative AI?",
     "escalate": False, "keywords": ["agent"]},
    {"q": "What are the three projects in AI/ML & Generative AI?",
     "escalate": False, "keywords": ["knowledge assistant", "support agent", "operations agent"]},
    {"q": "Which email should I use for customer support?",
     "escalate": False, "keywords": ["customerservice.megsyra@gmail.com"]},
    {"q": "What is the flow of the internship?",
     "escalate": False, "keywords": ["submission", "evaluation"]},
    {"q": "What is the monthly stipend for interns?",
     "escalate": True, "keywords": []},
    {"q": "What tasks are included in the Elite package?",
     "escalate": True, "keywords": []},
    {"q": "Can I submit my project after the 25 days are over?",
     "escalate": True, "keywords": []},
]


def check_faithfulness(context: str, answer: str) -> dict:
    """Break the answer into claims and verify each only against the retrieved context."""
    prompt = f"""You are a fact-checker. Split the ANSWER into factual claims and verify each ONLY against the CONTEXT.
Verdicts: "supported", "unsupported" (not in context), "contradicted".
Ignore greetings, ticket IDs and statements that the information is not available.

CONTEXT: {context[:7000]}
ANSWER: {answer}

Return ONLY JSON: {{"claims": [{{"claim": str, "verdict": str}}]}}"""
    resp = agent._client().models.generate_content(
        model=agent.MODEL, contents=prompt,
        config=types.GenerateContentConfig(temperature=0, response_mime_type="application/json"))
    text = re.sub(r"^```(?:json)?|```$", "", (resp.text or "").strip(), flags=re.M).strip()
    try:
        claims = json.loads(text).get("claims", [])
    except Exception:
        return {"faithfulness": None, "claims": []}
    ok = sum(1 for c in claims if c.get("verdict") == "supported")
    return {"faithfulness": round(ok / len(claims), 2) if claims else 1.0, "claims": claims}


def run_evaluation(cases, progress=None) -> list:
    rows = []
    tools.DRY_RUN = True            # do not write real tickets while testing
    try:
        for n, c in enumerate(cases, 1):
            try:
                res = agent.run_agent(c["q"])
                ctx = "\n".join(s["text"] for s in res["sources"])
                faith = check_faithfulness(ctx, res["answer"])["faithfulness"] if ctx else None
                escalated = bool(res["ticket"])
                low = res["answer"].lower()
                rows.append({
                    "question": c["q"],
                    "escalated": escalated,
                    "escalation_ok": escalated == c["escalate"],
                    "facts_ok": all(k.lower() in low for k in c["keywords"]),
                    "faithfulness": faith,
                    "tool_calls": len(res["steps"]),
                    "answer": res["answer"],
                })
            except Exception as e:
                rows.append({"question": c["q"], "escalated": None, "escalation_ok": False,
                             "facts_ok": False, "faithfulness": None, "tool_calls": 0,
                             "answer": f"ERROR: {agent.friendly_error(e)}"})
            if progress:
                progress(n / len(cases))
            time.sleep(1)
    finally:
        tools.DRY_RUN = False
    return rows
