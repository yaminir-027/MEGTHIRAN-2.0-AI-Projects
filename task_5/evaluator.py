"""Core evaluation logic: generation, LLM-as-judge scoring, hallucination checks, prompt A/B tests."""
import json
import os
import re
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


_CLIENT = None


def _client():
    """One shared client (a new client per call gets garbage-collected and closed)."""
    global _CLIENT
    if _CLIENT is None:
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("API key missing. Add GEMINI_API_KEY to .env")
        _CLIENT = genai.Client(api_key=key)
    return _CLIENT


_LAST_CALL = 0.0
MIN_INTERVAL = float(os.getenv("API_MIN_INTERVAL", "4.5"))   # free tier = 15 requests/minute


def _call(contents, config):
    """Gemini call with a small gap between calls and automatic retry when the quota is hit (429)."""
    global _LAST_CALL
    for attempt in range(5):
        wait = MIN_INTERVAL - (time.time() - _LAST_CALL)
        if wait > 0:
            time.sleep(wait)
        _LAST_CALL = time.time()
        try:
            return _client().models.generate_content(model=MODEL, contents=contents, config=config)
        except Exception as e:
            msg = str(e)
            if ("429" in msg or "RESOURCE_EXHAUSTED" in msg or "503" in msg) and attempt < 4:
                m = re.search(r"retry in ([\d.]+)s", msg) or re.search(r"'retryDelay': '(\d+)s'", msg)
                time.sleep(min(float(m.group(1)) + 2, 60) if m else 10 * (attempt + 1))
                continue
            raise


def generate(prompt: str, temperature: float = 0.3) -> str:
    resp = _call(prompt, types.GenerateContentConfig(temperature=temperature))
    return (resp.text or "").strip()


def _json_call(prompt: str) -> dict:
    resp = _call(prompt, types.GenerateContentConfig(temperature=0, response_mime_type="application/json"))
    text = re.sub(r"^```(?:json)?|```$", "", (resp.text or "").strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"error": "Judge returned invalid JSON", "raw": text[:300]}


# ---------- 1. Response quality evaluation (LLM-as-judge) ----------
def judge_response(question: str, answer: str, reference: str = "", context: str = "") -> dict:
    prompt = f"""You are a strict evaluator of AI answers. Score the ANSWER from 1 (poor) to 5 (excellent).

Criteria:
- relevance: does it address the question?
- accuracy: is it factually correct{' and consistent with the CONTEXT' if context else ''}{' and the REFERENCE' if reference else ''}?
- completeness: does it cover everything needed?
- clarity: is it clear, well organised and concise?

QUESTION: {question}
{f'CONTEXT: {context}' if context else ''}
{f'REFERENCE ANSWER: {reference}' if reference else ''}
ANSWER: {answer}

Return ONLY JSON:
{{"relevance": int, "accuracy": int, "completeness": int, "clarity": int, "reasoning": "one or two sentences"}}"""
    out = _json_call(prompt)
    if "error" in out:
        return out
    keys = ["relevance", "accuracy", "completeness", "clarity"]
    vals = [int(out.get(k, 0) or 0) for k in keys]
    out["overall"] = round(sum(vals) / len(keys), 2)
    return out


# ---------- 2. Hallucination / groundedness check ----------
def lexical_overlap(context: str, answer: str) -> float:
    """Cheap heuristic: share of answer words that appear in the context (0-1)."""
    tok = lambda s: set(re.findall(r"[a-zA-Z0-9]{4,}", s.lower()))
    a, c = tok(answer), tok(context)
    return round(len(a & c) / len(a), 2) if a else 0.0


def check_hallucination(context: str, answer: str) -> dict:
    prompt = f"""You are a fact-checker. Break the ANSWER into separate factual claims and
verify each one ONLY against the CONTEXT (ignore your own knowledge).

Verdict for each claim:
- "supported": clearly stated or directly implied by the context
- "unsupported": not found in the context (possible hallucination)
- "contradicted": the context says something different

CONTEXT: {context}
ANSWER: {answer}

Return ONLY JSON:
{{"claims": [{{"claim": str, "verdict": "supported|unsupported|contradicted", "evidence": str}}]}}
If the answer only says the information is not available, return an empty claims list."""
    out = _json_call(prompt)
    claims = out.get("claims", []) if isinstance(out, dict) else []
    n = len(claims)
    sup = sum(1 for c in claims if c.get("verdict") == "supported")
    out["faithfulness"] = round(sup / n, 2) if n else 1.0
    out["hallucinated_claims"] = n - sup
    out["overlap"] = lexical_overlap(context, answer)
    return out


# ---------- 3. Prompt testing (A/B over test cases) ----------
def run_prompt_test(templates: dict, cases: list, progress=None) -> list:
    """templates: {name: template with {context} and {question}}; cases: list of dicts."""
    rows, total, done = [], len(templates) * len(cases), 0
    for name, tpl in templates.items():
        for case in cases:
            ctx, q = case.get("context", ""), case["question"]
            answer = generate(tpl.format(context=ctx, question=q))
            quality = judge_response(q, answer, case.get("reference", ""), ctx)
            halluc = check_hallucination(ctx, answer) if ctx else {}
            rows.append({
                "prompt": name, "question": q, "answer": answer,
                "overall": quality.get("overall"),
                "relevance": quality.get("relevance"),
                "accuracy": quality.get("accuracy"),
                "completeness": quality.get("completeness"),
                "clarity": quality.get("clarity"),
                "faithfulness": halluc.get("faithfulness"),
                "hallucinated_claims": halluc.get("hallucinated_claims"),
                "judge_notes": quality.get("reasoning", quality.get("error", "")),
            })
            done += 1
            if progress:
                progress(done / total)
    return rows