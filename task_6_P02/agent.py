"""Megthiran AI Support Agent: Gemini function-calling loop (search -> reason -> answer or escalate)."""
import os
import re
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types
import tools

load_dotenv()
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
MAX_STEPS = 6

SYSTEM = """You are the Megthiran AI Support Agent for interns of the MEGTHIRAN 2.0 internship (Megsyra Solutions).
Your jobs: answer program questions, explain tasks, guide project selection and submission, and escalate what you cannot resolve.

Rules:
1. Use tools to find facts. Never state program facts from memory. Before answering any program question call
   search_knowledge_base (or get_task_details for one specific task/project).
2. Answer ONLY from tool results. Never guess durations, prices, deadlines, stipends, certificates,
   submission formats or contact details.
3. If the documents have no answer, or only partial information, say clearly what IS known, then call
   escalate_to_mentor, and tell the intern the ticket ID.
4. If sources conflict, MEGTHIRAN 2.0 information (program_2_0_email.txt and the Drive documents) is correct for
   current interns; website text describes MEGTHIRAN 1.0.
5. For date questions use get_current_datetime and calculate_end_date.
6. Interns choose ANY TWO of the three projects in their domain. If the answer depends on the domain and the
   intern has not said it, ask which domain they are in.
7. Be short, friendly and use simple English. Use bullet points for tasks/projects. Mention source file names
   in brackets, e.g. [program_2_0_email.txt].
8. Greetings and small talk need no tools and no escalation.
9. The 25 days / 6 tasks / 2 projects structure is confirmed ONLY for the MEGTHIRAN 2.0 Premium package.
   For other packages (General, Basic, Elite or any 15 / 30 day plan) the documents give no duration,
   tasks or projects. Say that clearly, never guess them, ask which package the intern joined, and
   escalate if they need those details. Mention "Premium package" when you state the 25-day structure."""


_CLIENT = None


def _client():
    """One shared client (a new client per call gets garbage-collected and closed)."""
    global _CLIENT
    if _CLIENT is None:
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY not found. Add it to your .env file.")
        _CLIENT = genai.Client(api_key=key)
    return _CLIENT


_LAST_CALL = 0.0
MIN_INTERVAL = float(os.getenv("API_MIN_INTERVAL", "4.5"))   # free tier = 15 requests/minute


def _generate(client, contents, config):
    """Gemini call with a small gap between calls and automatic retry on quota/busy errors."""
    global _LAST_CALL
    for attempt in range(5):
        wait = MIN_INTERVAL - (time.time() - _LAST_CALL)
        if wait > 0:
            time.sleep(wait)
        _LAST_CALL = time.time()
        try:
            return client.models.generate_content(model=MODEL, contents=contents, config=config)
        except Exception as e:
            m = str(e)
            busy = any(x in m for x in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED"))
            if busy and attempt < 4:
                d = re.search(r"retry in ([\d.]+)s", m) or re.search(r"'retryDelay': '(\d+)s'", m)
                time.sleep(min(float(d.group(1)) + 2, 60) if d else 5 * (attempt + 1))
                continue
            raise


def friendly_error(e: Exception) -> str:
    m = str(e)
    if "429" in m or "RESOURCE_EXHAUSTED" in m:
        return "Gemini free quota is used up for now. Wait 1-2 minutes and try again."
    if "503" in m or "UNAVAILABLE" in m:
        return "Google's AI model is busy. Please wait a minute and ask again."
    return m


def run_agent(question: str, history=None, temperature: float = 0.1) -> dict:
    """Returns {'answer', 'steps', 'sources', 'ticket'}."""
    tools.reset_state()
    client = _client()
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM, tools=tools.TOOLS, temperature=temperature,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))

    contents = []
    for turn in (history or [])[-6:]:
        role = "user" if turn["role"] == "user" else "model"
        contents.append(types.Content(role=role, parts=[types.Part(text=turn["text"])]))
    contents.append(types.Content(role="user", parts=[types.Part(text=question)]))

    steps, answer = [], None
    for i in range(1, MAX_STEPS + 1):
        resp = _generate(client, contents, config)
        if not resp.candidates or not resp.candidates[0].content:
            break
        msg = resp.candidates[0].content
        contents.append(msg)
        calls = [p.function_call for p in (msg.parts or []) if p.function_call]
        if not calls:
            answer = (resp.text or "").strip()
            break
        parts = []
        for c in calls:
            args = dict(c.args or {})
            fn = tools.TOOL_MAP.get(c.name)
            try:
                out = fn(**args) if fn else f"ERROR: unknown tool {c.name}"
            except Exception as e:
                out = f"ERROR: {e}"
            steps.append({"step": i, "tool": c.name, "args": args, "result": str(out)[:1500]})
            parts.append(types.Part.from_function_response(name=c.name, response={"result": out}))
        contents.append(types.Content(role="user", parts=parts))

    if not answer:  # agent did not finish -> hand over to a human instead of guessing
        tools.escalate_to_mentor(question, "Agent could not complete the request automatically")
        answer = (f"I could not resolve this automatically, so I escalated it to the mentor team "
                  f"(ticket {tools.STATE['ticket']}).")
    all_sources = list(tools.STATE["sources"])
    # files the answer actually cites, e.g. [program_2_0_email.txt]; fall back to everything retrieved
    cited = sorted({x["source"] for x in all_sources if x["source"] in answer})
    return {"answer": answer, "steps": steps, "sources": all_sources,
            "cited": cited or sorted({x["source"] for x in all_sources}),
            "ticket": tools.STATE["ticket"]}