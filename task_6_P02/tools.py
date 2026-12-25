"""Tools the Support Agent can call: knowledge search, task lookup, date maths, escalation."""
import csv
import os
import re
import uuid
from datetime import datetime, timedelta

BASE = os.path.dirname(os.path.abspath(__file__))
TICKETS_CSV = os.path.join(BASE, "escalations.csv")

TOP_K = 6          # changed from the UI slider
DRY_RUN = False    # True during evaluation (no real tickets written)
_retriever = None
STATE = {"sources": [], "ticket": None}   # filled while the agent runs, read by the UI


def set_retriever(r):
    global _retriever
    _retriever = r


def reset_state():
    STATE["sources"] = []
    STATE["ticket"] = None


def _record(hits):
    seen = {s["text"] for s in STATE["sources"]}
    for h in hits:
        if h["text"] not in seen:
            STATE["sources"].append({"source": h["source"], "text": h["text"]})
            seen.add(h["text"])


def _format(hits):
    return "\n\n".join(f"(source: {h['source']})\n{h['text']}" for h in hits)


def search_knowledge_base(query: str) -> str:
    """Search the official Megthiran / Megsyra documents for information.

    Use this for ANY question about the program: duration, tasks, projects, packages,
    domains, contacts, benefits, workflow, evaluation and submission.

    Args:
        query: Short search phrase, e.g. 'internship duration' or 'AI/ML projects'.
    """
    hits = _retriever.search(query, k=TOP_K)
    if not hits:
        return "NO_RESULTS: nothing relevant found in the documents."
    _record(hits)
    return _format(hits)


def get_task_details(domain: str, task_id: str) -> str:
    """Get the exact description of one task (T1-T6) or project (P01-P03) in a domain.

    Args:
        domain: Domain name, e.g. 'AI/ML & Generative AI' or 'Graphic Design'.
        task_id: Task or project id such as 'T4' or 'P02'.
    """
    hits = _retriever.search(f"{domain} {task_id}", k=8)
    pat = re.compile(rf"\b{re.escape(task_id.strip())}\b", re.I)
    exact = [h for h in hits if pat.search(h["text"])]
    use = exact or hits
    if not use:
        return "NO_RESULTS: that task/project was not found in the documents."
    _record(use)
    return _format(use)


def get_current_datetime() -> str:
    """Return today's date and time."""
    return datetime.now().strftime("%A, %d %B %Y, %I:%M %p")


def calculate_end_date(start_date: str, duration_days: int = 25) -> str:
    """Work out the last day of the internship and how many days remain from today.

    Args:
        start_date: Internship start date in YYYY-MM-DD format.
        duration_days: Internship length in days (MEGTHIRAN 2.0 Premium is 25).
    """
    try:
        start = datetime.strptime(start_date, "%Y-%m-%d").date()
    except ValueError:
        return "ERROR: start_date must be in YYYY-MM-DD format."
    end = start + timedelta(days=int(duration_days) - 1)
    today = datetime.now().date()
    left = (end - today).days
    status = f"{left} day(s) left from today" if left >= 0 else f"ended {-left} day(s) ago"
    return (f"Day 1 = {start:%d %b %Y}; day {duration_days} (last day) = {end:%d %b %Y}. "
            f"Today is {today:%d %b %Y}: {status}.")


def escalate_to_mentor(question: str, reason: str) -> str:
    """Escalate a query that cannot be answered from the documents to the human mentor team.

    Use ONLY when the knowledge base has no answer or only partial information.

    Args:
        question: The intern's question, rewritten clearly.
        reason: Why it could not be resolved, e.g. 'stipend not mentioned in documents'.
    """
    ticket = "MT-" + uuid.uuid4().hex[:6].upper()
    if DRY_RUN:
        ticket = "EVAL-" + ticket[3:]
    else:
        new = not os.path.exists(TICKETS_CSV)
        with open(TICKETS_CSV, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["ticket_id", "time", "question", "reason", "status"])
            w.writerow([ticket, datetime.now().strftime("%Y-%m-%d %H:%M"), question, reason, "Open"])
    STATE["ticket"] = ticket
    return (f"Ticket {ticket} created. Tell the intern it was logged for the Megthiran coordinator team. "
            "For urgent help the documented customer support email is customerservice.megsyra@gmail.com.")


TOOLS = [search_knowledge_base, get_task_details, get_current_datetime,
         calculate_end_date, escalate_to_mentor]
TOOL_MAP = {t.__name__: t for t in TOOLS}
