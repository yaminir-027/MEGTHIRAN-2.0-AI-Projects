"""Task 3 - AI document intelligence pipeline (pure Python + Gemini).

Stages:  1 read file -> 2 clean + split -> 3 rule-based entities (regex) -> 4 AI extraction + summary
         -> 5 validate (remove AI details that are not in the document) -> 6 structured insights
"""
import io
import json
import re
import time
import zipfile
from xml.etree import ElementTree as ET

from pypdf import PdfReader

ENTITY_KEYS = ["people", "organizations", "locations", "dates", "amounts", "emails", "phones", "urls"]

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
URL_RE = re.compile(r"(?:https?://|www\.)[^\s)>\]\"']+")
PHONE_RE = re.compile(r"(?<![\w+])(?:\+\d{1,3}[\s-]?)?\d{5}[\s-]?\d{5}(?!\d)")
MONTHS = "Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|January|February|March|April|June|July|August|September|October|November|December"
DATE_RES = [
    re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"),
    re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s(?:{MONTHS})\.?,?\s\d{{2,4}}\b", re.I),
    re.compile(rf"\b(?:{MONTHS})\.?\s\d{{1,2}}(?:st|nd|rd|th)?,?\s\d{{2,4}}\b", re.I),
]
AMOUNT_RE = re.compile(r"(?:₹|Rs\.?|INR|\$|£|€)\s?\d[\d,]*(?:\.\d+)?", re.I)


# ---------- Stage 1: read ----------
def read_document(name: str, data: bytes) -> dict:
    ext = name.lower().rsplit(".", 1)[-1] if "." in name else "txt"
    if ext == "pdf":
        pages = [(p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages]
        return {"text": "\n\n".join(pages), "pages": len(pages), "kind": "PDF"}
    if ext == "docx":
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            root = ET.fromstring(z.read("word/document.xml"))
        ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        paras = ["".join(t.text or "" for t in p.iter(ns + "t")) for p in root.iter(ns + "p")]
        return {"text": "\n".join(paras), "pages": None, "kind": "DOCX"}
    return {"text": data.decode("utf-8", "ignore"), "pages": None, "kind": ext.upper()}


# ---------- Stage 2: clean + split ----------
def clean_text(text: str) -> str:
    text = text.replace("\r", "").replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_text(text: str, size: int = 8000, max_chunks: int = 6) -> tuple[list[str], bool]:
    """Split on paragraph boundaries. Returns (chunks, truncated)."""
    chunks, buf = [], ""
    for para in text.split("\n\n"):
        if buf and len(buf) + len(para) > size:
            chunks.append(buf)
            buf = ""
        while len(para) > size:  # very long paragraph
            chunks.append(para[:size])
            para = para[size:]
        buf += ("\n\n" if buf else "") + para
    if buf:
        chunks.append(buf)
    return chunks[:max_chunks], len(chunks) > max_chunks


# ---------- Stage 3: rule-based entities ----------
def _dedupe(items):
    seen, out = set(), []
    for x in items:
        k = x.strip().lower()
        if k and k not in seen:
            seen.add(k)
            out.append(x.strip())
    return out


def regex_entities(text: str) -> dict:
    dates = []
    for rx in DATE_RES:
        dates += rx.findall(text)
    return {
        "emails": _dedupe(EMAIL_RE.findall(text)),
        "urls": _dedupe(u.rstrip(".,;") for u in URL_RE.findall(text)),
        "phones": _dedupe(PHONE_RE.findall(text)),
        "dates": _dedupe(dates),
        "amounts": _dedupe(AMOUNT_RE.findall(text)),
    }


# ---------- Stage 4: AI extraction ----------
STYLES = {
    "Short (2-3 sentences)": "Write the summary in 2-3 sentences.",
    "Standard (one paragraph)": "Write the summary as one clear paragraph of 4-6 sentences.",
    "Detailed (with sections)": "Write the summary in 2 short paragraphs and make key_points detailed (up to 12).",
}

SCHEMA = """{
  "title": "document title or best short title",
  "document_type": "email | report | brief | policy | resume | invoice | letter | notice | other",
  "summary": "string",
  "key_points": ["string"],
  "topics": ["string"],
  "entities": {"people": [], "organizations": [], "locations": [], "dates": [], "amounts": [], "emails": [], "phones": [], "urls": []},
  "important_facts": [{"label": "string", "value": "string"}],
  "action_items": [{"task": "string", "owner": "string or not stated", "deadline": "string or not stated"}],
  "tone": "formal | informal | instructional | promotional | neutral",
  "confidence": "high | medium | low",
  "missing_info": ["important things the document does NOT state"]
}"""

SYSTEM = """You are a document intelligence engine. Read the DOCUMENT and return structured insights.
Rules:
- Use ONLY information in the document. Never invent names, dates, numbers, emails, phones or links.
- If something is not stated, use "not stated" or an empty list.
- Keep every item short and clear. Use simple English.
- {style}
Return ONLY valid JSON in exactly this shape:
""" + SCHEMA

PARTIAL_SYSTEM = """You read ONE PART of a longer document. Return ONLY valid JSON notes:
{"summary": "3-4 sentences", "key_points": ["string"], "entities": {"people": [], "organizations": [], "locations": [], "dates": [], "amounts": [], "emails": [], "phones": [], "urls": []},
 "important_facts": [{"label": "string", "value": "string"}], "action_items": [{"task": "string", "owner": "string", "deadline": "string"}]}
Use ONLY information in this part. Never invent anything."""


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
    raise ValueError("The AI did not return valid JSON. Please try again.")


def make_llm(api_key: str, model: str):
    """Return llm(system, content, temperature) -> dict, with retry for busy (503) errors."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)

    def llm(system: str, content: str, temperature: float = 0.1) -> dict:
        config = types.GenerateContentConfig(system_instruction=system, temperature=temperature,
                                             response_mime_type="application/json")
        for attempt in range(4):
            try:
                resp = client.models.generate_content(model=model, contents=content, config=config)
                return parse_json(resp.text)
            except Exception as e:
                msg = str(e)
                if ("503" in msg or "UNAVAILABLE" in msg) and attempt < 3:
                    time.sleep(2 * (attempt + 1))
                    continue
                raise
    return llm


# ---------- Stage 5: validate + merge ----------
def _as_str_list(v) -> list[str]:
    out = []
    for x in v or []:
        out.append(x if isinstance(x, str) else json.dumps(x, ensure_ascii=False) if not isinstance(x, (int, float)) else str(x))
    return out


def validate_and_merge(result: dict, text: str, rx: dict) -> tuple[dict, dict]:
    """Drop AI emails/urls/phones that are not in the document, then add the regex finds."""
    low = text.lower()
    digits = re.sub(r"\D", "", text)
    ents = result.get("entities") or {}
    removed = 0
    merged = {}
    for key in ENTITY_KEYS:
        items = _as_str_list(ents.get(key))
        if key in ("emails", "urls"):
            keep = [x for x in items if x.lower().rstrip("/") in low]
        elif key == "phones":
            keep = [x for x in items if re.sub(r"\D", "", x) and re.sub(r"\D", "", x) in digits]
        else:
            keep = items
        removed += len(items) - len(keep)
        merged[key] = _dedupe(keep + rx.get(key, []))
    result["entities"] = merged
    for k in ("key_points", "topics", "missing_info"):
        result[k] = _as_str_list(result.get(k))
    result["important_facts"] = [f for f in (result.get("important_facts") or []) if isinstance(f, dict)]
    result["action_items"] = [a for a in (result.get("action_items") or []) if isinstance(a, dict)]
    return result, {"unsupported_removed": removed,
                    "regex_found": sum(len(v) for v in rx.values())}


# ---------- Full pipeline ----------
def analyze_document(raw_text: str, style: str, llm, temperature: float = 0.1, log=print) -> dict:
    text = clean_text(raw_text)
    if len(text) < 30:
        raise ValueError("Not enough text found. If this is a scanned PDF, it needs OCR first.")
    chunks, truncated = split_text(text)
    log(f"✂️ Cleaned text: {len(text):,} characters, split into {len(chunks)} part(s)"
        + (" (very long document: only the first parts are used)" if truncated else ""))

    rx = regex_entities(text)
    log(f"🔎 Rule-based scan found {sum(len(v) for v in rx.values())} emails/links/phones/dates/amounts")

    system = SYSTEM.replace("{style}", STYLES.get(style, STYLES["Standard (one paragraph)"]))
    if len(chunks) == 1:
        log("🤖 AI extraction and summary (1 call)")
        result = llm(system, f"DOCUMENT:\n{chunks[0]}", temperature)
    else:
        notes = []
        for i, ch in enumerate(chunks, 1):
            log(f"🤖 Reading part {i} of {len(chunks)}")
            notes.append(llm(PARTIAL_SYSTEM, f"PART {i}:\n{ch}", temperature))
        log("🧩 Combining notes into the final insights")
        result = llm(system, "NOTES FROM ALL PARTS OF THE DOCUMENT:\n" + json.dumps(notes, ensure_ascii=False)[:30000],
                     temperature)

    result, stats = validate_and_merge(result, text, rx)
    log(f"✅ Validation: removed {stats['unsupported_removed']} unsupported detail(s), "
        f"added {stats['regex_found']} rule-based detail(s)")
    result["_meta"] = {"characters": len(text), "parts": len(chunks), "truncated": truncated, **stats}
    return result


# ---------- Report ----------
def to_markdown(result: dict, filename: str) -> str:
    L = [f"# {result.get('title') or filename}", "",
         f"*Source file:* `{filename}`  |  *Type:* {result.get('document_type', '-')}  |  "
         f"*Confidence:* {result.get('confidence', '-')}", "", "## Summary", result.get("summary", ""), ""]
    if result.get("key_points"):
        L += ["## Key points"] + [f"{i}. {p}" for i, p in enumerate(result["key_points"], 1)] + [""]
    if result.get("important_facts"):
        L += ["## Important facts", "| Fact | Value |", "|---|---|"]
        L += [f"| {f.get('label', '')} | {f.get('value', '')} |" for f in result["important_facts"]] + [""]
    if result.get("action_items"):
        L += ["## Action items", "| Task | Owner | Deadline |", "|---|---|---|"]
        L += [f"| {a.get('task', '')} | {a.get('owner', '')} | {a.get('deadline', '')} |" for a in result["action_items"]] + [""]
    ents = result.get("entities", {})
    if any(ents.values()):
        L += ["## Entities"]
        L += [f"- **{k.title()}:** " + ", ".join(v) for k, v in ents.items() if v] + [""]
    if result.get("missing_info"):
        L += ["## Not stated in the document"] + [f"- {m}" for m in result["missing_info"]]
    return "\n".join(L)