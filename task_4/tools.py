"""Tools the agent can call. Each has type hints + docstring so Gemini can use it."""
import ast
import operator
import os
from datetime import datetime

BASE = os.path.dirname(os.path.abspath(__file__))
SAMPLES = os.path.join(BASE, "samples")
OUTPUTS = os.path.join(BASE, "outputs")
os.makedirs(SAMPLES, exist_ok=True)
os.makedirs(OUTPUTS, exist_ok=True)


def list_documents() -> list:
    """List all document file names available in the samples folder."""
    return sorted(f for f in os.listdir(SAMPLES) if not f.startswith("."))


def read_document(filename: str) -> str:
    """Read the text of a document (pdf, docx, txt, md) from the samples folder.

    Args:
        filename: Exact file name returned by list_documents.
    """
    path = os.path.join(SAMPLES, os.path.basename(filename))
    if not os.path.exists(path):
        return f"ERROR: file '{filename}' not found. Call list_documents first."
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext == ".pdf":
            from pypdf import PdfReader
            text = "\n".join((p.extract_text() or "") for p in PdfReader(path).pages)
        elif ext == ".docx":
            import docx
            text = "\n".join(p.text for p in docx.Document(path).paragraphs)
        else:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
    except Exception as e:
        return f"ERROR reading file: {e}"
    return text[:12000] or "ERROR: no text found in file."


def search_in_document(filename: str, keyword: str) -> list:
    """Find lines in a document that contain a keyword (case-insensitive).

    Args:
        filename: Exact file name from list_documents.
        keyword: Word or phrase to look for.
    """
    text = read_document(filename)
    if text.startswith("ERROR"):
        return [text]
    hits = [l.strip() for l in text.splitlines() if keyword.lower() in l.lower()]
    return hits[:20] or [f"No lines contain '{keyword}'."]


_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg,
}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("unsupported expression")


def calculator(expression: str) -> str:
    """Safely evaluate a math expression such as '(12*5)/3 + 2**4'.

    Args:
        expression: Arithmetic expression using + - * / ** % and brackets.
    """
    try:
        return str(_eval(ast.parse(expression, mode="eval").body))
    except Exception as e:
        return f"ERROR: {e}"


def get_current_datetime() -> str:
    """Return the current local date and time."""
    return datetime.now().strftime("%A, %d %B %Y, %I:%M %p")


def save_report(filename: str, content: str) -> str:
    """Save final text (a report, summary or plan) as a .md file in the outputs folder.

    Args:
        filename: Name for the file, e.g. 'summary.md'.
        content: Full text to save.
    """
    name = os.path.basename(filename)
    if not name.endswith(".md"):
        name += ".md"
    with open(os.path.join(OUTPUTS, name), "w", encoding="utf-8") as f:
        f.write(content)
    return f"Saved to outputs/{name}"


TOOLS = [list_documents, read_document, search_in_document,
         calculator, get_current_datetime, save_report]
TOOL_MAP = {t.__name__: t for t in TOOLS}
