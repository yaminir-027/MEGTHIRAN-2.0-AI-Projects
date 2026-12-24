"""Multi-step tool-using agent powered by Gemini function calling."""
import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types
from tools import TOOLS, TOOL_MAP

load_dotenv()
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
MAX_STEPS = 15

SYSTEM = """You are a strict, factual operations agent. Solve the user's goal step by step.
- Use tools whenever you need documents, calculations, dates, or to save output.
- Always call list_documents first to see exact filenames.
- Do NOT repeat search_in_document more than 2 times for the same goal. If a search does not return enough details, immediately call read_document on the relevant file(s).
- STRICT GROUNDING RULE: NEVER invent, guess, or assume project names, definitions, or codes (for example, do NOT assume "PO1/P01" means "Program Outcome" unless the document literally says so). Use ONLY facts returned by tool calls.
- In every report saved with save_report, include the exact project names/IDs and cite the source document filename(s). If a detail is not in the documents, write "Not found in documents".
- Once you have gathered all required facts from tool results, call save_report if requested, then finish immediately with a short, clear final answer."""


def _client():
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("API key missing. Add GEMINI_API_KEY to .env")
    return genai.Client(api_key=key)


def _generate_with_retry(client, contents, config, retries=4):
    for attempt in range(retries):
        try:
            return client.models.generate_content(
                model=MODEL, contents=contents, config=config
            )
        except Exception as e:
            busy = any(x in str(e) for x in ("503", "429", "RESOURCE_EXHAUSTED"))
            if busy and attempt < retries - 1:
                time.sleep(5 * (attempt + 1))
                continue
            raise


def run_agent(goal: str, on_step=None) -> dict:
    """Run the agent loop. Returns {'answer': str, 'steps': list}."""
    client = _client()
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM,
        tools=TOOLS,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        temperature=0.0,
    )
    contents = [types.Content(role="user", parts=[types.Part(text=goal)])]
    steps = []

    for i in range(1, MAX_STEPS + 1):
        resp = _generate_with_retry(client, contents, config)
        if not resp.candidates or not resp.candidates[0].content:
            return {"answer": "Model returned no response.", "steps": steps}
        msg = resp.candidates[0].content
        contents.append(msg)
        calls = [p.function_call for p in (msg.parts or []) if p.function_call]

        if not calls:
            return {"answer": resp.text or "(no answer)", "steps": steps}

        result_parts = []
        for c in calls:
            args = dict(c.args or {})
            fn = TOOL_MAP.get(c.name)
            try:
                out = fn(**args) if fn else f"ERROR: unknown tool {c.name}"
            except Exception as e:
                out = f"ERROR: {e}"
            step = {"step": i, "tool": c.name, "args": args, "result": str(out)[:1500]}
            steps.append(step)
            if on_step:
                on_step(step)
            result_parts.append(
                types.Part.from_function_response(
                    name=c.name, response={"result": out}
                )
            )
        contents.append(types.Content(role="user", parts=result_parts))

    return {"answer": "Stopped: reached max steps without a final answer.", "steps": steps}