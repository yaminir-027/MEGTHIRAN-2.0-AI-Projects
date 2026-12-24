# Task 4 - AI Operations Agent (Tool-using, multi-step)

A Gemini function-calling agent. It plans, calls tools in a loop, observes results,
and returns a final answer. Every tool call is shown in the UI.

## Tools
| Tool | Purpose |
|---|---|
| list_documents | list files in `samples/` |
| read_document | read PDF/DOCX/TXT/MD |
| search_in_document | keyword search |
| calculator | safe math evaluation |
| get_current_datetime | current date/time |
| save_report | save result to `outputs/` |

## Setup
1. `pip install -r requirements.txt`
2. Create `.env` with `GEMINI_API_KEY=your_key`
3. `python -m streamlit run app.py`

## Files
- `agent.py` - agent loop (max 8 steps)
- `tools.py` - tool functions
- `app.py` - Streamlit UI
