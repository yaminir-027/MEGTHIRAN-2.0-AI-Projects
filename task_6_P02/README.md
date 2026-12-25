# P02 - Megthiran AI Support Agent (Task 6: end-to-end AI solution)

An AI support agent for MEGTHIRAN 2.0 interns. It answers program questions from official
documents (RAG), explains tasks, guides project selection/submission, and **escalates unresolved
queries** to a human mentor with a ticket.

## How the earlier tasks are integrated
| Task | Module | Role in this project |
|---|---|---|
| T1 LLM app | `agent.py` system prompt + Gemini API | structured prompting, JSON-free tool calling |
| T2 RAG | `rag.py` | hybrid TF-IDF retriever over `docs/` |
| T3 Document intelligence | document upload (txt/md/pdf) | interns can add their own documents |
| T4 Tool-using agent | `agent.py`, `tools.py` | multi-step loop: search, task lookup, date maths, escalate |
| T5 Evaluation | `evaluation.py` | escalation accuracy, fact check, hallucination (faithfulness) |
| T6 UI | `app.py` | Streamlit chat + escalation tracker + evaluation tab |

## Flow
Question -> agent decides tools -> `search_knowledge_base` / `get_task_details` ->
grounded answer with sources, **or** `escalate_to_mentor` -> ticket saved in `escalations.csv`.

## Tools
`search_knowledge_base`, `get_task_details`, `get_current_datetime`, `calculate_end_date`, `escalate_to_mentor`

## Run
1. `pip install -r requirements.txt`
2. Copy `.env.example` to `.env` and add `GEMINI_API_KEY`
3. `python -m streamlit run app.py`

## Evaluate
Open the **Evaluation** tab and run the test set (8 questions, including unanswerable ones such as stipend).

## Limitations
- Answers are only as complete as the documents in `docs/`.
- The agent never guesses: missing information becomes an escalation ticket.
- LLM-based checks are indicators, not ground truth.
