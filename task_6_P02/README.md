# Task 6 | P02: Megthiran AI Support Agent

An end-to-end AI support agent built for **MEGTHIRAN 2.0 (AI/ML & Generative AI)** interns at **Megsyra Solutions**. It answers program questions from official documents (RAG), explains tasks, guides project selection and submission, and **escalates unresolved queries** to a human mentor with a ticket.

## How the Earlier Tasks Are Integrated

| Task | Module | Role in this project |
|---|---|---|
| T1: LLM app | `agent.py` system prompt + Gemini API | Structured prompting, JSON-free tool calling |
| T2: RAG | `rag.py` | Hybrid TF-IDF retriever over `docs/` |
| T3: Document intelligence | Document upload (`txt` / `md` / `pdf`) | Interns can add their own documents |
| T4: Tool-using agent | `agent.py`, `tools.py` | Multi-step loop: search, task lookup, date math, escalation |
| T5: Evaluation | `evaluation.py` | Escalation accuracy, fact check, hallucination (faithfulness) |
| T6: UI | `app.py` | Streamlit chat, escalation tracker and evaluation tab |

## Flow

1. The intern asks a question.
2. The agent decides which tools to use, such as `search_knowledge_base` or `get_task_details`.
3. It either returns a grounded answer with sources, or calls `escalate_to_mentor` and saves a ticket in `escalations.csv`.

## Tools

- `search_knowledge_base`
- `get_task_details`
- `get_current_datetime`
- `calculate_end_date`
- `escalate_to_mentor`

## Tech Stack

- **Language:** Python
- **Model / API:** Google Gemini API (`google-genai`, `gemini-2.5-flash`)
- **Interface:** Streamlit
- **Environment management:** `python-dotenv` (API keys excluded via `.gitignore`)

## Run Locally

1. Clone the repository:

   ```bash
   git clone https://github.com/yaminir-027/MEGTHIRAN-2.0-AI-Projects.git
   ```

2. Go to the Task 6 / Project 2 folder and install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and add your Gemini API key:

   ```env
   GEMINI_API_KEY=your_api_key_here
   ```

4. Launch the app:

   ```bash
   python -m streamlit run app.py
   ```

## Evaluation

Open the **Evaluation** tab in the Streamlit app and run the test set (8 questions, including unanswerable ones such as stipend).

## Limitations

- Answers are only as complete as the documents in `docs/`.
- The agent is designed not to guess: missing information becomes an escalation ticket.
- LLM-based checks are indicators, not ground truth.
