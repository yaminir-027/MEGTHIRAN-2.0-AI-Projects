# Task 5 - AI Evaluation Framework

Evaluates AI answers using Gemini as a judge, checks for hallucinations and compares prompts.

## Modules
| Feature | How it works |
|---|---|
| Response evaluation | LLM-as-judge scores relevance, accuracy, completeness, clarity (1-5) |
| Hallucination check | Splits answer into claims, verifies each against source context (supported / unsupported / contradicted), gives faithfulness score + word-overlap heuristic |
| Prompt testing | Runs 2 prompt templates over test cases, compares average scores, exports CSV |

## Setup
1. `pip install -r requirements.txt`
2. Copy `.env.example` to `.env` and add your `GEMINI_API_KEY`
3. `python -m streamlit run app.py`

## Files
- `evaluator.py` - evaluation logic
- `app.py` - Streamlit UI (3 tabs)
- `test_cases.json` - sample test set (includes an unanswerable question to catch hallucination)

Note: LLM judges can be imperfect; scores are indicators, not ground truth.
