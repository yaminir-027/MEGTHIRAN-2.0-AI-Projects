# Task 2 | P01: AI Knowledge Assistant

**Megthiran Knowledge Assistant** is a RAG-based assistant built for **MEGTHIRAN 2.0** at **Megsyra Solutions**. It answers questions from uploaded documents instead of guessing, and shows where each answer came from.

## Features

- Answers from your own documents using Retrieval-Augmented Generation (RAG)
- Shows inline source citations and a "grounded in documents" badge
- Lets you open the retrieved passages to verify an answer
- Presents answers in a clean card layout

## How It Works

1. Documents are loaded from the `docs/` folder or uploaded in the app.
2. The retriever finds the passages most relevant to your question.
3. Google Gemini answers using those passages and cites the sources.

## Tech Stack

- Python
- Streamlit
- Google Gemini API

## Project Structure

```text
app.py             # Streamlit interface
rag.py             # Document retrieval
docs/              # Source documents
requirements.txt   # Dependencies
```

## Run Locally

1. Clone the repository:

   ```bash
   git clone https://github.com/yaminir-027/MEGTHIRAN-2.0-AI-Projects.git
   ```

2. Go to the Task 2 folder and install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Create a `.env` file with your Gemini API key:

   ```env
   GEMINI_API_KEY=your_api_key_here
   ```

4. Start the app:

   ```bash
   python -m streamlit run app.py
   ```

## Limitations

- Answers depend on what is in the documents.
- AI-generated answers can be wrong, so check the cited passages for important deta
