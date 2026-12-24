# Task 3 - AI Document Intelligence Pipeline

Upload a PDF / DOCX / TXT / MD file and get **structured insights**: summary, key points, important facts,
entities (people, organizations, dates, amounts, emails, phones, links), action items and what the document does not state.

## Pipeline
1. **Read** the file (PDF via pypdf, DOCX, text)
2. **Clean and split** long documents into parts
3. **Rule-based scan** (regex) for emails, links, phones, dates and amounts
4. **AI extraction and summary** with Gemini (structured JSON; long documents are read part by part, then combined)
5. **Validation**: AI emails/links/phones that are not in the document are removed (hallucination guard)
6. **Output**: tabs in the app + download as JSON or Markdown report

## Run
```
pip install -r requirements.txt
python -m streamlit run app.py
```
Create a `.env` file: `GEMINI_API_KEY=your_key` (optional `GEMINI_MODEL=gemini-3.5-flash-lite`).
Try the sample documents in the `samples/` folder.