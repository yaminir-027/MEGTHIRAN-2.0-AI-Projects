Task 2 - Megthiran Knowledge Assistant (RAG)

Grounded Q&A over the Megthiran / Megsyra documents.

How it works

Documents in docs/ (.txt, .md, .pdf) are split into passages (keeping section headings).
A hybrid TF-IDF index (words + character n-grams, pure Python) finds the top-k passages for each question.
Gemini answers ONLY from those passages, with [1]-style citations.
If nothing relevant is found, the app says so and does not call the model.