# Gen Z Slang Translator (RAG chatbot)

Type a sentence with Gen Z / internet slang and get it rewritten in standard English, with a short explanation of each slang term.

**Files**
- `streamlit_app.py` – web UI (deployed on Streamlit Community Cloud)
- `core.py` – RAG pipeline (input cleaning, retrieval, LLM call, guardrails)
- `eval.py` – runs the test set with and without retrieval, outputs a scoring sheet and BLEU/chrF
- `rag_index.csv` – ~5.6k cleaned slang / standard-English sentence pairs (retrieval database)

**How it works**
1. The input is cleaned (Unicode normalisation, whitespace, 500-character limit). Case and emoji are kept because they can carry meaning.
2. `sentence-transformers/all-MiniLM-L6-v2` embeds the input and the slang sentences in `rag_index.csv`; the 5 most similar slang/standard pairs are retrieved by cosine similarity.
3. The pairs are given as few-shot examples to `gemini-3.1-flash-lite` through the Google Gemini API, which returns the translation and term explanations.
4. If the best match is weak (similarity < 0.35) the answer is marked low-confidence.

**Guardrails:** the system prompt restricts the model to slang translation, treats user text as data (prompt-injection defence), forbids inventing meanings, and refuses unrelated requests and hateful content. User inputs are not stored by the app; note that Google may use free-tier API inputs to improve its products.

Untick "Use retrieved examples (RAG)" to compare against the LLM alone.

**Run locally**
```
pip install -r requirements.txt
GEMINI_API_KEY=... streamlit run streamlit_app.py
```
