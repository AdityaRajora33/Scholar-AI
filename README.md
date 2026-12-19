# Scholar AI

A RAG based web app that fetches, analyses and chats with research papers.
Built with Streamlit, Gemini, FAISS and sentence-transformers.

## Features

| Tab | What it does |
|---|---|
| Add papers | Search arXiv, upload a PDF, or paste text |
| Summarize | Short, medium or detailed summary |
| Explain terms | Hard terms in simple words with analogies |
| Prerequisites | Foundational topics, plus real arXiv papers for each |
| Chat | Ask questions, answers cite the retrieved excerpts (RAG). Works on one paper or all loaded papers |
| Gap analysis | Limitations, unanswered questions, future directions |
| Compare | Same questions asked across several papers, shown as a table (CSV download) |
| Trends | Papers per year plus a written trend analysis for a topic |

## Setup

```bash
# 1. (optional) make a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Mac / Linux

# 2. install
pip install -r requirements.txt

# 3. add your key
copy .env.example .env        # Windows
# cp .env.example .env        # Mac / Linux
# then open .env and paste your Gemini key after GEMINI_API_KEY=

# 4. run
streamlit run app.py
```

The first time you add a paper, the embedding model (about 90 MB) downloads once.

Never commit your `.env` file. It is already in `.gitignore`.

## How the RAG pipeline works

1. **Load**: paper text comes from an arXiv PDF, an uploaded PDF, or pasted text (`papers.py`).
2. **Chunk**: text is split into overlapping windows of about 220 words (`rag.py`).
3. **Embed**: each chunk becomes a vector with `all-MiniLM-L6-v2` (runs locally, free).
4. **Index**: vectors go into a FAISS index (cosine similarity).
5. **Retrieve**: a question is embedded and the top 5 closest chunks are fetched.
6. **Generate**: the chunks are put in the prompt and Gemini answers using only those, citing them as [1], [2] (`features.py`).

Summaries, terms and gap analysis send the full paper text to Gemini directly since its context window is large.
Chat and Compare use retrieval, which is where the RAG happens.

## Files

- `app.py` the Streamlit interface
- `features.py` prompts for each feature
- `rag.py` chunking, embeddings, FAISS index
- `papers.py` arXiv search and PDF text extraction
- `llm.py` Gemini wrapper (reads the key from the environment)

## Troubleshooting

- **Model not found error**: set `GEMINI_MODEL` in `.env` to a model name shown in Google AI Studio.
- **429 / quota errors**: you hit the free tier rate limit. Wait a minute, the app retries a few times by itself.
- **Empty or garbled paper text**: scanned PDFs have no text layer and there is no OCR here. Use the paste option or an arXiv paper.
- **arXiv search fails**: arXiv rate limits requests. Wait a few seconds and retry.

## Ideas to extend it for the report

- Save the library to disk so papers survive a restart
- Add a reranker after retrieval to improve answer quality
- Evaluate retrieval quality (hit rate on a set of questions you write yourself)
- Compare chunk sizes (150 vs 220 vs 400 words) and report which works best
