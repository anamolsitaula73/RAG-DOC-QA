# Document Q&A Chatbot (RAG)

A retrieval-augmented Q&A chatbot that answers questions about a set of PDF
documents, grounded strictly in their content. If the answer isn't in the
documents, the bot says so instead of guessing. Every answer includes the
source document and page number it came from.

## How it works

1. **Ingestion** (`ingest.py`) — reads all PDFs in `docs/`, splits each page
   into overlapping text chunks, embeds them with OpenAI's
   `text-embedding-3-small`, and stores them in a local **Chroma** vector
   database (`chroma_db/`), tagged with the source filename and page number.
2. **Retrieval + Answering** (`rag_pipeline.py`) — embeds the user's question,
   retrieves the most relevant chunks, filters out anything below a similarity
   threshold, and asks the LLM (`gpt-4o-mini`) to answer **using only that
   retrieved context**. If nothing relevant is found, it returns a fixed
   "not found in documents" message rather than letting the model guess.
3. **UI** (`app.py`) — a minimal Streamlit chat interface for testing.

## Why Chroma instead of Pinecone

For a prototype with 10-20 documents, Chroma runs entirely locally with no
account setup, no network latency, and no cost — and it's easy to inspect
the index directly while debugging. If you later need to scale to hundreds
of documents or multiple concurrent users, the retrieval logic in
`rag_pipeline.py` can be swapped to Pinecone or Weaviate with minimal changes,
since the rest of the pipeline (chunking, prompting, citation logic) stays
the same.

## How hallucinations are prevented

- The system prompt instructs the model to answer **only** from the provided
  context and to say explicitly when it can't find an answer.
- Retrieved chunks below a similarity threshold are discarded before the
  model ever sees them — if nothing passes the threshold, the app returns
  the "not found" message directly, skipping generation entirely.
- Every chunk carries its original document name and page number as
  metadata, so citations are always ground-truth from the ingestion step,
  never generated or guessed by the model.
- The chat model is called with `temperature=0` for consistent, non-creative
  answers.

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

(Use a virtual environment if you prefer: `python -m venv venv && source venv/bin/activate`)

### 2. Add your OpenAI API key

```bash
cp .env.example .env
```

Then open `.env` and paste in your key:

```
OPENAI_API_KEY=sk-...
```

### 3. Add your documents

Place your PDF files into the `docs/` folder:

```
docs/
  policy.pdf
  handbook.pdf
  ...
```

### 4. Run ingestion

```bash
python ingest.py
```

This reads all PDFs in `docs/`, builds the vector index, and saves it to
`chroma_db/`. Re-run this any time you add, remove, or change documents.

### 5. Launch the chatbot

```bash
streamlit run app.py
```

Open the local URL Streamlit prints (usually `http://localhost:8501`) and
start asking questions.

## Project structure

```
.
├── docs/              # Put your source PDFs here
├── chroma_db/         # Auto-generated vector store (created by ingest.py)
├── ingest.py          # One-time/on-demand document ingestion script
├── rag_pipeline.py     # Core retrieval + grounded-answer logic
├── app.py             # Streamlit chat interface
├── requirements.txt
├── .env.example
└── README.md
```

## Configuration notes

- **Chunk size / overlap** (`ingest.py`): defaults to 800 characters with 150
  overlap. Adjust `CHUNK_SIZE` / `CHUNK_OVERLAP` if your documents have very
  short or very dense sections.
- **Similarity threshold** (`rag_pipeline.py`): `DISTANCE_THRESHOLD = 0.9` was
  chosen as a reasonable starting point for `text-embedding-3-small`. If the
  bot is too eager to say "not found," raise it slightly; if it's answering
  from irrelevant chunks, lower it. Test against your own documents and
  tune as needed.
- **Models**: uses `text-embedding-3-small` (embeddings) and `gpt-4o-mini`
  (chat) by default — both inexpensive and fast. Swap `CHAT_MODEL` in
  `rag_pipeline.py` for a stronger model if higher accuracy is needed.

## Scope / limitations (by design, per project scope)

- No authentication or multi-user support — intended for local/internal use.
- No deployment configuration included — this is a local-run prototype.
- Assumes text-based PDFs; scanned/image-only PDFs will need OCR
  (e.g. `pytesseract`) added to the ingestion step, which is out of scope
  for this version but straightforward to add later.
