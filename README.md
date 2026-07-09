# PDF RAG (Weaviate + Gradio)

A minimal RAG system: upload PDFs, they get chunked and indexed in Weaviate,
then you ask questions and get answers grounded in your documents with
source citations.

## How it works

- **Weaviate** stores each chunk and handles embeddings *and* generation
  itself, via its `text2vec-openai` and `generative-openai` modules — no
  separate embedding/LLM calls in the app code.
- **`ingest.py`** — extracts text per PDF page (`pypdf`), splits it into
  overlapping ~500-word chunks, and batch-uploads them.
- **`rag.py`** — runs a `near_text` + `grouped_task` query against Weaviate,
  which retrieves the top chunks and asks the LLM to answer using them.
- **`app.py`** — Gradio UI with an Upload tab and an Ask tab.

## Setup

1. **Start Weaviate locally** (requires Docker):
   ```bash
   docker compose up -d
   ```

2. **Install Python deps**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Add your OpenAI API key**:
   ```bash
   cp .env.example .env
   # edit .env and paste in your key
   ```

4. **Run the app**:
   ```bash
   python app.py
   ```
   Gradio will print a local URL (usually `http://127.0.0.1:7860`).

## Using it

- Go to the **Upload** tab, drop in one or more PDFs, click **Ingest**.
- Go to the **Ask** tab and ask questions. Answers include the source
  filename and page number for each chunk that was used.

You can also ingest from the command line instead of the UI:
```bash
python ingest.py path/to/file1.pdf path/to/file2.pdf
```

## Notes / things worth trying next

- Chunking is word-count based (`CHUNK_SIZE` / `CHUNK_OVERLAP` in
  `ingest.py`) — try sentence- or paragraph-aware chunking instead.
- Retrieval always pulls a fixed `limit=5` chunks — try tuning that, or
  switching `near_text` to `hybrid` (keyword + vector search).
- No dedup/versioning — re-ingesting the same PDF adds duplicate chunks.
- No auth — fine for local practice, not for anything you'd expose publicly.