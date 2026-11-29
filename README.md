# SIGNAL: a local RAG agent that shows its work

Ask questions about your own PDF and text files. Everything runs on your machine: a FastAPI backend, a local Qwen model served by Ollama, and a React interface that shows how each answer was found.

<!--
Add screenshots after you create the docs/screenshots folder:
![Ask screen](docs/screenshots/ask.png)
![Answer with sources](docs/screenshots/answer.png)
![Trace](docs/screenshots/trace.png)
-->

## What it does

- **Hybrid retrieval.** Every real question is searched two ways at once: BM25 keyword search and dense vector search (ChromaDB with `all-MiniLM-L6-v2` embeddings). The two ranked lists are merged with Reciprocal Rank Fusion (k = 60).
- **Grounded answers only.** Qwen 3.5 (4B, via Ollama) answers strictly from the retrieved chunks. If nothing scores above the relevance cutoff (0.40), the language model is not called and the app says it found no match.
- **Small talk skips retrieval.** Greetings, thanks, and "who are you" style questions are answered conversationally without searching.
- **Follow-up questions.** Each conversation keeps its history. A follow-up like "what technologies did I use in the second one?" is rewritten into a standalone search query before retrieval.
- **Visible sources.** Each answer lists the chunks it used: filename, page, section, BM25 rank, dense rank, and fused score.
- **Archive.** Upload PDF or TXT files, reindex them, and delete them. Uploads are deduplicated by content hash.
- **Trace.** Shows how an answer was found (router decision, both retrieval lanes, scores, and fallback) plus simple stats across your questions.

## How a question flows

```
question
   |
   v
conversational? --yes--> short reply, no search
   |
   no
   v
planner (picks section / document targets)
   |
   +--> BM25 keyword lane ---+
   |                         +--> RRF fusion --> top chunks
   +--> dense vector lane ---+
                                     |
                      best score >= 0.40 ?
                         |                |
                        yes               no
                         v                v
                 Qwen answers       "nothing matched well
                 from chunks         enough" (no LLM call)
```

When a question names a document (for example "my resume"), retrieval is limited to the matching file. For summary-style questions about one document, its chunks are passed to the model in order.

## Run it locally

**Requirements:** Python 3.10+, Node.js 18+, and [Ollama](https://ollama.com).

**1. Start the language model**

```bash
ollama pull qwen3.5:4b
ollama serve
```

**2. Start the backend**

```bash
cd backend
python -m venv venv
# Windows PowerShell: .\venv\Scripts\Activate.ps1
# macOS / Linux:      source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

- Health check: http://127.0.0.1:8000/health
- Interactive API docs: http://127.0.0.1:8000/docs

**3. Start the frontend**

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173.

## Using the app

| Route | Screen |
| --- | --- |
| `/` | Ask: start a new conversation |
| `/c/:threadId` | A conversation, with each question above its answer |
| `/archive` | Upload, reindex and delete documents |
| `/trace` | How answers were found, and stats across questions |
| `/about` | The stack, live backend health, and clearing saved conversations |

Conversations are saved in your browser's `localStorage`. The browser Back and Forward buttons move between screens.

## API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `POST` | `/api/agent/run` | Ask a question. Optional `conversation_id` for follow-ups |
| `POST` | `/api/documents/upload` | Ingest a PDF or TXT file (max 10 MB). `?reindex=true` replaces existing chunks |
| `POST` | `/api/documents/reindex` | Rebuild the chunks of an existing document |
| `GET` | `/api/documents` | List indexed documents |
| `GET` | `/health` | Backend status |

Example:

```bash
curl -X POST http://127.0.0.1:8000/api/agent/run \
  -H "Content-Type: application/json" \
  -d '{"query": "What projects are in my resume?"}'
```

The response includes `generated_answer`, `planner_decision`, `used_fallback_tool`, `sources`, and a `trace` with the BM25, dense and fused rankings.

## Configuration

Set these in `backend/.env` (see `.env.example`):

```
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3.5:4b
OLLAMA_TEMPERATURE=0.2
OLLAMA_NUM_PREDICT=300
OLLAMA_TIMEOUT_SECONDS=30.0
ENABLE_LLM_GENERATION=true
SCORE_THRESHOLD=0.40
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
```

## Tests

```bash
cd backend
python -m pytest tests -v
```

The tests run offline with a mocked Ollama. They cover ingestion, chunking, BM25, RRF, planner routing, no-match handling, conversation memory, and the API.

## Project layout

```
backend/
  app/
    agents/       planner and orchestrator
    ingestion/    extraction, structure-aware chunking, indexing
    retrieval/    BM25, dense search, RRF, ChromaDB store
    services/     Ollama client, query rewriting, conversation store
  tests/
frontend/         React + Vite interface (SIGNAL)
```

The repository root also holds the original Chrome extension popup (`manifest.json`, `popup.html`, `popup.js`), kept for reference.

## Tech stack

- **Backend:** Python, FastAPI, Pydantic, `rank-bm25`, ChromaDB, Sentence Transformers, `pypdf`
- **Model:** Qwen 3.5 4B through Ollama
- **Frontend:** React, Vite, React Router, GSAP, three.js with react-three-fiber

## Limitations

- A 4B model can still make mistakes, so always check the cited sources.
- RRF scores reflect rank, not absolute relevance. The 0.40 cutoff is a tuned heuristic, not a guarantee.
- The conversation memory used for follow-up rewriting lives in server memory and resets when the backend restarts. Your saved conversations stay in the browser.
- The dotted background on the Ask screen is decorative. It is not a real projection of your document embeddings.
- There is no external vector-database fallback. When local retrieval finds nothing, the app returns a no-match message.
