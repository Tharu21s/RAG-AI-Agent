# Reasoning AI Agent

A Chrome Extension powered by a modular Python + FastAPI backend demonstrating agentic reasoning, dynamic planning, hybrid information retrieval, persistent vector database storage with ChromaDB, BM25 lexical search, Reciprocal Rank Fusion (RRF), document ingestion (PDF & TXT), threshold-based tool fallback, and execution tracing.

---

## 1. Project Overview

The **Reasoning AI Agent** is a Chrome Extension Manifest V3 application paired with a local FastAPI backend. It allows users to ask natural language queries directly from their browser toolbar. The backend agent dynamically inspects the query, selects an optimal retrieval strategy (keyword, semantic, or hybrid search), computes candidate relevance scores, and executes a fallback tool if confidence falls below an acceptable threshold.

> [!NOTE]
> **Architecture Updates**:
> - **Phase 3B: Conversational RAG & Memory (`app.services.conversation_store`, `app.services.query_rewriter`)**:
>   - **Multi-Turn Sessions**: Supports optional `conversation_id` in requests and returns active `conversation_id` in responses. Sessions maintain separate user/assistant message histories without mixing. When omitted, a unique session ID is generated automatically.
>   - **In-Memory Store & LRU Eviction**: Thread-safe in-memory store with configurable limits (`MAX_CONVERSATION_MESSAGES=20`, `MAX_CONVERSATIONS=100`). Trims older messages and evicts least recently used conversations. *Note: In-memory store resets when the backend restarts.*
>   - **Follow-Up Question Detection**: Distinguishes contextual follow-ups (containing pronouns like "it", ordinals like "the second one", or continuation phrases like "tell me more") from standalone queries, preventing unnecessary rewriting of complete questions.
>   - **Standalone Query Rewriting**: Converts contextual follow-up questions into standalone search queries using local Ollama (`qwen3.5:4b`) with low token limits (`OLLAMA_REWRITE_NUM_PREDICT=100`, temperature 0.1). Validates output and gracefully falls back to the original query on network timeouts or errors.
>   - **Strict Grounding with Conversation Context**: Retrieval runs against the rewritten query. Qwen receives retrieved document chunks as primary evidence and conversation history for conversational continuity. Never invents facts from conversation history.
> - **Phase 3A: Local LLM Answer Generation (`app.services.llm_service`)**: Integrates local Ollama LLM (`qwen3.5:4b`) to synthesize natural language answers strictly grounded in retrieved document chunks. Employs async HTTP client (`httpx.AsyncClient`) for high concurrency and sync fallback for legacy callers.
> - **Strict Grounding & Anti-Hallucination**: Answers rely exclusively on retrieved context chunks. Thinking is disabled (`think: false` in Ollama API payload, plus defensive `<think>...</think>` tag stripping). When facts are absent from the context, Qwen explicitly states that the documents do not contain the answer.
> - **Section-Aware Retrieval & Ranking Prioritization (`app.agents.orchestrator`, `app.agents.planner`)**: Automatically maps detected user intents (projects, skills, certifications, education, experience) to canonical document section headings. In hybrid and semantic retrieval, candidate chunks matching targeted sections are elevated, maintaining logical document flow by `chunk_index`, while unrelated files (e.g. `consensus.txt`) are excluded from context windows.
> - **BM25 Query Stop-Word Filtering (`app.retrieval.bm25_search`)**: Strips non-informative English stop words (such as `"on"`, `"have"`, `"what"`) from queries during lexical retrieval, preventing rare occurrences of short prepositions from inflating BM25 scores for unrelated documents.
> - **Expanded Candidate Pool Depth for RRF Fusion**: Increased intermediate candidate retrieval depth (`pool_size = 10`) from BM25 and dense vector search before computing Reciprocal Rank Fusion, eliminating premature truncation of relevant chunks.
> - **Source Attribution**: Retains source chunk metadata (`filename`, `page_number`, `section`, `document_id`, `chunk_index`, `score`) and returns structured `sources` list in the response.
> - **Grounded Fallback Protection**: If retrieval confidence falls below `SCORE_THRESHOLD` (0.40) or no documents match, LLM inference is skipped (`status: "skipped"`), returning a clean no-info message and preserving the fallback trace without sending irrelevant data to the model.
> - **Structure-Aware Chunking (`app.ingestion.chunker`)**: Replaced rigid character slicing with structure-aware chunking preserving paragraph, bullet point, and section boundaries. Configurable defaults updated to `CHUNK_SIZE=1000` and `CHUNK_OVERLAP=200`. Avoids cutting words, sentences, and list items.
> - **Section Context Injection**: Automatically detects standard section headings (`SUMMARY`, `EDUCATION`, `TECHNICAL SKILLS`, `PROJECTS`, `EXPERIENCE`, `CERTIFICATIONS`, `ACHIEVEMENTS`, `LEADERSHIP`, etc.) and prefixes each chunk with `[Section: <HEADING>]` while storing the canonical section in `chunk.metadata["section"]`.
> - **Section-Aware Planner Routing (`app.agents.planner`)**: Queries mentioning section-oriented terms (e.g. `projects`, `skills`, `experience`, `education`, `certifications`) with > 3 words route directly to `hybrid` retrieval (combining BM25 lexical precision and dense semantic search via RRF) rather than defaulting to `semantic_search` on query length alone.
> - **Safe Document Re-Indexing (`app.ingestion.service`, `POST /api/documents/reindex`)**: Provides endpoints and service functions to re-index existing documents without duplicates, replacing previous chunks in ChromaDB, re-generating embeddings, and synchronizing the dynamic BM25 index.
> - **Document Ingestion (`POST /api/documents/upload`)**: Users can ingest PDF and TXT files directly into the knowledge base, with optional `reindex=true` parameter. File extensions and MIME types are strictly verified, empty files rejected, and payload limits enforced.
> - **Dynamic BM25 Indexing**: Newly ingested document chunks are immediately added to the active BM25 index and participate in lexical, semantic, and hybrid retrieval. Automatically syncs with persistent ChromaDB store.
> - **Persistence Across Restarts**: The BM25 index is automatically reloaded from persistent ChromaDB documents on application startup.
> - **RRF Fusion Filtering**: Documents with non-positive BM25 scores (`score <= 0.0`) are excluded from RRF fusion ranking to prevent artificial rank inflation of irrelevant documents.
> - **No-Match Fallback & Score Threshold**: Score threshold is configurable via `SCORE_THRESHOLD` (default `0.40`). When local retrieval confidence falls below 0.40 or no matching documents exist, a no-match response is triggered (`used_fallback_tool = true`, score `0.0`), skipping LLM generation and returning an honest no-match notification. External Pinecone vector search is not implemented (mocked fallback stub). `trace.closest_local_match` truthfully preserves the closest local candidate with its text, actual score (< 0.40), source, and chunk metadata.


---

## 2. Architecture & Workflow

```
+-----------------------------------------------------------+
|               Chrome Extension (Manifest V3)              |
|  popup.html  <--->  popup.js (fetch via REST API)         |
+-----------------------------+-----------------------------+
                              |
                     POST /api/agent/run
                              |
+-----------------------------v-----------------------------+
|               FastAPI Backend (backend/app)               |
|                                                           |
| 1. Request Validation (Pydantic schema validation)        |
| 2. Planner (app.agents.planner):                          |
|      - Short query (<= 3 words): keyword_search           |
|      - Section terms / 4-5 words: hybrid                  |
|      - Long query (> 5 words):   semantic_search          |
| 3. Dynamic Retrieval Pipeline (app.retrieval):            |
|      - Keyword Search: token-based exact word matching    |
|      - BM25 Retrieval: Dynamic BM25Okapi lexical index    |
|      - Dense Search: Persistent ChromaDB vector store     |
|        (all-MiniLM-L6-v2 embeddings, cosine space)        |
|      - Hybrid Retrieval: Reciprocal Rank Fusion (RRF)     |
|        RRF_score(d) = sum(1 / (k + rank(d))), k = 60      |
| 4. Candidate Ranking & Threshold Evaluation:              |
|      - Local score >= 0.40: Top local candidates accepted |
|      - Local score < 0.40:  No-match fallback triggered   |
|        (Pinecone not implemented; closest_local_match     |
|        preserved with actual score in execution trace)    |
| 5. Local LLM Answer Generation (Phase 3A: Qwen 3.5 4B):   |
|      - If confidence >= 0.40:                             |
|        Retrieved Chunks + System Prompt -> Ollama /api/chat|
|        (think: false, temperature: 0.2, num_predict: 300) |
|        -> Grounded answer with source document citations  |
|      - If fallback triggered:                             |
|        Skips LLM inference, returns polite no-info message|
| 6. Diagnostic Trace & Source Attribution:                 |
|      - Reasoning description, BM25/semantic/RRF rankings, |
|        top-k scores, latency, sources, and generation meta|
+-----------------------------------------------------------+
                              ^
                              | Document Ingestion
                     POST /api/documents/upload
                              |
+-----------------------------+-----------------------------+
|               Ingestion Pipeline (app.ingestion)          |
|                                                           |
| 1. File Type & Size Validation (.pdf, .txt, <= 10MB)      |
| 2. SHA-256 Content Hashing (Deduplication Check)          |
| 3. Text Extraction (pypdf page extractor / UTF-8 text)    |
| 4. Structure-Aware Chunking (Heading & Section Injection) |
| 5. Vector Store Ingestion (ChromaDB persistent store)     |
| 6. Dynamic BM25 Index Update (Immediate Searchability)    |
+-----------------------------------------------------------+
```

### Directory Structure

```
.
├── .gitignore                      # Excludes .env, caches, venv, and backend/data/
├── agent.js                        # Original JS agent logic (preserved)
├── background.js                   # Extension service worker (Manifest V3)
├── manifest.json                   # Chrome extension manifest
├── popup.html                      # Extension popup UI
├── popup.js                        # Frontend client making fetch() calls to API
├── README.md                       # Complete documentation
└── backend/
    ├── .env                        # Local environment configuration
    ├── .env.example                # Sample environment template
    ├── requirements.txt            # Python dependencies (pypdf, httpx, etc.)
    ├── data/
    │   └── chroma/                 # Persistent ChromaDB storage directory (git-ignored)
    ├── app/
    │   ├── __init__.py
    │   ├── config.py               # Settings & environment variable loader
    │   ├── main.py                 # FastAPI app, lifespan handler, and endpoints
    │   ├── agents/
    │   │   ├── __init__.py
    │   │   ├── planner.py          # Strategy selection (keyword/semantic/hybrid)
    │   │   └── orchestrator.py     # End-to-end agent workflow, LLM caller & fallback
    │   ├── ingestion/
    │   │   ├── __init__.py
    │   │   ├── chunker.py          # Structure-aware text chunking with section headers
    │   │   ├── extractor.py        # PDF (pypdf) and TXT text extraction
    │   │   └── service.py          # Document ingestion and storage coordination
    │   ├── models/
    │   │   ├── __init__.py
    │   │   └── schemas.py          # Pydantic schemas (AgentRunResponse, SourceDocument, etc.)
    │   ├── retrieval/
    │   │   ├── __init__.py
    │   │   ├── bm25_search.py      # Dynamic BM25Okapi lexical retrieval module
    │   │   ├── dataset.py          # Local document knowledge base
    │   │   ├── embeddings.py       # Sentence Transformers model loader & vector math
    │   │   ├── hybrid.py           # Normalized Score Fusion utility
    │   │   ├── keyword_search.py   # Token-based keyword matching algorithm
    │   │   ├── rrf.py              # Reciprocal Rank Fusion (RRF) algorithm
    │   │   ├── semantic_search.py  # Semantic search interface with ChromaDB
    │   │   └── vector_store.py     # Persistent ChromaDB client and collection management
    │   └── services/
    │       ├── __init__.py
    │       └── llm_service.py      # Phase 3A: Ollama HTTP client & Qwen 3.5 answer generator
    └── tests/
        ├── __init__.py
        ├── conftest.py             # Autouse fixtures and offline Ollama mocks
        ├── test_agent.py           # Core agent, retrieval, chunking & reindex tests
        └── test_llm_generation.py  # Phase 3A LLM generation, grounding & fallback tests
```

---

## 3. Technology Stack

- **Backend**: Python 3.12+, FastAPI, Uvicorn, Pydantic V2, Python-dotenv
- **Local LLM**: Ollama (`http://localhost:11434`), `qwen3.5:4b`, `httpx` (async/sync HTTP clients)
- **Document Processing**: `pypdf` (PDF extraction), `python-multipart` (multipart form handling)
- **Lexical Retrieval**: `rank-bm25` (`BM25Okapi`) with dynamic incremental indexing
- **Vector Database**: ChromaDB (`PersistentClient`, HNSW cosine distance space)
- **Machine Learning & NLP**: Sentence Transformers (`all-MiniLM-L6-v2`), PyTorch, NumPy
- **Rank Fusion**: Reciprocal Rank Fusion (RRF with $k=60$)
- **Testing**: Pytest, AnyIO, FastAPI TestClient (`httpx`), 100% offline mock fixtures
- **Frontend / Extension**: HTML5, CSS3, JavaScript (ES6+), Chrome Extension Manifest V3
- **Security**: Strict CORS policy (`chrome-extension://*`, `localhost`), safe DOM manipulation (`textContent` only, zero `innerHTML`), strict input validation


---

## 4. Key Retrieval and Ingestion Modules

### 1. Document Extraction & Structure-Aware Chunking (`extractor.py`, `chunker.py`)
- **PDF Extraction**: Reads pages with `pypdf.PdfReader`, preserving 1-indexed page numbers. Detects encryption and corrupt streams gracefully.
- **TXT Extraction**: Decodes text using UTF-8 (with fallback to UTF-8-sig).
- **Structure-Aware Chunking**: Splits document pages into overlapping windows based on `CHUNK_SIZE` (default 1000 characters) and `CHUNK_OVERLAP` (default 200 characters), snapping to paragraph (`\n\n`), bullet point (`\n●`, `\n•`, `\n-`), line break, sentence, and word boundaries. Avoids chopping words or list items.
- **Section Heading Detection & Context Injection**: Identifies canonical uppercase section headings (`SUMMARY`, `EDUCATION`, `TECHNICAL SKILLS`, `PROJECTS`, `EXPERIENCE`, `CERTIFICATIONS`, `ACHIEVEMENTS`, `LEADERSHIP`). Injects clean `[Section: <HEADING>]\n` context into chunk text and stores `metadata["section"]`.
- **Metadata**: Each chunk stores `document_id`, `filename`, `chunk_index`, `page_number`, `source`, and `section`.

### 2. Dynamic BM25 Lexical Retrieval (`bm25_search.py`)
- **DynamicBM25Index**: Manages incremental chunk ingestion without duplicates.
- **Persistent Reload**: On application startup, the lifespan handler reloads all persisted documents from ChromaDB, re-indexing predefined documents and uploaded chunks.
- **Zero-Score Filtering**: Documents receiving a BM25 score of $0.0$ are excluded from RRF fusion ranking.

### 3. Persistent ChromaDB Vector Store (`vector_store.py`)
- **Persistent Client**: Stores documents, IDs, metadata, and dense vectors locally at `backend/data/chroma/` using `chromadb.PersistentClient`.
- **HNSW Cosine Space**: Collection created with `metadata={"hnsw:space": "cosine"}`.
- **Chunk Ingestion**: `add_chunks` checks existing chunk IDs and computes embeddings only for new chunks.
- **Deduplication**: Content hashing prevents duplicate file ingestion.

### 4. Reciprocal Rank Fusion (`rrf.py`)
- Combines BM25 and dense retrieval rankings using:
  $$\text{RRF\_score}(d) = \sum_{m \in M} \frac{1}{k + \text{rank}_m(d)} \quad (k = 60)$$
- Preserves chunk metadata across rankings.

---

## 5. API Endpoints

### 1. Query Reasoning Agent: `POST /api/agent/run`

Supports standalone queries and multi-turn conversational sessions via optional `conversation_id`.

#### Turn 1: Initial Query
Request:
```json
{
  "query": "What projects are in my resume?"
}
```

Response:
```json
{
  "conversation_id": "30e2db78d6af4121a4d5e1d7c740c821",
  "planner_decision": "hybrid",
  "used_fallback_tool": false,
  "best_match": {
    "text": "[Section: PROJECTS]\nHealth Coach Application System...",
    "score": 0.0306,
    "source": "Tharun_Resume.pdf",
    "metadata": {
      "filename": "Tharun_Resume.pdf",
      "section": "PROJECTS",
      "chunk_index": 4
    }
  },
  "trace": {
    "conversation_id": "30e2db78d6af4121a4d5e1d7c740c821",
    "original_query": "What projects are in my resume?",
    "rewritten_query": null,
    "is_followup": false,
    "reasoning": "Planner selected: hybrid",
    "latency_ms": 142
  },
  "generated_answer": "Based on the provided documents, you have worked on:\n1. Health Coach Application System\n2. Disease Information Chatbot (Disease Bot)\n3. Real-Time Closed Captioning System",
  "sources": [...]
}
```

#### Turn 2: Contextual Follow-Up (Query Rewriting in Action)
Send the returned `conversation_id` with a follow-up query:
Request:
```json
{
  "conversation_id": "30e2db78d6af4121a4d5e1d7c740c821",
  "query": "What technologies did I use in the second one?"
}
```

Response:
```json
{
  "conversation_id": "30e2db78d6af4121a4d5e1d7c740c821",
  "planner_decision": "hybrid",
  "used_fallback_tool": false,
  "best_match": {
    "text": "[Section: PROJECTS]\nDisease Information Chatbot...",
    "score": 0.0306,
    "source": "Tharun_Resume.pdf"
  },
  "trace": {
    "conversation_id": "30e2db78d6af4121a4d5e1d7c740c821",
    "original_query": "What technologies did I use in the second one?",
    "rewritten_query": "What technologies were used in the Disease Information Chatbot (Disease Bot) project?",
    "is_followup": true,
    "reasoning": "Planner selected: hybrid",
    "latency_ms": 210
  },
  "generated_answer": "The technologies used in the second project, Disease Information Chatbot (Disease Bot), are: Node.js, Dialogflow, REST API, Twilio, and NLP.",
  "sources": [...]
}
```

### 2. Upload Document: `POST /api/documents/upload`

Upload a PDF or TXT document (max 10MB) to ingest it into ChromaDB and the dynamic BM25 index:

#### cURL Example (TXT):
```bash
curl -X POST "http://127.0.0.1:8000/api/documents/upload" \
     -F "file=@sample.txt"
```

#### cURL Example (PDF):
```bash
curl -X POST "http://127.0.0.1:8000/api/documents/upload" \
     -F "file=@documentation.pdf"
```

Response (`200 OK`):
```json
{
  "status": "success",
  "document_id": "doc_a1b2c3d4e5f60718",
  "filename": "documentation.pdf",
  "chunks_created": 6,
  "message": "Document 'documentation.pdf' successfully processed and indexed into 6 chunks."
}
```

If the document content has already been uploaded:
```json
{
  "status": "already_exists",
  "document_id": "doc_a1b2c3d4e5f60718",
  "filename": "documentation.pdf",
  "chunks_created": 0,
  "message": "Document 'documentation.pdf' is already indexed in the knowledge base."
}
```

To re-index an existing upload directly via upload endpoint:
```bash
curl -X POST "http://127.0.0.1:8000/api/documents/upload?reindex=true" \
     -F "file=@documentation.pdf"
```

### 3. Re-index Existing Document: `POST /api/documents/reindex`

Re-indexes an existing document already stored in ChromaDB using the new structure-aware chunker:

```bash
curl -X POST "http://127.0.0.1:8000/api/documents/reindex" \
     -H "Content-Type: application/json" \
     -d '{"document_id": "doc_1e5c28f32553f34a"}'
```

Response (`200 OK`):
```json
{
  "status": "reindexed",
  "document_id": "doc_1e5c28f32553f34a",
  "filename": "Tharun_Resume.pdf",
  "chunks_created": 8,
  "message": "Document 'Tharun_Resume.pdf' successfully re-indexed into 8 structure-aware chunks."
}
```

---

## 5. Installation Instructions

### Prerequisites

- Python 3.10+ installed
- Google Chrome or any Chromium-based browser (Edge, Brave)

### Setup Backend Environment

1. Navigate to the `backend` directory:
   ```bash
   cd backend
   ```

2. (Optional but recommended) Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # On Windows (PowerShell):
   .\venv\Scripts\Activate.ps1
   # On Linux/macOS:
   source venv/bin/activate
   ```

3. Install required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Create your `.env` configuration file from the template:
   ```bash
   cp .env.example .env
   ```

---

## 6. How to Start the FastAPI Server

From the `backend` directory, start the server using Uvicorn:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

The server will start at:
- **API Base**: `http://127.0.0.1:8000`
- **Health Check**: `http://127.0.0.1:8000/health`
- **Interactive Swagger Docs**: `http://127.0.0.1:8000/docs`

Upon startup, the FastAPI lifespan handler initializes the ChromaDB client and verifies that the dataset is loaded into the persistent collection at `backend/data/chroma/`.

---

## 7. Phase 3A: Local LLM Answer Generation (Ollama & Qwen 3.5 4B)

Phase 3A integrates a local Large Language Model as the final synthesis and answer-generation layer following the retrieval pipeline:

$$\text{User Query} \longrightarrow \text{Planner} \longrightarrow \text{Retrieval (ChromaDB + BM25)} \longrightarrow \text{RRF Fusion} \longrightarrow \text{Retrieved Chunks} \longrightarrow \text{Qwen 3.5 4B} \longrightarrow \text{Final Answer}$$

### Key Capabilities

1. **Dedicated LLM Service (`backend/app/services/llm_service.py`)**:
   - Communicates with Ollama's HTTP API at `POST {OLLAMA_BASE_URL}/api/chat`.
   - Offers both `generate_answer_async()` (`httpx.AsyncClient`) for asynchronous execution and `generate_answer()` (`httpx.Client`) for synchronous pipelines.
   - Temperature is set to `0.2` for deterministic, grounded outputs; `num_predict` is capped at `300` tokens.
   - Suppresses internal thinking tokens at the API level via `"think": false`, complemented by defensive regex stripping (`<think>.*?</think>`) to prevent reasoning leakage.

2. **Strict Context Grounding & Anti-Hallucination**:
   - The system prompt instructs Qwen to rely **exclusively** on the supplied context chunks.
   - If the retrieved documents do not contain sufficient facts to answer the question, Qwen directly states: *"The provided documents do not contain information to answer this question."*
   - Specific technical details, framework names, programming languages, and metrics from resume/PDF chunks are strictly preserved.

3. **Source Attribution (`sources`)**:
   - Each retrieved context chunk extracts `document_id`, `filename`, `page_number`, `section`, `chunk_index`, and `score`.
   - The API response contains a dedicated `sources` array attributing the evidence used to generate the answer.

4. **Grounded Fallback Protection**:
   - If retrieval confidence falls below `SCORE_THRESHOLD` (0.40) or no documents match, LLM inference is **skipped** (`status: "skipped"`).
   - Irrelevant text is **never** sent to the model, preventing hallucinated answers.
   - Returns a clear user-facing fallback message while preserving `trace.closest_local_match`.

5. **Fault Tolerance & Error Handling**:
   - Handled conditions: `httpx.ConnectError` (`status: "unavailable"`), `httpx.TimeoutException` (`status: "timeout"`), and HTTP error codes (`status: "failed"`).
   - The backend never crashes and always returns a clean `200 OK` response with informative status in `generation.error`.

6. **Configuration (`backend/.env`)**:
   ```ini
   OLLAMA_BASE_URL=http://localhost:11434
   OLLAMA_MODEL=qwen3.5:4b
   OLLAMA_TEMPERATURE=0.2
   OLLAMA_NUM_PREDICT=300
   OLLAMA_TIMEOUT_SECONDS=30.0
   ENABLE_LLM_GENERATION=true
   ```

---

## 8. How to Load the Chrome Extension

1. Open Google Chrome.
2. In the address bar, navigate to: `chrome://extensions`
3. Toggle the **Developer mode** switch in the top-right corner to **ON**.
4. Click the **Load unpacked** button in the top-left corner.
5. Select the root folder of this project (`d:\old\extension` where `manifest.json` is located).
6. The "Reasoning AI Agent" extension will appear in your extensions list.
7. Click the extension puzzle icon in Chrome's toolbar and pin "Reasoning AI Agent" to your toolbar.
8. Click the extension icon to open the popup, type a query, and click **Run**.

---

## 9. How to Test the API

### Automated Testing (Pytest)

Run all backend unit, integration, and security tests from the `backend` directory:

```bash
cd backend
python -m pytest tests -v
```

The 109 automated test cases cover:
- **Phase 3B Conversational RAG & Memory (`test_conversational_rag.py`)**:
  - Automatic `conversation_id` generation for initial turns
  - Follow-up question resolution resolving contextual references ("the second one", "its architecture")
  - Standalone query rewriting using local Ollama model (`qwen3.5:4b`)
  - Graceful fallback to original query on Ollama network errors (ConnectError, Timeout, HTTP 500)
  - Strict session isolation: separate conversations never mix histories
  - Configurable message limits trimming (`MAX_CONVERSATION_MESSAGES=20`) and LRU eviction (`MAX_CONVERSATIONS=100`)
  - Standalone question detection bypassing rewriting for independent queries
  - Empty history safety handling
  - Full API backward compatibility for requests with or without `conversation_id`
  - Multi-turn conversational flow integration
- **Section-Aware Retrieval & Ranking Prioritization (`test_section_retrieval.py`)**:
  - Target section detection from natural language queries (`PROJECTS`, `TECHNICAL SKILLS`, `CERTIFICATIONS`, etc.)
  - Query `"What projects have I worked on?"` elevating project chunks to top ranks without fallback
  - Query `"Explain my Health Coach Application System project."` retrieving specific project details
  - Query `"What technical skills are mentioned in my resume?"` retrieving skills chunk at rank 1
  - Query `"What certifications do I have?"` matching certifications section
  - Unrelated queries strictly avoiding resume project details and triggering fallback when score < 0.40
  - Context chunk selection strictly excluding unrelated files (`consensus.txt`) when document targets exist
- **Phase 3A Local LLM Generation (Ollama + Qwen 3.5 4B)**:
  - Payload parameters (`think: false`, `temperature: 0.2`, `num_predict: 300`)
  - Defensive removal of `<think>...</think>` tags
  - Source attribution extraction (`document_id`, `filename`, `page_number`, `section`, `chunk_index`, `score`)
  - Synchronous and asynchronous answer generation
  - Ollama offline connection errors (`httpx.ConnectError` -> status `unavailable`)
  - Ollama timeout handling (`httpx.TimeoutException` -> status `timeout`)
  - HTTP error code handling (`500` -> status `failed`)
  - Fallback suppression (skips LLM when score < `SCORE_THRESHOLD`, preserves `closest_local_match`)
  - Generation disable toggle (`ENABLE_LLM_GENERATION=false`)
  - Complete `POST /api/agent/run` contract verification with `generated_answer`, `sources`, and `generation` metadata
- **Fallback Threshold & Preservation**: Local scores $\ge 0.40$ (e.g. `0.5038`) accepted without fallback, scores $< 0.40$ (e.g. `0.1429`) trigger fallback, `trace.closest_local_match` preserves the top local candidate, and empty local candidate sets handled safely
- **PDF & TXT Text Extraction**: Multi-page text extraction with page numbers, UTF-8 text decoding, empty file handling, and corrupt PDF rejection
- **Text Chunking & Metadata**: Overlapping chunk generation, boundary handling, and preservation of `document_id`, `filename`, `chunk_index`, `page_number`, and `source`
- **Dynamic BM25 Indexing**: Incremental chunk ingestion, duplicate avoidance, and reloading persisted documents on restart
- **Document Ingestion Endpoint (`POST /api/documents/upload`)**: Multipart uploads, duplicate detection, extension validation, empty file rejection, and file size limits (HTTP 413)
- **Zero-Score BM25 Exclusion**: RRF ranking excludes documents receiving BM25 score of $0.0$
- **BM25 Lexical Retrieval**: BM25Okapi scoring, document ranking, empty query handling, and empty corpus safety
- **Reciprocal Rank Fusion (RRF)**: Mathematical fusion calculation ($k=60$), multi-list aggregation, single-list appearances, deduplication, and normalized confidence computation
- **Hybrid Retrieval Integration**: Orchestrator hybrid pipeline integrating BM25 and ChromaDB dense retrieval via RRF, with trace diagnostics (`bm25_rankings`, `semantic_rankings`, `rrf_rankings`)
- **ChromaDB vector store**: Document insertion, count verification, and deduplication
- **Data persistence**: Verifying that documents remain available after client reopen / restart
- **Semantic retrieval with ChromaDB**: Similarity ranking and distance conversion
- **Sentence Transformers embedding generation**: Shape, dtype, unit norm, and zero-vector safety
- **Semantic similarity comparison**: Similar sentences score $> 0.75$, unrelated sentences score $< 0.20$
- **Token-based keyword search**: False-positive prevention (`"hi"` does not match `"this"`)
- **Planner strategy selection**: Short (keyword), medium (hybrid), and long (semantic) queries
- **FastAPI diagnostics**: Health check (`GET /health`)
- **Validation**: HTTP 422 for empty, whitespace-only, missing, or invalid queries
- **Security & CORS**: Preflight verification for Chrome Extension origins


### Manual API Testing via cURL / PowerShell

#### Test 1: Short Query (Keyword Search)
```bash
curl -X POST "http://127.0.0.1:8000/api/agent/run" \
     -H "Content-Type: application/json" \
     -d '{"query": "AI agents"}'
```

#### Test 2: Medium Query (Hybrid Search with BM25 + Dense ChromaDB via RRF)
```bash
curl -X POST "http://127.0.0.1:8000/api/agent/run" \
     -H "Content-Type: application/json" \
     -d '{"query": "AI agents reasoning tools"}'
```

#### Test 3: Long Query with Persistent ChromaDB Vector Search
```bash
curl -X POST "http://127.0.0.1:8000/api/agent/run" \
     -H "Content-Type: application/json" \
     -d '{"query": "How do artificial intelligence agents function and plan actions?"}'
```

#### Test 4: Unrelated Query (Triggers Fallback Tool)
```bash
curl -X POST "http://127.0.0.1:8000/api/agent/run" \
     -H "Content-Type: application/json" \
     -d '{"query": "What is the capital city of Australia and what is the current weather?"}'
```

#### Test 5: Multi-Turn Conversational Follow-up (Phase 3B)
Turn 1: Initial query (note returned `conversation_id`):
```bash
curl -X POST "http://127.0.0.1:8000/api/agent/run" \
     -H "Content-Type: application/json" \
     -d '{"query": "What projects are mentioned in my resume?"}'
```

Turn 2: Follow-up question using the returned `conversation_id`:
```bash
curl -X POST "http://127.0.0.1:8000/api/agent/run" \
     -H "Content-Type: application/json" \
     -d '{"conversation_id": "<PASTE_CONVERSATION_ID_HERE>", "query": "What technologies did I use in the second one?"}'
```

---

## 9. Security Highlights

- **Safe DOM Manipulation**: The frontend (`popup.js`) never uses `innerHTML` to render API responses. Every element and text node is created using `document.createElement`, `document.createTextNode`, and `textContent`, preventing Cross-Site Scripting (XSS).
- **CORS Protection**: Access is restricted to `chrome-extension://*` origins and localhost development origins. Arbitrary wildcards (`*`) are disallowed.
- **Strict Input Validation**: Pydantic models validate incoming queries and reject empty strings or whitespace-only queries with standard HTTP 422 errors.
- **Environment Separation**: API keys, ChromaDB storage paths, and configurable settings are loaded from environment variables (`.env`) and never hardcoded in source control.
