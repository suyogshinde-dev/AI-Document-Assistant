# AI Document Assistant (Local RAG)

A full-stack, privacy-first **AI Document Assistant** powered by **Retrieval-Augmented Generation (RAG)**. Upload PDF documents, extract and chunk text locally, index semantic embeddings with **FAISS** and **Ollama (`nomic-embed-text`)**, and ask grounded questions answered by **`qwen3:1.7b`** with page-level source citations—with **zero paid APIs**.

Built for lightweight local hardware (tested for 16 GB RAM and 4 GB VRAM laptops) using **Django REST Framework**, **MySQL**, **PyMuPDF**, **FAISS**, **Ollama**, and **React + Vite**.

---

## Key Features

- **PDF Upload & Validation**: Accepts `.pdf` files up to **10 MB** with extension, size, and `%PDF-` magic-header validation, plus handling for image-only/blank PDFs (`no_text`) and unreadable files (`failed`).
- **Page-Wise Text Extraction & Chunking**: Extracts text page-by-page using **PyMuPDF** (`pymupdf`) and splits each page into overlapping chunks (~`800` characters with `120`-character overlap) stored in **MySQL** (`Document` and `DocumentChunk`).
- **Local Semantic Indexing (FAISS + Ollama)**: Embeds document chunks in batches using Ollama's `/api/embed` endpoint with **`nomic-embed-text`** and stores a normalized `IndexFlatIP` cosine-similarity index locally (`chunks.faiss` + `chunk_ids.json`).
- **Grounded Question Answering & Citations**: Retrieves the top matching chunks from FAISS (globally or scoped to a selected `document_id`) and prompts **`qwen3:1.7b`** via Ollama's `/api/generate` endpoint to answer strictly from the retrieved context—returning the answer alongside document title, page number, and expandable source excerpts.
- **SaaS-Style Dashboard UI**: Responsive React + Vite interface with drag-and-drop PDF upload, document management list with refresh & selection, suggested question chips, chat bubbles, loading states, and collapsible citations.

---

## Screenshots

> Add your screenshots to the `screenshots/` folder at the repository root using the filenames below so they render automatically on GitHub.

### Dashboard Overview
![AI Document Assistant Dashboard](screenshots/dashboard.png)

### PDF Upload & Document List
![PDF Upload and Document Processing](screenshots/pdf-upload.png)

### RAG Answer & Source Citations
![RAG Answer with Source Citations](screenshots/rag-answer-citations.png)

<details>
<summary>How to capture these screenshots from the running app</summary>

1. Start both the Django backend (`python manage.py runserver`) and the Vite frontend (`npm run dev`), then open `http://localhost:5173`.
2. Create a `screenshots/` folder in the project root (`mkdir screenshots`).
3. Capture:
   - `screenshots/dashboard.png` — Full dashboard view with an uploaded document and an active Q&A conversation.
   - `screenshots/pdf-upload.png` — Left panel showing a completed PDF upload banner and document metadata card (`Pages` and `Chunks`).
   - `screenshots/rag-answer-citations.png` — Right chat panel showing an answer from `Assistant (qwen3:1.7b)` with an expanded source citation under **Sources**.

</details>

---

## Technology Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Frontend** | React `19`, Vite `6`, Plain CSS, `fetch` API | Responsive SaaS dashboard UI with `/api` dev proxy |
| **Backend** | Python `3.12`, Django `5.2 LTS`, Django REST Framework | REST APIs, validation, orchestration, management commands |
| **Database** | MySQL `8.0+` (`mysqlclient`) | Persistent storage for `Document` and `DocumentChunk` records |
| **PDF Parsing** | PyMuPDF (`pymupdf`) | Fast page-by-page plain text extraction |
| **Embeddings Model** | Ollama — `nomic-embed-text` (`/api/embed`) | Converts chunks and search queries into dense vectors |
| **Vector Search** | FAISS (`faiss-cpu`, `IndexFlatIP`) + NumPy | L2-normalized local cosine-similarity search |
| **LLM Generation** | Ollama — `qwen3:1.7b` (`/api/generate`) | Lightweight local answer generation from retrieved context |

---

## System Architecture

The system cleanly separates **embedding generation** (`nomic-embed-text`) from **answer generation** (`qwen3:1.7b`):

```mermaid
flowchart LR
    UI["React + Vite Frontend"] -->|"/api proxy"| API["Django REST Framework API"]

    subgraph Ingestion["1. Document Ingestion & Indexing"]
        API -->|"PDF Upload"| PDF["PyMuPDF Text Extraction (Page-wise)"]
        PDF --> Chunk["Text Chunking (~800 chars, 120 overlap)"]
        Chunk --> MySQL[("MySQL: Document & DocumentChunk")]
        MySQL -->|"build_vector_index"| EmbedModel["Ollama Embedding Model: nomic-embed-text (/api/embed)"]
        EmbedModel -->|"L2-normalized vectors"| FAISS[("Local FAISS Index + chunk_ids.json")]
    end

    subgraph Query["2. RAG Question Answering"]
        API -->|"User Question"| QueryEmbed["Ollama Embedding Model: nomic-embed-text (/api/embed)"]
        QueryEmbed -->|"Similarity Search (top_k)"| FAISS
        FAISS -->|"Retrieved Chunks + Metadata"| MySQL
        MySQL -->|"Grounded Context + Question"| LLM["Ollama Generation Model: qwen3:1.7b (/api/generate)"]
        LLM -->|"Answer + Source Citations"| API
    end

    API -->|"JSON Response"| UI
```

---

## RAG Workflow

1. **Upload & Extraction**: A user uploads a PDF via `POST /api/documents/upload/`. Django validates the file type (`.pdf` + `%PDF-` header) and size (`<= 10 MB`), then PyMuPDF extracts text per 1-based page number.
2. **Chunking & Storage**: Each page's text is split into overlapping ~800-character chunks (`120`-character overlap, breaking on paragraph/line/word boundaries) and saved atomically in MySQL as `DocumentChunk` rows.
3. **Embedding & Indexing**: Running `python manage.py build_vector_index` batches stored chunks to Ollama's `/api/embed` endpoint (`nomic-embed-text`), L2-normalizes the vectors, and writes `backend/vectorstore/chunks.faiss` and `backend/vectorstore/chunk_ids.json`.
4. **Retrieval**: When a user asks a question via `POST /api/chat/ask/`, the question is embedded using `nomic-embed-text` and matched against FAISS `IndexFlatIP` (optionally filtered to a specific `document_id`).
5. **Grounded Generation**: The top retrieved chunks (with document title, page number, and chunk ID) are injected into a strict system prompt sent to Ollama's `/api/generate` endpoint (`qwen3:1.7b`, non-streaming). The model is instructed to answer **only** from the retrieved context or state that the document does not provide enough information.
6. **Citation Response**: Django returns the generated answer alongside structured `sources` metadata so the React UI can display clickable, expandable citations.

---

## Project Folder Structure

```text
AI-Document-Assistant/
├── .gitignore
├── README.md
├── backend/
│   ├── .env.example
│   ├── manage.py
│   ├── requirements.txt
│   ├── config/
│   │   ├── settings.py                 # Env config, MySQL, DRF, Ollama & vectorstore settings
│   │   ├── urls.py                     # Root API routing (/api/health, /api/documents, /api/chat)
│   │   └── views.py                    # Health-check API view
│   ├── documents/
│   │   ├── admin.py                    # Admin registration for Document & DocumentChunk
│   │   ├── models.py                   # Document & DocumentChunk models
│   │   ├── serializers.py              # Upload, response, and semantic search serializers
│   │   ├── urls.py                     # Document list, upload, and search routes
│   │   ├── validators.py               # 10 MB limit, .pdf extension & %PDF- header check
│   │   ├── views.py                    # DocumentListView, DocumentUploadView, DocumentSearchView
│   │   ├── tests.py                    # Unit & API tests (mocked Ollama)
│   │   ├── management/commands/
│   │   │   └── build_vector_index.py   # CLI command to embed chunks & build FAISS index
│   │   ├── migrations/
│   │   │   ├── 0001_initial.py
│   │   │   └── 0002_documentchunk.py
│   │   └── services/
│   │       ├── pdf_extractor.py        # Page-wise PyMuPDF text extraction
│   │       ├── chunker.py              # Overlapping text chunker & idempotent DB saver
│   │       ├── embeddings.py           # Ollama /api/embed client (nomic-embed-text)
│   │       └── vector_store.py         # FAISS IndexFlatIP builder & similarity search
│   ├── chat/
│   │   ├── serializers.py              # AskQuestion & SourceReference serializers
│   │   ├── urls.py                     # /api/chat/ask/ route
│   │   ├── views.py                    # AskQuestionView
│   │   ├── tests.py                    # Mocked LLM & RAG API tests
│   │   └── services/
│   │       ├── llm.py                  # Ollama /api/generate client (qwen3:1.7b)
│   │       └── rag.py                  # Context formatting & RAG orchestration
│   └── test_files/                     # Sample PDF location (git-ignored)
└── frontend/
    ├── .gitignore
    ├── index.html
    ├── package.json
    ├── vite.config.js                  # Vite dev proxy (/api -> http://127.0.0.1:8000)
    └── src/
        ├── App.jsx                     # Shared document & selection state
        ├── main.jsx
        ├── components/
        │   ├── ChatSection.jsx         # Document selector, question chips, chat UI
        │   ├── Header.jsx              # Dark navy navbar & workspace status indicator
        │   ├── Icons.jsx               # Inline SVG icons
        │   ├── SourceCitations.jsx     # Collapsible source citation cards
        │   └── UploadSection.jsx       # Drag-and-drop upload & document list
        ├── services/
        │   └── api.js                  # Built-in fetch helpers for Django endpoints
        └── styles/
            ├── global.css              # Design tokens & base typography
            └── app.css                 # Responsive SaaS dashboard styling
```

---

## Prerequisites (Windows)

- **Python 3.12+**
- **Node.js 20+ & npm** (tested with Node `v22.14.0`, npm `10.9.2`)
- **MySQL Server 8.0+** (running locally on port `3306`)
- **Ollama** (tested with Ollama `0.40.19`)

---

## Setup & Installation (Windows PowerShell)

### 1. Clone the Repository

```powershell
git clone <your-repo-url>
cd AI-Document-Assistant
```

### 2. MySQL Database Setup

Open your MySQL client (e.g., MySQL Command Line Client or Workbench) and create the database:

```sql
CREATE DATABASE IF NOT EXISTS ai_doc_assistant
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;
```

### 3. Ollama Installation & Model Downloads

Install Ollama from [ollama.com](https://ollama.com/), ensure the Ollama service is running (`http://localhost:11434`), and pull both required local models:

```powershell
ollama pull nomic-embed-text
ollama pull qwen3:1.7b
ollama list
```

### 4. Backend Setup & Environment Configuration

From the project root:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Generate a strong Django secret key:

```powershell
.\.venv\Scripts\python.exe -c "from django.core.management.utils import get_random_secret_key; print(get_random_secret_key())"
```

Edit `backend/.env` and fill in your generated `DJANGO_SECRET_KEY` and MySQL `DB_PASSWORD`:

| Variable | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `DJANGO_SECRET_KEY` | Yes | — | Django cryptographic signing key |
| `DJANGO_DEBUG` | No | `False` | Set `True` for local development |
| `DJANGO_ALLOWED_HOSTS` | No | `localhost,127.0.0.1` | Comma-separated allowed hostnames |
| `DB_NAME` | No | `ai_doc_assistant` | MySQL database name |
| `DB_USER` | No | `root` | MySQL username |
| `DB_PASSWORD` | Yes | `""` | MySQL password |
| `DB_HOST` | No | `localhost` | MySQL host |
| `DB_PORT` | No | `3306` | MySQL port |
| `OLLAMA_BASE_URL` | No | `http://localhost:11434` | Local Ollama server URL |
| `OLLAMA_EMBED_MODEL` | No | `nomic-embed-text` | Embedding model name |
| `OLLAMA_LLM_MODEL` | No | `qwen3:1.7b` | Answer generation model name |
| `VECTORSTORE_DIR` | No | `backend/vectorstore` | Directory for `chunks.faiss` & `chunk_ids.json` |

Run Django migrations, checks, and tests:

```powershell
.\.venv\Scripts\python.exe manage.py migrate
.\.venv\Scripts\python.exe manage.py check
.\.venv\Scripts\python.exe manage.py test -v 2
```

Start the Django development server:

```powershell
.\.venv\Scripts\python.exe manage.py runserver
```

### 5. Frontend Setup & Run

Open a second PowerShell terminal from the project root:

```powershell
cd frontend
npm install
npm run dev
```

Open the local URL shown by Vite (typically `http://localhost:5173`). Vite automatically proxies `/api/*` requests to `http://127.0.0.1:8000`.

---

## How to Upload a PDF and Ask Questions

1. **Upload a PDF**:
   - In the **PDF Document Upload** panel, drag and drop a selectable-text PDF (up to `10 MB`) or click **Select PDF File**.
   - Optionally enter a custom document title, then click **Upload PDF**.
   - The document appears under **Your Documents** with status **`Completed`** along with its **Pages** and **Chunks** counts.
2. **Build the FAISS Vector Index**:
   - After uploading new PDFs, run the indexing command in `backend/`:
     ```powershell
     .\.venv\Scripts\python.exe manage.py build_vector_index
     ```
3. **Ask Questions**:
   - In the **Document Q&A Chat** panel, select a specific document from the dropdown (or choose **All Indexed Documents**).
   - Click a suggested question chip or type your own question and click **Ask**.
   - Review the answer from `Assistant (qwen3:1.7b)` and expand any citation under **Sources** to inspect the exact matching page and text excerpt.

---

## API Endpoint Overview

| Method | Endpoint | Purpose | Request Body / Params |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/health/` | Backend health check | — |
| `GET` | `/api/documents/` | List uploaded documents | — |
| `POST` | `/api/documents/upload/` | Upload PDF, extract text & store chunks | `multipart/form-data`: `file` (`.pdf`, <= 10 MB), optional `title` |
| `POST` | `/api/documents/search/` | Semantic vector search over chunks | JSON: `{"query": "...", "top_k": 5}` |
| `POST` | `/api/chat/ask/` | RAG question answering with citations | JSON: `{"question": "...", "document_id": 1, "top_k": 4}` |

<details>
<summary>Example PowerShell curl.exe commands</summary>

```powershell
# Health check
curl.exe http://127.0.0.1:8000/api/health/

# Upload a PDF
curl.exe -X POST http://127.0.0.1:8000/api/documents/upload/ -F "title=Sample AI Document" -F "file=@backend/test_files/sample_test_document.pdf"

# Semantic search
curl.exe -X POST http://127.0.0.1:8000/api/documents/search/ -H "Content-Type: application/json" -d "{\"query\": \"How does Retrieval-Augmented Generation work?\", \"top_k\": 3}"

# Ask a RAG question
curl.exe -X POST http://127.0.0.1:8000/api/chat/ask/ -H "Content-Type: application/json" -d "{\"question\": \"How does Retrieval-Augmented Generation work?\", \"document_id\": 1, \"top_k\": 4}"
```

</details>

---

## Troubleshooting

- **`OperationalError: (1049, "Unknown database 'ai_doc_assistant'")`**: Create the `ai_doc_assistant` MySQL database first (see MySQL Setup above) and verify `DB_NAME`, `DB_USER`, and `DB_PASSWORD` in `backend/.env`.
- **`Missing required environment variable 'DJANGO_SECRET_KEY'`**: Copy `backend/.env.example` to `backend/.env` and set `DJANGO_SECRET_KEY`.
- **`No vector index found` (HTTP 404 on search/ask)**: Upload at least one selectable-text PDF and run `.\.venv\Scripts\python.exe manage.py build_vector_index` inside `backend/`.
- **`Could not connect to Ollama at http://localhost:11434` (HTTP 503)**: Start the Ollama desktop app or run `ollama serve`, then verify `curl.exe http://localhost:11434/api/tags` responds.
- **`model 'nomic-embed-text' not found` or `model 'qwen3:1.7b' not found`**: Pull the missing model using `ollama pull nomic-embed-text` or `ollama pull qwen3:1.7b`.
- **PDF uploads with `No Text` status**: The uploaded PDF has no selectable text (likely scanned images). PyMuPDF extracts embedded text only; OCR is not included in this version.

---

## Future Improvements

- Automatic background FAISS index updates immediately upon PDF upload (eliminating the manual `build_vector_index` step)
- Streaming token responses from Ollama for faster perceived chat replies
- Persistent multi-turn conversation history stored in MySQL
- OCR fallback (e.g., Tesseract) for scanned image-only PDFs
- User authentication and per-user document workspaces
- Document deletion endpoint with automatic FAISS index synchronization
