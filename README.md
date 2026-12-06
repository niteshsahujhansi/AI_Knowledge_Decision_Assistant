# AI Knowledge & Decision Assistant

A working MVP of a multi-tenant SaaS **AI Knowledge & Decision Assistant** built with **FastAPI**, **SQLAlchemy ORM**, **Qdrant Vector DB**, and **Next.js (TypeScript)**. Organizations can register, upload internal PDFs into isolated tenant storage, generate a secure assistant URL and embeddable widget, and answer visitor questions by combining **generative LLMs (System 2)** with **parallel System 1 decision models** (`Classification`, `Boolean`, `Choice`, `Score`).

---

## 1. Repository Structure

```text
AI_Knowledge_Decision_Assistant/
├── .env.example                     # Root environment template
├── docker-compose.yml               # Local Qdrant vector database container
├── README.md
├── backend/
│   ├── Dockerfile
│   ├── pytest.ini
│   ├── requirements.txt
│   ├── app/
│   │   ├── main.py                  # FastAPI entrypoint, CORS, lifespan, routers
│   │   ├── core/
│   │   │   ├── config.py            # Pydantic Settings (SQLAlchemy, Qdrant, LLM, System 1, limits)
│   │   │   ├── logging_config.py    # Structured text/JSON logging + X-Request-ID context filter
│   │   │   └── security.py          # PBKDF2-HMAC-SHA256, HMAC adm_ sessions, opaque ast_ tokens
│   │   ├── db/
│   │   │   ├── models.py            # SQLAlchemy 2.0 ORM (Organization, Assistant, Document, UsageLog)
│   │   │   ├── session.py           # SQLAlchemy Engine, SessionLocal, get_db
│   │   │   └── qdrant_store.py      # Qdrant Hybrid Store (Dense + Sparse IDF + RRF) filtered by org_id
│   │   ├── schemas/                 # Pydantic request/response contracts
│   │   ├── services/
│   │   │   ├── pdf_processor.py     # PDF validation (%PDF-, 10MB, 20 pages, 10 docs) & page chunking
│   │   │   ├── retrieval.py         # Scalable Qdrant Hybrid Search (Prefetch Dense + Sparse -> RRF) + top-k rerank
│   │   │   ├── llm_provider.py      # System 2 NLU (decompose) & NLG (grounded synthesis)
│   │   │   ├── system1_engine.py    # Parallel System 1 decisions (Classification, Boolean, Choice, Score)
│   │   │   ├── pipeline.py          # End-to-end orchestrator + Application Logic Combiner
│   │   │   └── seed.py              # Sample PDFs & 2-org demo seeder
│   │   └── api/
│   │       ├── deps.py              # Tenant auth dependency
│   │       └── routes/              # auth, documents, assistant, usage, ask, health
│   └── tests/                       # Pytest suite (auth/limits, multi-tenant isolation, AI pipeline)
├── frontend/                        # Next.js App Router (TypeScript)
│   ├── next.config.ts               # Rewrites /api/* -> FastAPI backend
│   ├── public/embed.js              # Embeddable floating chat widget script
│   └── src/
│       ├── app/
│       │   ├── page.tsx             # Organization Portal & Dashboard
│       │   ├── assistant/[token]/   # Visitor Chat UI (?embed=1 supported)
│       │   └── external-demo/       # Simulated external webpage embedding iframe + JS widget
│       ├── components/              # AuthView, DashboardView, ConfirmDialog, VisitorChat
│       └── lib/api.ts               # Typed API client
├── laya_space/                      # Optional free Hugging Face Docker Space for cloud Laya System 1
└── sample_data/
    ├── test_questions.json          # 15 test questions across 2 orgs & all categories
    └── pdfs/                        # 6 multi-page sample PDFs (Horizon University & NovaCloud HR)
```

---

## 2. Setup & Local Run

### Prerequisites
- **Python 3.11+** (verified on Python 3.14)
- **Node.js 20+** and **npm**
- **Docker** *(optional — for running Qdrant server via Docker Compose; if omitted, embedded local Qdrant storage runs automatically)*

### 1. Environment Configuration
```bash
cp .env.example .env
```
- **Qdrant Vector DB**:
  - **Option A (Docker Qdrant Server):** Run `docker compose up -d qdrant` and set `QDRANT_URL=http://localhost:6333` in `.env`.
  - **Option B (Zero-Setup Local Qdrant):** Leave `QDRANT_URL=` empty; `qdrant-client` stores vectors locally under `./data/qdrant`.
- **SQLAlchemy ORM**: Defaults to `DATABASE_URL=sqlite:///./data/app.db` (or set a PostgreSQL URL).
- **LLM & System 1**: Leave API keys empty with `ALLOW_LOCAL_FALLBACK=true` (default) to run immediately with `local_fallback` + calibrated `local_system1`, or configure `OPENAI_API_KEY`, `GEMINI_API_KEY` (`GEMINI_MODEL=gemini-3.5-flash-lite`, `GEMINI_EMBEDDING_MODEL=gemini-embedding-001`), `TYPESAFE_API_KEY`, `LAYA_API_URL` (deployable for free via `laya_space/` on Hugging Face Spaces), or `ENABLE_LAYA_LOCAL=true`. Set `ALLOW_LOCAL_FALLBACK=false` in strict mode to disable all local fallbacks and fail loudly (`502`/`503`) if external keys are missing or unreachable, and use `ENABLE_DECISION_MODEL=true|false` to enable or disable the System 1 decision model independently.

### 2. Start the FastAPI Backend (Terminal 1)
```bash
cd backend
pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
# or run directly: python app/main.py
```

### 3. Start the Next.js Frontend (Terminal 2)
```bash
cd frontend
npm install
npm run dev
```

Open in your browser:
- **Organization Portal & Dashboard:** `http://localhost:3000/`
- **External Embed Demo:** `http://localhost:3000/external-demo`
- **FastAPI OpenAPI Docs:** `http://127.0.0.1:8000/docs`

### 4. Run Automated Tests
```bash
cd backend
pytest -v
```

---

## 3. System Architecture

```mermaid
flowchart LR
    Visitor["Visitor / Next.js Chat / Embedded Widget"] -->|"POST /api/ask (token, question)"| TokenAuth["Server-Side Token Validation (SQLAlchemy)"]
    TokenAuth -->|"Resolves isolated org_id"| Qdrant["Qdrant Hybrid Search (Dense + Sparse IDF Prefetch -> RRF, org_id == X)"]
    Qdrant -->|"Top-k chunks + calibrated grounding"| LLM1["LLM Stage 1: Question Understanding & Decomposition"]
    LLM1 -->|"Extracted facts + typed tasks"| S1Group

    subgraph S1Group["Parallel System 1 Decisions (asyncio.gather)"]
        S1Cls["Classification"]
        S1Bool["Boolean"]
        S1Choice["Choice"]
        S1Score["Score (1-5)"]
    end

    S1Group --> Combiner["Deterministic Application Logic Combiner & Grounding Gate"]
    Combiner -->|"Combined decision state + grounded flag"| LLM2["LLM Stage 2: Grounded Answer Synthesis"]
    LLM2 -->|"Answer + Filename.pdf — Page N + Trace"| Visitor
```

---

## 4. Knowledge Base, Qdrant & SQLAlchemy Design

- **Clean Separation of Storage Responsibilities**:
  - **Relational System of Record (`SQLAlchemy 2.0 ORM`)**: Stores `Organization`, `Assistant`, `Document` metadata, and `UsageLog` with foreign-key cascading deletes and `org_id` indexes. No chunk text is duplicated in SQL and no SQL chunk scans happen during queries.
  - **Dedicated Hybrid Search Engine (`Qdrant`)**: Stores chunks once with named **`dense`** vectors (cosine similarity) and **`sparse`** vectors (`Modifier.IDF` sublinear TF unigrams/bigrams) plus payload metadata (`org_id`, `doc_id`, `filename`, `page_number`, `chunk_index`, `content`). Every search uses Qdrant `Prefetch` + `FusionQuery(fusion=Fusion.RRF)` strictly filtered by `org_id`, scaling in $O(\log N)$ without loading full tenant corpora into Python memory.
- **Mandatory Limits Enforced Server-Side**:
  - Max **10 PDF documents** per organization (`400 Bad Request` on 11th; supports atomic replace or delete + re-upload).
  - Max **20 pages** per PDF.
  - Max **10 MB** per PDF (`413 Content Too Large`).
  - Validates `%PDF-` signature, decrypts or rejects encrypted PDFs, and rejects image-only PDFs lacking extractable text.

---

## 5. AI Architecture: LLM (System 2) + System 1 Decision Models

Rather than sending a monolithic `Question -> LLM -> Answer` prompt:
1. **LLM Stage 1 (`understand_and_decompose`)**: Extracts user facts (`gpa`, `academic_year`, `existing_sports_scholarship`, `tenure_months`, `requested_days`, `amount_usd`, `has_receipt`) and decomposes multi-condition queries into atomic structured tasks.
2. **System 1 Decision Models (`system1_engine.py`)**: Evaluates `Classification`, `Boolean`, `Choice`, and `Score` tasks **in parallel** (`asyncio.gather`), returning typed decisions and calibrated probabilities—supporting **TypeSafe Jev**, **Laya**, and the built-in calibrated **local_system1** engine.
3. **Application Logic Combiner (`pipeline.py`)**: Deterministically checks all `eligibility_gate` and `disqualifier` booleans, aligns the `Choice` outcome, and applies a grounding threshold (`max_retrieval >= 0.24` and `evidence_support >= 1.7`).
4. **LLM Stage 2 (`generate_grounded_answer`)**: Generates prose strictly from retrieved excerpts and combined System 1 results with `Filename.pdf — Page N` references, or states clearly when the knowledge base lacks the answer.

---

## 6. Security & Multi-Tenant Isolation

- **Role-Separated Tokens**: Admin endpoints require HMAC-signed `adm_...` session tokens (or `HttpOnly` cookie). Passing a public visitor `ast_...` token to any admin endpoint fails with `403 Forbidden`.
- **Opaque Assistant Tokens**: Random `ast_...` tokens contain zero credentials, org IDs, or document content, and regeneration immediately revokes previous URLs and embeds.
- **Private PDF Storage**: Uploaded files are saved under `data/uploads/org_{org_id}/` and never exposed via HTTP.
- **Explicit Isolation Tests**: Verified in `backend/tests/test_isolation.py` at both the API and Qdrant filter layers.

---

## 7. Major API Endpoints

| Auth | Method | Endpoint | Description |
| :--- | :--- | :--- | :--- |
| Public | `POST` | `/api/auth/register` | Create organization account + initial assistant token |
| Public | `POST` | `/api/auth/login` | Authenticate organization admin |
| Admin (`adm_`) | `GET` | `/api/documents` | List tenant PDFs and mandatory limits |
| Admin (`adm_`) | `POST` | `/api/documents` | Upload or replace (`replace_doc_id`) a PDF in SQLAlchemy + Qdrant |
| Admin (`adm_`) | `DELETE` | `/api/documents/{doc_id}` | Delete PDF from SQLAlchemy, Qdrant, and disk |
| Admin (`adm_`) | `GET` | `/api/assistant` | Get shareable URL, `<iframe>` embed, and `<script>` widget code |
| Admin (`adm_`) | `POST` | `/api/assistant/regenerate` | Revoke previous token and issue a new `ast_...` token |
| Admin (`adm_`) | `GET` | `/api/usage` | Usage metrics and recent query audit log |
| Public | `GET` | `/api/health` | Dependency readiness (`sqlalchemy`, `qdrant`), active providers, and limits |
| Public (`ast_`) | `GET` | `/api/assistant/public/{token}` | Fetch public assistant title & welcome message |
| Public (`ast_`) | `POST` | `/api/ask` | Submit visitor `{ token, question, history? }` to the AI pipeline |

### Hosted System 1 Option (`laya_space/`)
To run Laya (`convaiinnovations/laya-typed-decisions`) in the cloud on Hugging Face's free **Gradio + ZeroGPU** tier, upload `laya_space/README.md`, `laya_space/requirements.txt`, and `laya_space/app.py` to a HF Space and point `LAYA_API_URL=https://<your-space>.hf.space/v1/decide` in `backend/.env` (see [laya_space/README.md](laya_space/README.md)).

---

## 8. Pre-Seeded Demo Accounts & Test Data

- **Organization A — Horizon University Financial Aid**: `admin@horizon.edu` / `HorizonDemo123!`
  - `Scholarship_Rules.pdf`, `Campus_Housing_Policy.pdf`, `Academic_Appeals_Guide.pdf`
- **Organization B — NovaCloud Systems HR**: `hr@novacloud.io` / `NovaCloudDemo123!`
  - `Employee_Leave_Policy.pdf`, `Expense_Reimbursement_Rules.pdf`, `Remote_Work_Guidelines.pdf`
- **15 Test Questions**: `sample_data/test_questions.json` (verified in `backend/tests/test_pipeline.py`).

---

## 9. Known Limitations & Production Improvements

- **Database Backend**: Default SQLite file storage works locally; switch `DATABASE_URL` to PostgreSQL in production for high-concurrency writes.
- **Qdrant Server**: Use the included `docker-compose.yml` Qdrant service (or Qdrant Cloud) in production instead of local embedded Qdrant.
- **Scanned PDFs**: PDFs without a text layer require adding OCR (e.g., Tesseract or cloud Document AI).
- **Rate Limiting**: Add per-token rate limiting on `POST /api/ask` for public internet deployments.
