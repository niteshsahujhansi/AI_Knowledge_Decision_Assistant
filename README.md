# AI Knowledge & Decision Assistant

A working MVP of a multi-tenant SaaS **AI Knowledge & Decision Assistant** built with **FastAPI**, **SQLAlchemy ORM**, **Qdrant Vector DB**, and **Next.js (TypeScript)**. Organizations can register, upload internal PDFs into isolated tenant storage, generate a secure assistant URL and embeddable widget, and answer visitor questions by combining **generative LLMs (System 2)** with **parallel System 1 decision models** (`Classification`, `Boolean`, `Choice`, `Score`).

---

## 1. Repository Structure

```text
AI_Knowledge_Decision_Assistant/
├── README.md
├── backend/
│   ├── .env.example                 # Backend environment template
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
│   │   │   ├── retrieval.py         # Scalable Qdrant Hybrid Search (Prefetch Dense + Sparse -> RRF) + rerank
│   │   │   ├── llm_provider.py      # System 2 NLU (contextualize/decompose) & NLG (grounded synthesis)
│   │   │   ├── system1_engine.py    # Parallel System 1 decisions (Classification, Boolean, Choice, Score)
│   │   │   ├── pipeline.py          # End-to-end orchestrator + Application Logic Combiner
│   │   │   └── seed.py              # Sample PDFs & 2-org demo seeder
│   │   └── api/
│   │       ├── deps.py              # Tenant auth dependency
│   │       └── routes/              # auth, documents, assistant, usage, ask, health
│   └── tests/                       # Pytest suite (auth/limits, multi-tenant isolation, AI pipeline)
├── frontend/                        # Next.js App Router (TypeScript)
│   ├── .env.local.example           # Frontend BACKEND_URL template
│   ├── next.config.ts               # Rewrites /api/* -> FastAPI backend
│   ├── public/embed.js              # Embeddable floating chat widget script
│   └── src/
│       ├── app/
│       │   ├── page.tsx             # Organization Portal & Dashboard
│       │   ├── assistant/[token]/   # Visitor Chat UI (?embed=1 supported)
│       │   └── external-demo/       # Simulated external webpage embedding iframe + JS widget
│       ├── components/              # AuthView, DashboardView, ConfirmDialog, MarkdownText, VisitorChat
│       └── lib/api.ts               # Typed API client
├── laya_space/                      # Optional free Hugging Face Gradio + ZeroGPU Space for cloud Laya System 1
└── sample_data/
    ├── test_questions.json          # 15 test questions across 2 orgs & all categories
    └── pdfs/                        # 6 multi-page sample PDFs (Nalanda CBSE & Vidya Mandir ICSE)
```

---

## 2. Setup & Local Run

### Prerequisites
- **Python 3.11+** (verified on Python 3.14)
- **Node.js 20+** and **npm**

### 1. Environment Configuration
```bash
cp backend/.env.example backend/.env
# Optional if FastAPI runs on a custom host/port:
cp frontend/.env.local.example frontend/.env.local
```

Key environment variables ([backend/.env.example](backend/.env.example) and [frontend/.env.local.example](frontend/.env.local.example)):

| Variable | Default / Options | Purpose |
| :--- | :--- | :--- |
| `APP_SECRET_KEY` | Dev secret (change in prod) | Signs HMAC-SHA256 `adm_` admin session tokens |
| `DATABASE_URL` | `sqlite:///./data/app.db` | SQLAlchemy relational DB (supports PostgreSQL URLs) |
| `QDRANT_URL` / `QDRANT_PATH` | Empty / `./data/qdrant` | Set `QDRANT_URL` for a remote/managed Qdrant server (e.g., Qdrant Cloud), or leave blank for zero-setup embedded Qdrant |
| `LLM_PROVIDER` | `auto` (`openai` \| `gemini` \| `openai_compatible` \| `local_fallback`) | System 2 LLM backend for Stage 1 decomposition, embeddings, and Stage 2 synthesis |
| `GEMINI_API_KEY` / `OPENAI_API_KEY` | Blank | API credentials when using external LLM/embedding providers |
| `SYSTEM1_PROVIDER` | `auto` (`typesafe_jev` \| `laya_cloud` \| `laya` \| `local_system1`) | Parallel System 1 decision engine (`Classification`, `Boolean`, `Choice`, `Score`) |
| `LAYA_API_URL` / `TYPESAFE_API_KEY` | Blank | Hosted Laya HF Space endpoint (`/v1/decide`) or TypeSafe Jev API key |
| `MAX_DOCS_PER_ORG` / `MAX_PAGES_PER_PDF` / `MAX_PDF_SIZE_MB` | `10` / `20` / `10` | Server-side Knowledge Base validation limits |
| `AUTO_SEED_DEMO` | `true` | Seeds Nalanda CBSE & Vidya Mandir ICSE demo orgs if DB is empty |
| `LOG_LEVEL` / `LOG_FORMAT` | `INFO` / `text` (`text` \| `json`) | Structured request-ID correlated console logs |
| `BACKEND_URL` *(frontend)* | `http://127.0.0.1:8000` | Target FastAPI origin for Next.js `/api/*` rewrites |

- Leave `LLM_PROVIDER=auto` / `SYSTEM1_PROVIDER=auto` with blank API keys (or set `LLM_PROVIDER=local_fallback` and `SYSTEM1_PROVIDER=local_system1` independently) to run locally without external keys. Set explicit providers (`gemini`, `openai`, `openai_compatible`, `laya_cloud`, `typesafe_jev`, `laya`) to enforce those backends strictly without silent local fallback (`502`/`503` on missing keys or upstream errors).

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
    subgraph Phase1["Phase 1: Ingestion & Indexing"]
        direction LR
        U1["Admin Uploads PDF File (POST /api/documents)"]
        A1["Admin Auth & Resolve org_id (HMAC adm_ Token)"]
        V1["Mandatory Validation (Max 10 MB, 20 Pages, 10 PDFs/org, %PDF-)"]
        C1["Divide File into Page-Aware Chunks"]
        M1["Attach Metadata (org_id, doc_id, filename, page_number, chunk_index)"]
        E1["Convert Chunks into Dense + Sparse IDF Vectors"]
        I1["Indexing: Store Vector Chunks + Metadata in Qdrant (+ SQLAlchemy Doc Record)"]

        U1 --> A1 --> V1 --> C1 --> M1 --> E1 --> I1
    end

    subgraph Phase2["Phase 2: Retrieval, System 1 & Answer Pipeline"]
        direction LR
        U2["Visitor Asks Query (POST /api/ask)"]
        A2["Assistant Token Auth & Resolve org_id (Opaque ast_ Token)"]
        V2["Input Validation (Non-Empty Query, Token Check)"]
        R2["Query Rewrite & Contextualization (Follow-ups + Sub-Query Splitting)"]
        E2["Convert Query into Dense + Sparse IDF Vectors"]
        H2["Hybrid Search (Keyword Sparse + Dense Vector) + RRF (Reciprocal Rank Fusion) for org_id"]
        L1["LLM Stage 1: Divide Query into Atomic Decision Tasks + Extract User Facts"]

        subgraph S1["System 1 Decision Models (Parallel - asyncio.gather)"]
            direction TB
            S1Cls["Classification"]
            S1Bool["Boolean"]
            S1Choice["Choice"]
            S1Score["Score (1-5)"]
        end

        CB["Application Logic Combiner (Combine System 1 Gates + Grounding Thresholds)"]
        L2["LLM Stage 2: Final Grounded Answer Generation (+ Page Citations)"]
        LG["Audit Logging (SQLAlchemy UsageLog)"]
        OUT["Send Answer + Document References + Decision Trace"]

        U2 --> A2 --> V2 --> R2 --> E2 --> H2 --> L1
        L1 --> S1Cls
        L1 --> S1Bool
        L1 --> S1Choice
        L1 --> S1Score
        S1Cls --> CB
        S1Bool --> CB
        S1Choice --> CB
        S1Score --> CB
        CB --> L2 --> LG --> OUT
    end

    I1 -.->|"Tenant-Isolated Knowledge Base (org_id == X)"| H2
```

---

## 4. Knowledge Base, Qdrant & SQLAlchemy Design

- **Clean Separation of Storage Responsibilities**:
  - **Relational System of Record (`SQLAlchemy 2.0 ORM`)**: Stores `Organization`, `Assistant`, `Document` metadata, and `UsageLog` with foreign-key cascading deletes and `org_id` indexes. No chunk text is duplicated in SQL and no SQL chunk scans happen during queries.
  - **PDF Extraction & Page-Aware Chunking (`pdf_processor.py`)**: Extracts text page-by-page using `pypdf` and splits into overlapping chunks (`chunk_size_chars=900`, `chunk_overlap_chars=150`) while retaining exact `filename` and `page_number` metadata for `Filename.pdf — Page N` references.
  - **Dedicated Hybrid Search & Reranking (`Qdrant` + `retrieval.py`)**: Stores chunks once with named **`dense`** vectors (Gemini/OpenAI embeddings or 384-dim feature hashing) and **`sparse`** vectors (sublinear TF unigrams/bigrams with lightweight stemming and `Modifier.IDF`) plus payload metadata (`org_id`, `doc_id`, `filename`, `page_number`, `chunk_index`, `content`). Queries run Qdrant `Prefetch` + `FusionQuery(fusion=Fusion.RRF)` strictly filtered by `org_id` in $O(\log N)$, then rerank the top-k slice using blended lexical TF-IDF/typo-resilient coverage (`0.50`), dense cosine (`0.38`), and RRF agreement (`0.12`), followed by document/page citation deduplication (`_dedupe_citations`).
- **Mandatory Limits Enforced Server-Side**:
  - Max **10 PDF documents** per organization (`400 Bad Request` on 11th; supports atomic replace via `replace_doc_id` or delete + re-upload).
  - Max **20 pages** per PDF (`400 Bad Request`).
  - Max **10 MB** per PDF (`413 Content Too Large`).
  - Validates `%PDF-` signature, decrypts or rejects password-encrypted PDFs, and rejects image-only PDFs lacking extractable text (`400`/`422`).

---

## 5. AI Architecture: LLM (System 2) + System 1 Decision Models

Rather than sending a monolithic `Question -> LLM -> Answer` prompt:
1. **Query Contextualization & Splitting (`contextualize_and_split_query`)**: Resolves multi-turn follow-ups (inheriting prior facts while overriding changed constraints) and splits compound questions into focused sub-queries without bleeding unrelated prior topics.
2. **LLM Stage 1 (`understand_and_decompose`)**: Extracts typed canonical facts (`board_percentage`, `attendance_percentage`, `amount_inr`, `existing_sports_scholarship`, `tenure_months`, `requested_days`, `has_receipt`, `in_probation`, `employment_type`, `gpa`, `academic_year`, `amount_usd`) and decomposes multi-condition queries into atomic structured decision tasks.
3. **Parallel System 1 Decision Models (`system1_engine.py`)**: Evaluates `Classification`, `Boolean`, `Choice`, and `Score` tasks **concurrently** (`asyncio.gather` or batched via `laya_cloud`), returning typed decisions and calibrated confidence/probabilities—supporting **TypeSafe Jev**, **Laya** (`laya_cloud` / local), and the built-in calibrated **local_system1** rule/scoring engine.
4. **Application Logic Combiner (`pipeline.py`)**: Deterministically checks all `eligibility_gate` and `disqualifier` booleans (flagging low-confidence gates `< 0.60` for verification instead of misreporting eligibility), aligns the `Choice` outcome, and applies calibrated grounding thresholds (`combined >= 0.24` hybrid / `0.32` dense semantic, and `evidence_support >= 1.7`).
5. **LLM Stage 2 (`generate_grounded_answer`)**: Synthesizes natural-language prose strictly from retrieved excerpts and combined System 1 results with `Filename.pdf — Page N` citations, or refuses cleanly when relevant evidence is absent.
- **Design Rationale**: LLMs excel at unstructured language understanding, follow-up resolution, and clear explanation, whereas System 1 models provide fast, parallel, structured classification/boolean/choice/score signals and application code guarantees deterministic policy gate combination and tenant grounding without hallucination.

---

## 6. Security & Multi-Tenant Isolation

- **Password & Session Authentication**: Organization passwords use salted **PBKDF2-HMAC-SHA256** (`120,000` iterations, constant-time `hmac.compare_digest`). Admin logins issue 7-day **HMAC-SHA256** signed `adm_...` tokens (sent via `Authorization: Bearer` header or `HttpOnly` cookie).
- **Role-Separated Tokens**: Admin endpoints verify `adm_` tokens; presenting a public visitor `ast_...` token to any admin endpoint is explicitly rejected with `403 Forbidden`.
- **Opaque Assistant Tokens**: Random 24-byte URL-safe `ast_...` tokens carry zero credentials, org IDs, or document contents, and `POST /api/assistant/regenerate` immediately invalidates previous URLs and embeds.
- **Private Document Access Control & Isolation**: Uploaded PDFs are saved privately under `data/uploads/org_{org_id}/` (never served over HTTP), and every Qdrant hybrid search strictly enforces `Filter(must=[FieldCondition(key="org_id", match=MatchValue(value=org_id))])`.
- **Explicit Isolation Tests**: Verified end-to-end across API boundaries and Qdrant filters in `backend/tests/test_isolation.py`.

---

## 7. Major API Endpoints

| Auth | Method | Endpoint | Description |
| :--- | :--- | :--- | :--- |
| Public | `POST` | `/api/auth/register` | Create organization account + initial assistant token |
| Public | `POST` | `/api/auth/login` | Authenticate organization admin |
| Public | `POST` | `/api/auth/logout` | Clear admin `HttpOnly` session cookie |
| Admin (`adm_`) | `GET` | `/api/auth/me` | Return current authenticated organization profile |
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

- **Organization A — Nalanda Public School (CBSE)**: `admin@nalandapublic.edu.in` / `NalandaDemo123!`
  - `Admission_and_Scholarship_Rules.pdf`, `School_Timings_and_Transport_Rules.pdf`, `CBSE_Exam_and_Reevaluation_Guide.pdf`
- **Organization B — Vidya Mandir International School (ICSE)**: `office@vidyamandir.edu.in` / `VidyaDemo123!`
  - `Staff_and_Student_Leave_Policy.pdf`, `Excursion_and_Expense_Rules.pdf`, `Olympiad_and_Club_Guidelines.pdf`
- **15 Test Questions**: `sample_data/test_questions.json` (verified in `backend/tests/test_pipeline.py`).

---

## 9. Known Limitations & Production Improvements

- **Database Backend**: Default SQLite file storage works locally; switch `DATABASE_URL` to PostgreSQL in production for high-concurrency writes.
- **Qdrant Server**: Point `QDRANT_URL` (and `QDRANT_API_KEY`) to a hosted Qdrant Cloud cluster or external Qdrant server in production instead of local embedded Qdrant.
- **Scanned PDFs**: PDFs without a text layer require adding OCR (e.g., Tesseract or cloud Document AI).
- **Rate Limiting**: Add per-token rate limiting on `POST /api/ask` for public internet deployments.
