# Company Knowledge Assistant (RAG)

A full-stack **Retrieval-Augmented Generation (RAG)** web application that answers questions grounded in company-style documents (PDF, DOCX, Markdown, and TXT) with source citations, reranking, semantic caching, RAGAS evaluation, and separate **development** and **production** Docker setups controlled by a single `APP_ENV` switch.

> [!IMPORTANT]
> **Demo Data & Privacy Notice**
> All files uploaded inside the `data/` folder are **sample/demo documents only**—not real company, confidential, or personal data. They are included solely to help others understand, test, and run this RAG project. Do **not** upload sensitive, private, or proprietary information to a public deployment without adding proper authentication, encryption, and per-user data isolation.

---

## Features

- **Multi-format document ingestion** (`.pdf`, `.docx`, `.md`, `.txt`) with automatic `category` tagging by subfolder (`announcements`, `faqs`, `guides`, `handbooks`, `policies`).
- **Two-stage retrieve-then-rerank pipeline:**
  1. Vector similarity search via **PostgreSQL + `pgvector`** (HNSW index, cosine distance, 384-dim `all-MiniLM-L6-v2` embeddings).
  2. Reranking via **Cohere (`rerank-multilingual-v3.0`)** to pass only the top 3 most relevant chunks to the LLM.
- **Hallucination reduction:**
  - Strict grounding prompt instructing the model to reply `"I don't know."` when the answer isn't in the context.
  - Effective-date rule to prefer the newest policy when documents overlap.
  - `temperature=0` on **Google Gemini** for deterministic, grounded responses.
  - Returns unique sorted `sources` and raw `contexts` alongside each answer.
- **Semantic LLM caching with Redis Stack:** `RedisSemanticCache` caches LLM prompt/response pairs to cut latency and API cost. Cache clearing is **conditional and targeted** (`RedisSemanticCache.clear()` / `aclear()`), never an unconditional `flushdb()`.
- **Single-codebase Dev/Prod separation (`APP_ENV`):**
  - `development`: Open `/ingest` endpoint, visible **Ingest Data** button, Swagger docs enabled, exposed local ports for pgAdmin and RedisInsight.
  - `production`: Public UI hides ingestion controls, `/ingest` and `/ingest/status` require `X-Admin-Key`, Swagger docs disabled, per-IP rate limiting + question length validation enabled, DB/Redis ports closed, non-root container user, and Caddy reverse proxy on ports `80`/`443`.
- **Offline evaluation:** Includes a **RAGAS** evaluation script (`app/eval_ragas.py`) measuring faithfulness, answer relevancy, context precision, and context recall.

---

## Tech Stack

| Layer | Technology |
|---|---|
| **API & UI** | FastAPI, Uvicorn, static HTML/CSS/JS |
| **Vector Store** | PostgreSQL 17 + `pgvector` (HNSW index) |
| **Embeddings** | HuggingFace `sentence-transformers/all-MiniLM-L6-v2` (384-dim, CPU PyTorch) |
| **Reranker** | Cohere `rerank-multilingual-v3.0` |
| **LLM** | Google Gemini (`gemini-3.5-flash-lite` by default) |
| **Semantic Cache** | Redis Stack (`RedisSemanticCache` + RediSearch) |
| **Orchestration** | LangChain (`langchain-postgres`, `langchain-cohere`, `langchain-redis`, `langchain-google-genai`) |
| **Evaluation** | RAGAS (`seed/qna_test.json`) |
| **Deployment** | Docker Compose (`dev` & `prod`) + Caddy reverse proxy |

---

## Project Structure

```text
company-knowledge-assistant/
├── app/
│   ├── api.py                  # FastAPI server, APP_ENV switch, auth & rate limiting
│   ├── rag.py                  # Retriever, Cohere reranker, Gemini LLM, RedisSemanticCache
│   ├── ingest.py               # Document loading, chunking, HNSW index, conditional cache clear
│   ├── utils.py                # PGEngine, HuggingFace embeddings, AsyncPGVectorStore
│   ├── eval_ragas.py           # Offline RAGAS evaluation pipeline
│   └── static/                 # Frontend UI (index.html, style.css)
├── data/                       # Sample/demo documents only (not real or private data)
│   ├── announcements/          # merger-news-2024.pdf, q1-announcement-2025.pdf
│   ├── faqs/                   # travel-faq.txt, vpn-faq.md
│   ├── guides/                 # email-setup.docx, jira-guide.pdf, vpn-setup.md
│   ├── handbooks/              # employee_handbook_2025.docx
│   └── policies/               # Expense Policy.pdf, PTO Policy.pdf
├── init-db/
│   └── init.sql                # Enables pgvector and creates langchain_pg_embedding table
├── seed/
│   └── qna_test.json           # Sample Q&A dataset for RAGAS evaluation
├── Dockerfile                  # Local development image (--reload)
├── docker-compose.yml          # Local development stack (exposes 5433, 6379, 8001, 8000)
├── Dockerfile.prod             # Production image (non-root, single worker, no --reload)
├── docker-compose.prod.yml     # Production stack (internal DB/Redis + Caddy on 80/443)
├── Caddyfile                   # Reverse proxy with automatic HTTPS when DOMAIN is set
├── .env.prod.example           # Template for production env vars (safe to commit)
├── .gitignore
├── .dockerignore
└── requirements.txt
```

---

## Local Development Setup

### Prerequisites
- Docker Desktop (with Docker Compose)
- A **Google Gemini API key** (`GOOGLE_API_KEY`)
- A **Cohere API key** (`CO_API_KEY`)

### 1. Configure `.env`
Create a `.env` file in the project root (never commit it):

```env
APP_ENV=development
DATABASE_URL=postgresql+asyncpg://postgres:YOUR_DB_PASSWORD@postgres:5432/postgres
REDIS_URL=redis://cka-redis:6379/0
CLEAR_CACHE_ON_INGEST=false

GOOGLE_API_KEY=your-google-api-key
CO_API_KEY=your-cohere-api-key
GEMINI_MODEL=gemini-3.5-flash-lite
HF_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

DATA_DIR=data
RETRIEVAL_K=15
```

> Make sure the password in `DATABASE_URL` matches `POSTGRES_PASSWORD` in `docker-compose.yml`.

### 2. Start the Dev Stack
```bash
docker compose up -d --build
```
*(If you need to reset the database volume so `init-db/init.sql` runs fresh, use `docker compose down -v` first.)*

### 3. Ingest Demo Documents
Open `http://localhost:8000` and click **Ingest Data**, or call:
```bash
curl -X POST http://localhost:8000/ingest
curl http://localhost:8000/ingest/status
```

### Local Service URLs
- **Web App:** `http://localhost:8000`
- **API Docs (dev only):** `http://localhost:8000/docs`
- **RedisInsight:** `http://localhost:8001`
- **PostgreSQL (pgAdmin):** `localhost:5433` (user/db from `docker-compose.yml`)

---

## Production Deployment (AWS EC2)

### Recommended Instance
- **Ubuntu 24.04 LTS**
- **`t3.medium` (4 GB RAM)** recommended (`t3.small` 2 GB RAM minimum; PyTorch + embedding model need headroom)
- **25–30 GB `gp3` storage**
- **Security Group:** allow `22` (My IP only), `80`, and `443`. Keep `5433`, `6379`, `8001`, and `8000` closed.

### 1. Install Docker & Clone
```bash
sudo apt-get update
sudo apt-get install -y docker.io docker-compose-v2 git
sudo usermod -aG docker ubuntu
newgrp docker

git clone https://github.com/YOUR-USERNAME/YOUR-REPO.git
cd YOUR-REPO
```

### 2. Create `.env.prod` (Server Only)
```bash
cp .env.prod.example .env.prod
nano .env.prod
chmod 600 .env.prod
```
Set strong values for `POSTGRES_PASSWORD` (matching `DATABASE_URL`), `ADMIN_API_KEY`, `GOOGLE_API_KEY`, and `CO_API_KEY`.
- Leave `DOMAIN=:80` for HTTP access via EC2 public IP.
- Set `DOMAIN=yourdomain.com` (with a DNS `A` record pointing to the EC2 IP) for automatic HTTPS via Caddy.

### 3. Start Production Stack
```bash
docker compose --env-file .env.prod -f docker-compose.prod.yml up -d --build
docker compose --env-file .env.prod -f docker-compose.prod.yml ps
```

### 4. Ingest Data Once (Admin Only)
Run from SSH (preferred before HTTPS is enabled, so `X-Admin-Key` never crosses plaintext HTTP):
```bash
# Standard ingest (keeps existing semantic cache intact)
curl -X POST http://localhost/ingest \
  -H "X-Admin-Key: YOUR_ADMIN_API_KEY"

# Ingest and explicitly clear only RedisSemanticCache entries
curl -X POST "http://localhost/ingest?clear_cache=true" \
  -H "X-Admin-Key: YOUR_ADMIN_API_KEY"

# Check status
curl http://localhost/ingest/status \
  -H "X-Admin-Key: YOUR_ADMIN_API_KEY"
```

Public visitors can now open your URL and ask questions without needing to ingest data themselves.

---

## API Endpoints

| Endpoint | Method | Dev (`APP_ENV=development`) | Prod (`APP_ENV=production`) |
|---|---|---|---|
| `/` | `GET` | Web UI (Ingest visible) | Web UI (Ingest hidden) |
| `/health` | `GET` | Public | Public |
| `/config` | `GET` | Public | Public |
| `/ask` | `POST` | Open | Rate-limited + length-capped |
| `/ingest` | `POST` | Open | Requires `X-Admin-Key` header |
| `/ingest/status` | `GET` | Open | Requires `X-Admin-Key` header |
| `/docs` | `GET` | Enabled | Disabled |

Optional query parameter on `POST /ingest`:
- `?clear_cache=true` — clears only LangChain's `RedisSemanticCache` entries after a successful non-empty ingest (preserves the RediSearch index schema and never runs `flushdb()`).

---

## Running RAGAS Evaluation

With the app running locally on `http://localhost:8000` and demo documents ingested:
```bash
cd app
python eval_ragas.py
```
This evaluates answers against `seed/qna_test.json` and prints scores for `faithfulness`, `answer_relevancy`, `context_precision`, and `context_recall`.

---

## Privacy & Security Notes

- **Demo data only:** Everything inside `data/` and `seed/` is fictional/sample content provided strictly for learning and demonstration purposes—it does not represent any real organization's private policy or personal records.
- **Keep secrets out of Git:** `.gitignore` and `.dockerignore` exclude `.env` and `.env.prod`. Only `.env.prod.example` (placeholders) is intended for Git.
- **Public deployments:** Enable HTTPS (`DOMAIN` in `.env.prod`), set API quota/budget limits on Google AI, Cohere, and AWS, and avoid sending `X-Admin-Key` over unencrypted HTTP.
- **Multi-user / private data:** If you adapt this project for users to upload their own private files, add authentication, per-user `user_id` filtering in `pgvector`, per-user/scoped caching, and replace `TRUNCATE TABLE` in `app/ingest.py` with per-user document deletion.

