# app/api.py
from __future__ import annotations
import asyncio, hmac, os, time, traceback
from collections import defaultdict, deque
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

APP_ENV = os.getenv("APP_ENV", "development").strip().lower()
IS_PROD = APP_ENV == "production"
ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "")
MAX_QUESTION_LENGTH = int(os.getenv("MAX_QUESTION_LENGTH", "500"))
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "15"))

from .rag import answer_with_docs_async
from .ingest import run_ingest_async

app = FastAPI(
    title="Company Knowledge Assistant",
    docs_url=None if IS_PROD else "/docs",
    redoc_url=None if IS_PROD else "/redoc",
    openapi_url=None if IS_PROD else "/openapi.json",
)

# Static frontend
static_dir = Path(__file__).with_name("static")
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# Ingestion status
_ingest_lock = asyncio.Lock()
_ingest_task: asyncio.Task | None = None
_ingest_last = {
    "status": "idle",      # idle | running | succeeded | failed
    "started_at": None,
    "finished_at": None,
    "stats": None,         # {"documents":..., "chunks":..., "cache_cleared":...}
    "error": None,
}

# Lightweight in-memory sliding-window rate limiter (used when APP_ENV=production)
_request_log: dict[str, deque[float]] = defaultdict(deque)
_last_cleanup = 0.0

class Ask(BaseModel):
    question: str
    category: str | None = None

def _require_admin(x_admin_key: str | None = Header(default=None, alias="X-Admin-Key")):
    if not IS_PROD:
        return
    if not ADMIN_API_KEY:
        raise HTTPException(status_code=503, detail="Admin API key is not configured")
    if not x_admin_key or not hmac.compare_digest(x_admin_key, ADMIN_API_KEY):
        raise HTTPException(status_code=403, detail="Forbidden")

def _enforce_rate_limit(request: Request):
    global _last_cleanup
    if not IS_PROD or RATE_LIMIT_PER_MINUTE <= 0:
        return
    forwarded = request.headers.get("x-forwarded-for", "")
    client_ip = forwarded.split(",")[0].strip() if forwarded else (request.client.host if request.client else "unknown")
    now = time.monotonic()
    window_start = now - 60.0

    # Periodic cleanup to avoid unbounded dict growth
    if now - _last_cleanup > 300.0:
        stale_ips = [ip for ip, ts in _request_log.items() if not ts or ts[-1] < window_start]
        for ip in stale_ips:
            del _request_log[ip]
        _last_cleanup = now

    hits = _request_log[client_ip]
    while hits and hits[0] < window_start:
        hits.popleft()
    if len(hits) >= RATE_LIMIT_PER_MINUTE:
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Please try again in a minute.")
    hits.append(now)

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.get("/config")
async def client_config():
    return {"env": APP_ENV, "ingest_enabled": not IS_PROD}

@app.get("/")
async def root_page():
    return FileResponse(static_dir / "index.html")

async def _ingest_job(clear_cache: bool | None = None):
    _ingest_last.update({"status": "running", "started_at": time.time(), "finished_at": None, "stats": None, "error": None})
    try:
        stats = await run_ingest_async(clear_cache=clear_cache)

        _ingest_last.update({"status": "succeeded", "finished_at": time.time(), "stats": stats})
    except Exception as e:
        _ingest_last.update({"status": "failed", "finished_at": time.time(), "error": str(e)})

@app.post("/ingest", dependencies=[Depends(_require_admin)])
async def kick_off_ingest(clear_cache: bool | None = None):
    global _ingest_task
    async with _ingest_lock:
        if _ingest_task and not _ingest_task.done():
            return JSONResponse({"ok": False, "message": "Ingestion already running"}, status_code=409)
        _ingest_task = asyncio.create_task(_ingest_job(clear_cache=clear_cache))
    return {"ok": True, "message": "Ingestion started"}

@app.get("/ingest/status", dependencies=[Depends(_require_admin)])
async def ingest_status():
    return {"ok": True, **_ingest_last}

@app.post("/ask")
async def ask(q: Ask, request: Request):
    _enforce_rate_limit(request)
    question = q.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    if len(question) > MAX_QUESTION_LENGTH:
        raise HTTPException(status_code=400, detail=f"Question exceeds maximum length of {MAX_QUESTION_LENGTH} characters")

    start = time.perf_counter()
    try:
        answer, sources, contexts = await answer_with_docs_async(question, q.category)
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"detail": str(e)}, status_code=500)

    elapsed = time.perf_counter() - start
    print(f"⏱️ /ask execution took {elapsed:.2f} seconds")

    return {
        "answer": answer,
        "sources": sources,
        "contexts": contexts
    }