from __future__ import annotations
import os, glob, uuid, asyncio, traceback
from typing import Iterable, List, Dict, Any
from pathlib import Path

from langchain_classic.docstore.document import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import UnstructuredMarkdownLoader, PyMuPDFLoader, UnstructuredWordDocumentLoader,TextLoader

from .utils import get_vector_store
from langchain_postgres.v2.indexes import HNSWIndex, DistanceStrategy
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine


DATA_DIR = os.getenv("DATA_DIR", "data")

def _load_docs(base: str = DATA_DIR) -> List[Document]:
    docs: List[Document] = []

    # recurse through all files under base
    for path in glob.glob(os.path.join(base, "**", "*"), recursive=True):
        if os.path.isdir(path) or os.path.basename(path).startswith("."):
            continue
        ext = os.path.splitext(path)[1].lower()

        relative_path = os.path.relpath(path,base)
        category = relative_path.split(os.sep)[0] if os.sep in relative_path else "general"

        try:
            loaded_docs = []
            if ext == ".md":
                for d in UnstructuredMarkdownLoader(path).load():
                    loaded_docs.append(d)
            elif ext == ".pdf":
                for d in PyMuPDFLoader(path).load():
                    loaded_docs.append(d)
            elif ext == ".docx":
                for d in UnstructuredWordDocumentLoader(path).load():
                    loaded_docs.append(d)
            elif ext == ".txt":
                for d in TextLoader(path).load():
                    loaded_docs.append(d)
            
            for d in loaded_docs:
                d.metadata["category"] = category
                docs.append(d)
        except Exception:
            print(f"INGEST ERROR: failed to load {path}")
            traceback.print_exc()

    return docs
        

def _chunk(docs: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 900,
        chunk_overlap = 120
    )
    try:
        return splitter.split_documents(docs)
    except Exception:
        print(f"INGEST ERROR: chunking failed")
        traceback.print_exc()
        raise


async def _create_index(store):
    index = HNSWIndex(
        name="hnsw_idx",
        distance_strategy=DistanceStrategy.COSINE_DISTANCE,
        m=16,
        ef_construction=64
    )
    try:
        await store.aapply_vector_index(index, concurrently=True)
        print("Index Created Successfully")
    except Exception as e:
        if "already exists" in str(e).lower():
            print("Index hnsw_idx already exists, skipping creation")
        else:
            raise


async def _clear_table():
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        return
    engine = create_async_engine(db_url)
    try:
        async with engine.begin() as conn:
            await conn.execute(text("TRUNCATE TABLE langchain_pg_embedding"))
    finally:
        await engine.dispose()


async def _clear_llm_cache() -> bool:
    """Clear only LangChain RedisSemanticCache entries (never calls flushdb)."""
    try:
        from langchain_core.globals import get_llm_cache
        from langchain_redis import RedisSemanticCache

        cache = get_llm_cache()
        if not isinstance(cache, RedisSemanticCache):
            print("INGEST: No RedisSemanticCache configured, skipping cache clear")
            return False
        if hasattr(cache, "aclear"):
            await cache.aclear()
        else:
            await asyncio.to_thread(cache.clear)
        print("INGEST: Cleared RedisSemanticCache entries")
        return True
    except Exception as e:
        print(f"INGEST WARNING: failed to clear RedisSemanticCache: {e}")
        return False


async def run_ingest_async(clear_cache: bool | None = None) -> dict:
    docs = _load_docs()
    chunks = _chunk(docs)
    await _clear_table()
    store = await get_vector_store()
    await store.aadd_documents(chunks)
    print(f"INGEST: {len(docs)} docs, {len(chunks)} chunks")
    await _create_index(store)

    should_clear = (
        clear_cache
        if clear_cache is not None
        else os.getenv("CLEAR_CACHE_ON_INGEST", "false").strip().lower() == "true"
    )
    cache_cleared = False
    if should_clear and docs and chunks:
        cache_cleared = await _clear_llm_cache()
    elif should_clear:
        print("INGEST: No docs/chunks ingested, skipping cache clear")

    return {"documents": len(docs), "chunks": len(chunks), "cache_cleared": cache_cleared}

