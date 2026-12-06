"""HTTP API + the built web UI, one process, one port.

    GET  /api/health            dependencies, index size, models
    GET  /api/sources           the knowledge sources with chunk counts
    GET  /api/modes             task modes and example questions
    POST /api/chat              streamed answer (Server-Sent Events)
    POST /api/answer            non-streaming answer (fallback)
    POST /api/search            retrieval only, with the full trace
    GET  /api/chunk/{id}        one chunk, for the source viewer
    POST /api/ingest            start (re)indexing in the background (local only)
    GET  /api/ingest/status     progress of the current run
    POST /api/jira/sync         pull tickets by JQL, then ingest them (local only)

The heavy parsing stack (tree-sitter, pypdf, openpyxl) is imported lazily so the
same module can run as a Vercel Function, where only the query path matters.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import __version__, llm, rerank, store
from .answer import MODES, answer as answer_sync, answer_stream
from .config import ROOT, is_vercel, settings, sources
from .manifest import load_manifest, source_counts
from .retrieve import retrieve

app = FastAPI(title="QA Copilot", version=__version__)
UI_DIST = ROOT / "ui" / "dist"

_job = {"running": False, "stage": "idle", "done": 0, "total": 0, "started": None, "finished": None, "report": None, "error": None}


@app.on_event("startup")
def _startup() -> None:
    if not is_vercel():  # the index is created by local ingestion; don't pay for it on a cold start
        try:
            store.create_collection(recreate=False)
        except Exception as e:
            print(f"[startup] pinecone not ready: {e}")
    if not is_vercel() and settings().rerank_provider == "local":
        threading.Thread(target=rerank.load, daemon=True).start()  # first query should not pay the model load


@app.get("/api/health")
def health() -> dict:
    """The four connections the UI shows, plus the index size.

    Deliberately free of vendor and model names: which service sits behind each
    connection is an implementation detail the user does not need to read.
    """
    s = settings()
    points, vector_ok = 0, False
    try:
        points = store.count()
        vector_ok = True
    except Exception:
        pass
    embed_ok = bool(s.embed_key) or s.embed_provider == "ollama"
    rerank_on = bool(rerank.status().get("enabled"))
    m = load_manifest()
    return {
        "version": __version__,
        "points": points,
        "connections": {
            "vector_db": {"ok": vector_ok, "detail": f"{points:,} chunks" if vector_ok else "unreachable"},
            "embeddings": {"ok": embed_ok, "detail": "text to vectors"},
            "reranker": {"ok": rerank_on, "detail": "best evidence first" if rerank_on else "off"},
            "llm": {"ok": llm.configured(), "detail": "writes the answer"},
        },
        # ingestion only runs where the corpus lives; the hosted app is read-only
        "ingest_enabled": not is_vercel(),
        "jira_configured": s.jira_configured,
        "indexed_at": m.get("updated_at"),
    }


@app.get("/api/sources")
def list_sources() -> list[dict]:
    counts = source_counts()
    if not counts:
        # The ingest manifest only exists where ingestion ran. On the read-only
        # deployment, ask the index instead so the counts are still real.
        try:
            counts = {sid: {"chunks": n} for sid, n in store.counts_by_source().items()}
        except Exception:
            counts = {}
    try:
        from .chunkers import iter_files  # local-only dependency
    except Exception:
        iter_files = None
    out = []
    for src in sources():
        files_on_disk = 0
        if src.phase == 1 and src.provider == "local" and iter_files is not None:
            try:
                files_on_disk = sum(1 for _ in iter_files(src))
            except Exception:
                files_on_disk = 0
        c = counts.get(src.id, {})
        out.append(
            {
                "id": src.id,
                "label": src.label,
                "kind": src.kind,
                "path": src.rel_path,
                "description": src.description,
                "phase": src.phase,
                "files_on_disk": files_on_disk,
                # the ingest manifest only exists where ingestion ran; on the hosted
                # app it is absent, so report unknown (null) rather than a fake zero
                "files_indexed": c.get("files") if c else None,
                "chunks": c.get("chunks") if c else None,
                "indexed_at": c.get("indexed_at"),
            }
        )
    return out


@app.get("/api/modes")
def list_modes() -> list[dict]:
    return [asdict(m) for m in MODES.values()]


class ChatReq(BaseModel):
    question: str
    mode: str = "ask"
    sources: list[str] | None = None
    history: list[dict] | None = None


def _require_llm() -> None:
    if not llm.configured():
        provider = settings().llm_provider
        key = "CMD_API_KEY" if provider == "commandcode" else f"{provider.upper()}_API_KEY"
        raise HTTPException(503, f"The answer LLM is not configured. Set {key} (LLM_PROVIDER={provider}) in the environment.")


@app.post("/api/chat")
def chat(req: ChatReq):
    if not req.question.strip():
        raise HTTPException(400, "Empty question.")
    _require_llm()

    def events():
        try:
            for evt in answer_stream(req.question.strip()[:2000], req.mode, req.sources or None, (req.history or [])[-6:]):
                yield f"data: {json.dumps(evt, default=str)}\n\n"
        except Exception as e:  # surface the failure in the stream, the UI shows it
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/answer")
def answer_once(req: ChatReq) -> dict:
    """Non-streaming answer, for clients/platforms where SSE is buffered."""
    if not req.question.strip():
        raise HTTPException(400, "Empty question.")
    _require_llm()
    return answer_sync(req.question.strip()[:2000], req.mode, req.sources or None, (req.history or [])[-6:])


class SearchReq(BaseModel):
    question: str
    sources: list[str] | None = None
    k: int | None = None


@app.post("/api/search")
def search(req: SearchReq) -> dict:
    return retrieve(req.question, source_ids=req.sources or None, k=req.k).public()


@app.get("/api/chunk/{point_id}")
def chunk(point_id: str) -> dict:
    p = store.get(point_id)
    if not p:
        raise HTTPException(404, "Chunk not found.")
    return p


class IngestReq(BaseModel):
    sources: list[str] | None = None
    full: bool = False


def _run_ingest(source_ids, full) -> None:
    from .ingest import ingest

    def progress(stage, done, total):
        _job.update(stage=stage, done=done, total=total)

    try:
        _job["report"] = ingest(source_ids, full, progress)
    except Exception as e:
        _job["error"] = str(e)
    finally:
        _job.update(running=False, finished=time.time())


def _require_local(msg: str) -> None:
    if is_vercel():
        raise HTTPException(501, msg)


@app.post("/api/ingest")
def start_ingest(req: IngestReq) -> dict:
    _require_local("Ingestion runs locally: run `python -m qabuddy ingest`. The hosted app reads the shared Pinecone index.")
    if _job["running"]:
        raise HTTPException(409, "An ingestion is already running.")
    _job.update(running=True, stage="starting", done=0, total=0, started=time.time(), finished=None, report=None, error=None)
    threading.Thread(target=_run_ingest, args=(req.sources, req.full), daemon=True).start()
    return {"started": True}


@app.get("/api/ingest/status")
def ingest_status() -> dict:
    return _job


class JiraReq(BaseModel):
    jql: str | None = None


@app.post("/api/jira/sync")
def jira_sync(req: JiraReq) -> dict:
    _require_local("Jira sync runs locally: run `python -m qabuddy sync-jira`.")
    from .jira_sync import sync

    try:
        out = sync(req.jql)
    except RuntimeError as e:
        raise HTTPException(400, str(e))
    if not _job["running"]:
        _job.update(running=True, stage="starting", done=0, total=0, started=time.time(), finished=None, report=None, error=None)
        threading.Thread(target=_run_ingest, args=([s.id for s in sources() if s.provider == "jira"], False), daemon=True).start()
    return out


# ---- web UI (built by `npm run build` in ui/) ----
if (UI_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=UI_DIST / "assets"), name="assets")


@app.get("/{path:path}", include_in_schema=False)
def spa(path: str):
    target = UI_DIST / path
    if path and target.is_file() and UI_DIST in target.resolve().parents:
        return FileResponse(target)
    index = UI_DIST / "index.html"
    if index.exists():
        return FileResponse(index)
    return JSONResponse({"message": "QA Copilot API is running. Build the UI with `cd ui && npm run build`."})
