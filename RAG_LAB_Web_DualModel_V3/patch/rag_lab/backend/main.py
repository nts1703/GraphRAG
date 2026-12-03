"""Local-only RAG Lab API. Run from project root: python -m uvicorn rag_lab.backend.main:app ..."""
import asyncio
import threading
import csv
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.request import urlopen

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .pipeline import ROOT, engine, METHODS


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    engine.close()


app = FastAPI(title="RAG LAB Experiment API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=4000)
    methods: list[str] = Field(min_length=1, max_length=3)
    model: Literal["qwen2.5:3b", "qwen2.5:7b"] = "qwen2.5:3b"


def _validate(req: AskRequest) -> list[str]:
    if not req.question.strip():
        raise HTTPException(422, "Câu hỏi không được để trống")
    if len(set(req.methods)) != len(req.methods) or any(m not in METHODS for m in req.methods):
        raise HTTPException(422, "Danh sách phương pháp không hợp lệ")
    return list(req.methods)


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/api/health")
def health():
    """Lightweight status only; does not start the 4GB+ model/index."""
    index_dir = ROOT / os.getenv("DATA_INDEX_DIR", "data/indexes") / "naive_faiss"
    index_ready = all((index_dir / name).is_file() for name in (
        "faiss.index", "docstore.json", "index_store.json"
    ))
    try:
        with urlopen(os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434") + "/api/tags", timeout=1.5) as response:
            models = [m.get("name", "") for m in json.load(response).get("models", [])]
        ollama_ready = True
    except Exception:
        models, ollama_ready = [], False
    model = os.getenv("RAG_LLM_MODEL", "qwen2.5:3b")
    return {
        "selectable_models": ["qwen2.5:3b", "qwen2.5:7b"],
        "api": "ok", "index_ready": index_ready, "ollama_ready": ollama_ready,
        "model": model, "model_ready": model in models, "installed_models": models,
        "engine_loaded": engine.graph_module is not None,
    }


@app.get("/api/questions")
def questions():
    """Optional question suggestions; choosing one still triggers real inference."""
    path = ROOT / "data" / "evaluation" / "questions_to_review.csv"
    if not path.is_file():
        return {"questions": []}
    with path.open(encoding="utf-8-sig", newline="") as f:
        items = [
            {"id": r.get("question_id", ""), "question": r.get("question", ""),
             "type": r.get("question_type", "")}
            for r in csv.DictReader(f)
            if r.get("question_id") and r.get("question")
        ]
    return {"questions": items[:200]}


@app.post("/api/ask/stream")
async def ask_stream(req: AskRequest):
    methods = _validate(req)
    question = req.question.strip()
    selected_model = req.model

    async def events():
        yield _sse("started", {"methods": methods, "question": question, "model": selected_model})
        for idx, method in enumerate(methods):
            yield _sse("progress", {
                "method": method, "current": idx + 1,
                "total": len(methods), "message": "Đang chuẩn bị truy xuất...",
            })
            loop = asyncio.get_running_loop()
            event_queue: asyncio.Queue = asyncio.Queue()
            stopped = threading.Event()

            def emit(event, data):
                if not stopped.is_set() and not loop.is_closed():
                    loop.call_soon_threadsafe(event_queue.put_nowait, (event, data))

            def run():
                try:
                    result = engine.query_stream(question, method, emit, stopped, model=selected_model)
                    emit("result", result)
                except Exception as exc:
                    emit("method_error", {
                        "method": method,
                        "error": f"{type(exc).__name__}: {exc}",
                    })
                finally:
                    emit("_end", {})

            thread = threading.Thread(target=run, daemon=True, name=f"rag-stream-{method}")
            thread.start()
            try:
                while True:
                    try:
                        event, data = await asyncio.wait_for(event_queue.get(), timeout=12)
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    if event == "_end":
                        break
                    yield _sse(event, data)
            finally:
                stopped.set()
        yield _sse("finished", {"methods": methods})

    return StreamingResponse(
        events(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"}
    )

# ----------------- Local document ingestion (research index untouched) -----------------
from fastapi import File, UploadFile
from .ingest import manager as ingestion, UPLOADS, SUPPORTED, MAX_FILE_MB
import hashlib
import re
import uuid


@app.get("/api/documents")
def documents():
    """Statistics for the *additional* FAISS+Neo4j corpus."""
    return ingestion.summary()


@app.get("/api/ingest/jobs/{job_id}")
def ingest_job(job_id: str):
    info = ingestion.job_status(job_id)
    if info is None:
        raise HTTPException(404, "Khong tim thay yeu cau nap tai lieu")
    return info


@app.post("/api/ingest/upload")
async def ingest_upload(files: list[UploadFile] = File(...)):
    """Upload any number of supported files, processed one-by-one on the host PC.

    File size is individually capped to avoid unbounded disk/network consumption.
    """
    if not files:
        raise HTTPException(422, "Chon it nhat mot tai lieu")
    batch_id = uuid.uuid4().hex
    folder = UPLOADS / batch_id
    folder.mkdir(parents=True, exist_ok=False)
    prepared = []
    max_bytes = MAX_FILE_MB * 1024 * 1024
    try:
        for i, f in enumerate(files):
            raw_name = (f.filename or "").replace("\\", "/").split("/")[-1].strip()
            if not raw_name or Path(raw_name).suffix.lower() not in SUPPORTED:
                raise HTTPException(415, f"Dinh dang khong ho tro: {raw_name}")
            # Safe path: never interpolate user-supplied names into filesystem path.
            path = folder / f"file_{i:06d}{Path(raw_name).suffix.lower()}"
            size = 0
            h = hashlib.sha256()
            with path.open("wb") as output:
                while True:
                    block = await f.read(1024 * 1024)
                    if not block:
                        break
                    size += len(block)
                    if size > max_bytes:
                        raise HTTPException(413, f"{raw_name} vuot qua {MAX_FILE_MB} MB")
                    h.update(block)
                    output.write(block)
            if size == 0:
                raise HTTPException(422, f"Tai lieu rong: {raw_name}")
            # Sanitize display label without losing Vietnamese letters.
            safe_label = re.sub(r"[\x00-\x1f]", "", raw_name)[:220]
            prepared.append({"name": safe_label, "path": str(path), "sha": h.hexdigest()})
        uid = ingestion.submit(prepared)
        return {"job_id": uid, "queued_files": len(prepared), "message": "Dang nap FAISS va Neo4j"}
    except Exception:
        import shutil
        shutil.rmtree(folder, ignore_errors=True)
        raise
    finally:
        for f in files:
            await f.close()


@app.get("/api/ingest/latest")
def ingest_latest():
    return ingestion.latest_job() or {}
