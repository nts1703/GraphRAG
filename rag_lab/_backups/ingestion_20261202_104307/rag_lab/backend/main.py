"""Local-only RAG Lab API. Run from project root: python -m uvicorn rag_lab.backend.main:app ..."""
import asyncio
import csv
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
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

    async def events():
        yield _sse("started", {"methods": methods, "question": question})
        for idx, method in enumerate(methods):
            yield _sse("progress", {"method": method, "current": idx + 1,
                                    "total": len(methods), "message": "Đang truy xuất và sinh câu trả lời..."})
            try:
                result = await asyncio.to_thread(engine.query, question, method)
                yield _sse("result", result)
            except Exception as exc:
                # Never transform failure into a fabricated answer.
                yield _sse("method_error", {
                    "method": method,
                    "error": f"{type(exc).__name__}: {exc}",
                })
        yield _sse("finished", {"methods": methods})

    return StreamingResponse(
        events(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"}
    )
