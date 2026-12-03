"""Adapter for the *real* benchmark retrieval and LLM pipeline.

Reuses the user's existing query_engine_graph.py, FAISS files and Neo4j.
Does not use saved RAGAS scores or fabricate answers.
"""
import importlib.util
import os
import threading
from pathlib import Path
from typing import Any

from . import benchmark_core
from .streaming import answer_stream
from .model_selection import choose_model, generate_once

METHODS = ("naive", "hyde", "graphrag")
ROOT = Path(os.getenv("RAG_PROJECT_ROOT", str(Path(__file__).resolve().parents[2]))).resolve()


def _find_graph_file() -> Path:
    selected = os.getenv("RAG_GRAPH_FILE", "").strip()
    if selected:
        p = Path(selected)
        if not p.is_absolute():
            p = ROOT / p
        if not p.is_file():
            raise FileNotFoundError(f"RAG_GRAPH_FILE không tồn tại: {p}")
        return p
    found = []
    direct = ROOT / "query_engine_graph.py"
    if direct.is_file():
        found.append(direct)
    src = ROOT / "src"
    if src.exists():
        found.extend(p for p in src.rglob("query_engine_graph.py") if p.is_file())
    if not found:
        raise FileNotFoundError(
            "Không tìm thấy query_engine_graph.py. "
            "Hãy đặt RAG_GRAPH_FILE trong .env của thư mục dự án."
        )
    if len(found) > 1:
        raise RuntimeError(
            "Có nhiều file query_engine_graph.py, cần chọn một file bằng RAG_GRAPH_FILE: "
            + ", ".join(str(p) for p in found)
        )
    return found[0]


class Engine:
    """Loads a single shared embedding model, FAISS index and Ollama client."""

    def __init__(self):
        self._init_lock = threading.Lock()
        self._run_lock = threading.Lock()
        self.graph_module = None
        self.faiss = None
        self.docs = None
        self.mapping = None
        self.base_faiss = None
        self.base_docs = None
        self.base_mapping = None
        self.neo4j_driver = None

    def _load_if_needed(self):
        if self.graph_module is not None:
            return
        with self._init_lock:
            if self.graph_module is not None:
                return
            from dotenv import load_dotenv
            load_dotenv(ROOT / ".env", override=False)
            # Stable, RAM-friendlier web defaults; can be changed via RAG_LLM_MODEL.
            os.environ["LLM_MODEL"] = os.getenv("RAG_LLM_MODEL", "qwen2.5:3b")
            os.environ["OLLAMA_NUM_GPU"] = os.getenv("RAG_OLLAMA_NUM_GPU", "0")
            path = _find_graph_file()
            spec = importlib.util.spec_from_file_location("rag_lab_graph_source", str(path))
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Không thể import graph engine tại {path}")
            graph = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(graph)
            required = ["load_faiss", "embed_model", "llm", "GraphDatabase",
                        "NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD", "NEO4J_DATABASE",
                        "entities_from_question", "entities_from_chunks",
                        "retrieve_relations", "retrieve_graph_chunks"]
            missing = [name for name in required if not hasattr(graph, name)]
            if missing:
                raise RuntimeError("Graph engine thiếu API: " + ", ".join(missing))
            faiss, docs, mapping = graph.load_faiss()
            self.base_faiss, self.base_docs, self.base_mapping = faiss, docs, mapping
            self.graph_module = graph
            self.reload_overlay()

    def reload_overlay(self):
        """Replace only the live combined search view, not the research index."""
        if self.base_faiss is None:
            return
        from .ingest import compose_indexes
        self.faiss, self.docs, self.mapping, self.overlay_manifest = compose_indexes(
            self.base_faiss, self.base_docs, self.base_mapping,
            self.graph_module.EMBEDDING_MODEL
        )

    def _neo4j_if_needed(self):
        if self.neo4j_driver is not None:
            return self.neo4j_driver
        graph = self.graph_module
        if not graph.NEO4J_PASSWORD:
            raise RuntimeError("Thiếu NEO4J_PASSWORD trong file .env dự án.")
        driver = graph.GraphDatabase.driver(
            graph.NEO4J_URI, auth=(graph.NEO4J_USER, graph.NEO4J_PASSWORD)
        )
        try:
            driver.verify_connectivity()
        except Exception:
            driver.close()
            raise
        self.neo4j_driver = driver
        return driver

    def query(self, question: str, method: str, model: str = "qwen2.5:3b") -> dict[str, Any]:
        if method not in METHODS:
            raise ValueError("Phương pháp không hợp lệ")
        # Prevent several memory-heavy generations from running simultaneously.
        with self._run_lock:
            self._load_if_needed()
            driver = self._neo4j_if_needed() if method == "graphrag" else None
            # Select model per request without mutating shared graph.llm.
            # Non-streaming route reuses the live streaming pipeline internally.
            raw = answer_stream(
                self.graph_module, question, method,
                self.faiss, self.docs, self.mapping, driver,
                lambda event, data: None, model=choose_model(model)
            )
            return {
                "method": method,
                "question": question,
                "model": raw.get("model", choose_model(model)),
                "answer": raw["response"],
                "elapsed_seconds": round(raw["latency_s"], 3),
                "timings": {
                    name: round(float(raw.get(name, 0)), 3)
                    for name in ("hyde_s", "vector_s", "graph_s", "generation_s")
                },
                "sources": [
                    {
                        "chunk_id": str(s.get("chunk_id", "")),
                        "file_name": str(s.get("file_name", "")),
                        "text": str(s.get("text", "")),
                        "score": float(s["score"]) if s.get("score") is not None else None,
                        "origin": str(s.get("origin", "")),
                    } for s in raw.get("retrieved_chunks", [])
                ],
                "hypothetical_document": raw.get("hypothetical_document", ""),
                "entities": raw.get("entities", []),
                "relations": [
                    {"source": str(r.get("source", "")),
                     "target": str(r.get("target", "")),
                     "predicate": str(r.get("predicate", "")),
                     "chunk_id": str(r.get("chunk_id", ""))}
                    for r in raw.get("relations_used", [])
                ],
                "retrieval": {
                    "vector_count": raw.get("vector_count", 0),
                    "graph_count": raw.get("graph_count", 0),
                    "graph_used_count": raw.get("graph_used_count", 0),
                    "retrieved_chunk_count": raw.get("retrieved_chunk_count", 0),
                    "entity_count": raw.get("entity_count", 0),
                    "relation_used_count": raw.get("relation_used_count", 0),
                },
            }

    def query_stream(self, question: str, method: str, on_event, stopped=None, model: str = "qwen2.5:3b") -> dict:
        """Stream the live model answer and return the final, evidence-rich payload.

        Serialize execution with ingestion to avoid multiple 3B generations
        consuming the laptop's limited RAM/VRAM simultaneously.
        """
        if method not in METHODS:
            raise ValueError("Phương pháp không hợp lệ")
        with self._run_lock:
            self._load_if_needed()
            driver = self._neo4j_if_needed() if method == "graphrag" else None
            raw = answer_stream(
                self.graph_module, question, method,
                self.faiss, self.docs, self.mapping, driver,
                on_event, stopped, model=choose_model(model),
            )
            # Reuse stable output shape; source snippets remain unchanged.
            return self._project_result(question, method, raw)

    @staticmethod
    def _project_result(question: str, method: str, raw: dict) -> dict:
        return {
            "method": method,
            "question": question,
            "model": raw.get("model", "qwen2.5:3b"),
            "answer": raw["response"],
            "language_code": raw.get("language_code", ""),
            "elapsed_seconds": round(raw["latency_s"], 3),
            "timings": {
                name: round(float(raw.get(name, 0)), 3)
                for name in ("hyde_s", "vector_s", "graph_s", "generation_s")
            },
            "sources": [
                {
                    "chunk_id": str(source.get("chunk_id", "")),
                    "file_name": str(source.get("file_name", "")),
                    "text": str(source.get("text", "")),
                    "score": float(source["score"]) if source.get("score") is not None else None,
                    "origin": str(source.get("origin", "")),
                }
                for source in raw.get("retrieved_chunks", [])
            ],
            "hypothetical_document": raw.get("hypothetical_document", ""),
            "entities": raw.get("entities", []),
            "relations": [
                {"source": str(rel.get("source", "")),
                 "target": str(rel.get("target", "")),
                 "predicate": str(rel.get("predicate", "")),
                 "chunk_id": str(rel.get("chunk_id", ""))}
                for rel in raw.get("relations_used", [])
            ],
            "retrieval": {
                "vector_count": raw.get("vector_count", 0),
                "graph_count": raw.get("graph_count", 0),
                "graph_used_count": raw.get("graph_used_count", 0),
                "retrieved_chunk_count": raw.get("retrieved_chunk_count", 0),
                "entity_count": raw.get("entity_count", 0),
                "relation_used_count": raw.get("relation_used_count", 0),
            },
        }

    def close(self):
        if self.neo4j_driver is not None:
            self.neo4j_driver.close()
            self.neo4j_driver = None


engine = Engine()
