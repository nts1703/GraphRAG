import hashlib
import json
import threading
from pathlib import Path

import numpy as np
import pytest

from rag_lab.backend import ingest


def test_split_keeps_full_text_and_overlap():
    text = "từ khóa rất cần thiết. " * 200
    pieces = ingest.split_text(text, limit=300, overlap=40)
    assert len(pieces) > 2
    assert all(0 < len(p) <= 300 for p in pieces)
    assert "từ khóa" in pieces[0]
    assert "cần thiết" in pieces[-1]


def test_graph_schema_rejects_unknown_relation_endpoints():
    entities, rels = ingest.clean_facts(json.dumps({
        "entities": [{"name": "Hugging Face"}, {"name": "NIST"}],
        "relations": [{"source": "Hugging Face", "relation": "supports", "target": "NIST"},
                      {"source": "Other", "relation": "invents", "target": "NIST"}]
    }))
    assert len(entities) == 2
    assert len(rels) == 1
    assert rels[0]["source_key"] == "hugging face"


def test_docx_and_pdf_reading(tmp_path):
    from docx import Document
    d = Document()
    d.add_paragraph("Xin chào, đây là tài liệu thử nghiệm cho hệ thống RAG.")
    table = d.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Công ty"
    table.cell(0, 1).text = "Hugging Face"
    source = tmp_path / "demo.docx"
    d.save(source)
    data = ingest.read_pages(source)
    assert "Hugging Face" in data[0][1]
    import fitz
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), "Hugging Face document")
    p = tmp_path / "demo.pdf"
    doc.save(str(p))
    doc.close()
    assert "Hugging Face" in ingest.read_pages(p)[0][1]


def test_joined_index_search_merged_topk():
    class Index:
        def __init__(self, values):
            self.values = np.asarray(values, dtype="float32")
            self.d = self.values.shape[1]
            self.ntotal = len(values)
        def search(self, q, k):
            out = self.values @ np.asarray(q, dtype="float32").T
            scores = np.full((len(q), k), -np.inf, dtype="float32")
            ids = np.full((len(q), k), -1, dtype="int64")
            for i in range(len(q)):
                order = np.argsort(-out[:, i])[:k]
                scores[i, :len(order)] = out[order, i]
                ids[i, :len(order)] = order
            return scores, ids
    base = Index([[1, 0], [0, 1]])
    uploaded = Index([[0.99, 0.01]])
    joined = ingest.JoinedIndex(base, uploaded)
    scores, ids = joined.search([[1, 0]], 3)
    assert ids.tolist() == [[0, 2, 1]]
    assert joined.ntotal == 3


def test_existing_duplicate_is_skipped_without_model_load(monkeypatch, tmp_path):
    sha = hashlib.sha256(b"hello").hexdigest()
    path = tmp_path / "source.txt"
    path.write_text("hello", encoding="utf-8")
    monkeypatch.setattr(ingest, "ACTIVE", tmp_path / "active.json")
    ingest.atomic_json(ingest.ACTIVE, {"generation": "g_" + "f"*32,
                                               "documents": {sha: {"name": "source.txt"}}})
    manager = ingest.IngestionManager()
    assert manager._process_file(path, "source.txt", sha, "unused")["status"] == "duplicate"


def test_new_document_searches_all_three_methods_and_writes_graph(monkeypatch, tmp_path):
    """End-to-end adapter smoke, with fake FAISS/Neo4j/LLM; not a real GPU test."""
    import sys
    import types
    import pickle
    from rag_lab.backend import benchmark_core
    from rag_lab.backend.pipeline import engine

    class FakeFaissIndex:
        def __init__(self, dim):
            self.d = dim
            self.x = np.zeros((0, dim), dtype=np.float32)
            self.ntotal = 0
        def add(self, data):
            self.x = np.concatenate([self.x, np.asarray(data, dtype=np.float32)])
            self.ntotal = len(self.x)
        def search(self, data, k):
            data = np.asarray(data, dtype=np.float32)
            scores = np.full((len(data), k), -np.inf, dtype=np.float32)
            ids = np.full((len(data), k), -1, dtype=np.int64)
            for i, q in enumerate(data):
                order = np.argsort(-(self.x @ q))[:k]
                scores[i, :len(order)] = self.x[order] @ q
                ids[i, :len(order)] = order
            return scores, ids
    faiss = types.ModuleType("faiss")
    faiss.IndexFlatIP = FakeFaissIndex
    def fake_write(index, filename):
        Path(filename).write_text(json.dumps({"d": index.d, "x": index.x.tolist()}))
    def fake_read(filename):
        data = json.loads(Path(filename).read_text())
        idx = FakeFaissIndex(data["d"])
        idx.add(np.asarray(data["x"], dtype="float32"))
        return idx
    faiss.write_index = fake_write
    faiss.read_index = fake_read
    monkeypatch.setitem(sys.modules, "faiss", faiss)
    store = tmp_path / "rag_lab_ingest"
    monkeypatch.setattr(ingest, "STORE", store)
    monkeypatch.setattr(ingest, "VERSIONS", store / "versions")
    monkeypatch.setattr(ingest, "UPLOADS", store / "uploads")
    monkeypatch.setattr(ingest, "ACTIVE", store / "active.json")

    class Embed:
        def vector(self, text):
            return [1.0, 0.0] if "Lotteria" in text else [0.0, 1.0]
        def get_text_embedding_batch(self, texts):
            return [self.vector(t) for t in texts]
        def get_text_embedding(self, text):
            return self.vector(text)
        def get_query_embedding(self, text):
            return self.vector(text)

    class LLM:
        def complete(self, text):
            if text.startswith("You extract facts"):
                return types.SimpleNamespace(text=json.dumps({
                    "entities": [{"name": "Lotteria"}, {"name": "food safety"}],
                    "relations": [{"source": "Lotteria", "relation": "requires", "target": "food safety"}]
                }))
            return types.SimpleNamespace(text="Lotteria yêu cầu an toàn thực phẩm từ tài liệu nguồn.")

    class Transaction:
        def __init__(self): self.calls = []
        def run(self, cypher, **params):
            self.calls.append((cypher, params))
            return self
        def consume(self): pass
    class Session:
        def __init__(self, tx): self.tx = tx
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def execute_write(self, func): func(self.tx)
    class Driver:
        def __init__(self): self.tx = Transaction()
        def session(self, database=None): return Session(self.tx)
    driver = Driver()
    base = FakeFaissIndex(2)
    base.add(np.asarray([[0.0, 1.0]], dtype=np.float32))
    base_docs = {"old": ingest.OverlayNode("unrelated financial regulation", "old", {"chunk_id":"old", "file_name":"old.pdf"})}
    base_mapping = {"0":"old"}
    graph = types.SimpleNamespace(embed_model=Embed(), llm=LLM(), EMBEDDING_MODEL="BAAI/bge-m3", NEO4J_DATABASE="neo4j", MAX_ENTITIES=20,
        entities_from_question=lambda driver, q: [{"name":"Lotteria"}],
        entities_from_chunks=lambda driver, cids: [],
        retrieve_relations=lambda driver, names, seeds: [{"source":"Lotteria","predicate":"requires","target":"food safety","chunk_id":seeds[0]}],
        retrieve_graph_chunks=lambda driver, rels, cids: [])
    monkeypatch.setattr(engine, "_load_if_needed", lambda: None)
    monkeypatch.setattr(engine, "_neo4j_if_needed", lambda: driver)
    monkeypatch.setattr(engine, "base_faiss", base)
    monkeypatch.setattr(engine, "base_docs", base_docs)
    monkeypatch.setattr(engine, "base_mapping", base_mapping)
    monkeypatch.setattr(engine, "graph_module", graph)
    monkeypatch.setattr(engine, "faiss", base)
    monkeypatch.setattr(engine, "docs", base_docs)
    monkeypatch.setattr(engine, "mapping", base_mapping)
    monkeypatch.setattr(engine, "_run_lock", threading.Lock())

    file = tmp_path / "lotteria.txt"
    file.write_text("Lotteria staff follow food safety rules in every shift.", encoding="utf-8")
    sha = hashlib.sha256(file.read_bytes()).hexdigest()
    man = ingest.IngestionManager()
    man.jobs["smoke"] = {"progress": ""}
    outcome = man._process_file(file, file.name, sha, "smoke")
    assert outcome["status"] == "success"
    assert outcome["chunks"] > 0
    assert len(driver.tx.calls) == 3  # chunk, entity, relations MERGE queries
    assert all("KG" in call[0] for call in driver.tx.calls)
    assert engine.faiss.ntotal == 2
    assert ingest.read_active()["vectors"] == 1
    for method in ("naive", "hyde", "graphrag"):
        result = benchmark_core.answer(graph, "Lotteria rules?", method,
                                       engine.faiss, engine.docs, engine.mapping,
                                       driver)
        assert result["retrieved_chunks"][0]["file_name"] == "lotteria.txt"
        assert "Lotteria" in result["response"]
    # Repeating exact file must not duplicate chunks, relations, vectors
    assert man._process_file(file, file.name, sha, "smoke")["status"] == "duplicate"
    assert ingest.read_active()["vectors"] == 1
