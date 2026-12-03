import json
from fastapi.testclient import TestClient
from rag_lab.backend import main


def test_health_no_model_import(monkeypatch):
    client = TestClient(main.app)
    response = client.get("/api/health")
    assert response.status_code == 200
    assert "engine_loaded" in response.json()


def test_validation_rejects_bad_methods():
    client = TestClient(main.app)
    response = client.post("/api/ask/stream", json={
        "question": "What is Hugging Face?", "methods": ["naive", "naive"]
    })
    assert response.status_code == 422


def test_streams_results_without_loading_models(monkeypatch):
    def fake_query(question, method):
        return {"method": method, "answer": "TEST_ONLY", "question": question}
    monkeypatch.setattr(main.engine, "query", fake_query)
    client = TestClient(main.app)
    result = client.post("/api/ask/stream", json={
        "question": "What is Hugging Face?", "methods": ["hyde", "naive"]
    })
    assert result.status_code == 200
    assert result.text.count("event: result") == 2
    assert '"method": "hyde"' in result.text
    assert '"method": "naive"' in result.text
