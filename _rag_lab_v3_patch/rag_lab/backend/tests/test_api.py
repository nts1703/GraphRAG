import json
from fastapi.testclient import TestClient
from rag_lab.backend import main


def test_health_no_model_import(monkeypatch):
    client = TestClient(main.app)
    response = client.get('/api/health')
    assert response.status_code == 200
    assert 'engine_loaded' in response.json()


def test_validation_rejects_bad_methods():
    client = TestClient(main.app)
    response = client.post('/api/ask/stream', json={
        'question': 'What is Hugging Face?', 'methods': ['naive','naive']
    })
    assert response.status_code == 422


def test_streams_results_and_tokens_without_loading_models(monkeypatch):
    def fake_query_stream(question, method, emit, stopped):
        assert not stopped.is_set()
        emit('phase', {'method':method, 'message':'generation'})
        emit('token', {'method':method, 'delta':'Xin '})
        emit('token', {'method':method, 'delta':'chào'})
        return {'method': method, 'answer':'Xin chào', 'question':question}
    monkeypatch.setattr(main.engine, 'query_stream', fake_query_stream)
    client=TestClient(main.app)
    response=client.post('/api/ask/stream',json={'question':'Xin chào?','methods':['hyde','naive']})
    assert response.status_code == 200
    assert response.text.count('event: result') == 2
    assert response.text.count('event: token') == 4
    assert response.text.count('event: phase') == 2
    assert 'Xin chào' in response.text
