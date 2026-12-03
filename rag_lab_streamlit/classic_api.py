"""Real RAG LAB v3 backend client. Never serve cached benchmark answers."""
import json
import requests

BASE = 'http://127.0.0.1:8000'
METHODS = ('naive', 'hyde', 'graphrag')


def get(path, timeout=10):
    response = requests.get(BASE + path, timeout=timeout)
    response.raise_for_status()
    return response.json()


def stream_answers(question, methods, timeout=1200):
    """Yield (event, payload) parsed from FastAPI /api/ask/stream SSE."""
    methods = list(methods)
    if not methods or not set(methods).issubset(METHODS):
        raise ValueError('Phương pháp không hợp lệ')
    with requests.post(BASE + '/api/ask/stream', json={'question': question, 'methods': methods},
                       stream=True, timeout=(10, timeout), headers={'Accept':'text/event-stream'}) as response:
        response.raise_for_status()
        event = None
        data = []
        for line in response.iter_lines(decode_unicode=True):
            if isinstance(line, bytes):
                line = line.decode('utf-8', errors='replace')
            if line == '':
                if event and data:
                    yield event, json.loads('\n'.join(data))
                event, data = None, []
                continue
            if line.startswith('event:'):
                event = line[6:].strip()
            elif line.startswith('data:'):
                data.append(line[5:].lstrip())
        if event and data:
            yield event, json.loads('\n'.join(data))


def upload_documents(uploads):
    files = [('files', (f.name, f.getvalue(), f.type or 'application/octet-stream')) for f in uploads]
    response = requests.post(BASE + '/api/ingest/upload', files=files, timeout=600)
    response.raise_for_status()
    return response.json()
