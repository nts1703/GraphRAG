"""Model selector for the live Web only; benchmark runner remains unchanged.

No persistent change to the shared graph.llm instance. Both 3B and 7B use
exactly the same FAISS/Neo4j retrieval results and Qwen inference settings.
"""
from __future__ import annotations

ALLOWED_MODELS = ("qwen2.5:3b", "qwen2.5:7b")
DEFAULT_MODEL = "qwen2.5:3b"


def choose_model(model: str | None) -> str:
    value = model or DEFAULT_MODEL
    if value not in ALLOWED_MODELS:
        raise ValueError(f"Mo hinh khong duoc ho tro: {value}")
    return value


def _client_and_options(graph):
    from ollama import Client
    llm = graph.llm
    options = dict(getattr(llm, "additional_kwargs", None) or {})
    options.setdefault("num_gpu", getattr(graph, "OLLAMA_NUM_GPU", -1))
    options.setdefault("num_ctx", 4096)
    options.setdefault("num_predict", 700)
    options["temperature"] = float(getattr(llm, "temperature", 0.1))
    host = getattr(graph, "OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    timeout = float(getattr(llm, "request_timeout", 400) or 400)
    return Client(host=host, timeout=timeout), options


def _response_piece(item) -> str:
    if isinstance(item, dict):
        return str(item.get("response", "") or "")
    return str(getattr(item, "response", "") or "")


def generate_once(graph, prompt: str, model: str | None = None) -> str:
    model = choose_model(model)
    client, options = _client_and_options(graph)
    result = client.generate(model=model, prompt=prompt, options=options, stream=False)
    text = _response_piece(result).strip()
    if not text:
        raise RuntimeError(f"Ollama {model} khong tao duoc noi dung")
    return text


def generate_stream(graph, prompt: str, model: str | None = None):
    model = choose_model(model)
    client, options = _client_and_options(graph)
    for item in client.generate(model=model, prompt=prompt, options=options, stream=True):
        piece = _response_piece(item)
        if piece:
            yield piece
