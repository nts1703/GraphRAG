"""Read-only interface to the existing RAG LAB FastAPI backend.
No fake answers: if a route is unavailable an error is raised and shown in UI.
"""
import json
import os
from typing import Any
import requests

TIMEOUT = (5, 600)
KNOWN_QUERY = ["/api/query", "/api/ask", "/query", "/ask", "/api/rag/query", "/rag/query", "/api/chat", "/chat"]
KNOWN_UPLOAD = ["/api/upload", "/upload", "/api/documents/upload", "/documents/upload", "/api/ingest", "/ingest"]


def base_url() -> str:
    return os.environ.get("RAG_API_URL", "http://127.0.0.1:8000").rstrip("/")


def _json_obj(response):
    try:
        return response.json()
    except Exception:
        raise RuntimeError(f"Backend trả dữ liệu không phải JSON (HTTP {response.status_code}): {response.text[:300]}")


def inspect_api(base: str) -> dict:
    """Do not guess that an API exists: use its OpenAPI document when possible."""
    try:
        resp = requests.get(base.rstrip("/") + "/openapi.json", timeout=(3, 8))
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException:
        return {}


def find_routes(spec: dict, kind: str = "query") -> list[str]:
    found = []
    for path, methods in (spec.get("paths") or {}).items():
        for verb, op in methods.items():
            if verb.lower() != "post" or not isinstance(op, dict):
                continue
            haystack = " ".join((path, str(op.get("summary", "")), str(op.get("operationId", "")))).lower()
            if kind == "query" and any(t in haystack for t in ("query", "ask", "chat", "rag", "compare", "answer")):
                found.append(path)
            if kind == "upload" and any(t in haystack for t in ("upload", "ingest", "document")):
                found.append(path)
    common = KNOWN_UPLOAD if kind == "upload" else KNOWN_QUERY
    return sorted(set(found), key=lambda p: (p not in common, len(p)))


def get_operation(spec: dict, path: str) -> dict:
    return (spec.get("paths") or {}).get(path, {}).get("post", {})


def build_payload(question: str, method: str, spec: dict, route: str) -> dict:
    """Use OpenAPI field names, overridable for custom FastAPI contracts."""
    op = get_operation(spec, route)
    body = (op.get("requestBody") or {}).get("content", {}).get("application/json", {}).get("schema", {})
    if "$ref" in body:
        name = body["$ref"].split("/")[-1]
        body = ((spec.get("components") or {}).get("schemas") or {}).get(name, {})
    props = body.get("properties", {})
    if not props and "allOf" in body:
        for o in body["allOf"]:
            ref = o.get("$ref", "").split("/")[-1]
            props.update(((spec.get("components") or {}).get("schemas") or {}).get(ref, {}).get("properties", {}))
    qfield = os.getenv("RAG_QUESTION_FIELD", "").strip() or next((k for k in ["question", "query", "prompt", "message", "text", "user_query"] if k in props), "question")
    mfield = os.getenv("RAG_METHOD_FIELD", "").strip() or next((k for k in ["method", "mode", "pipeline", "strategy", "rag_type", "retrieval_method"] if k in props), "method")
    alias = {"naive": "naive", "hyde": "hyde", "graphrag": os.getenv("RAG_GRAPH_METHOD", "graphrag")}[method]
    payload = {qfield: question, mfield: alias}
    # Some APIs accept list[method], others only a scalar. Follow OpenAPI if declared.
    if "methods" in props and mfield not in props:
        payload.pop(mfield, None)
        payload["methods"] = [alias]
    return payload


def normalize_sources(obj: Any) -> list[dict]:
    if isinstance(obj, dict):
        for k in ["sources", "retrieved_contexts", "contexts", "retrieved_chunks", "chunks", "references", "evidence", "documents"]:
            if isinstance(obj.get(k), list):
                seq = obj[k]
                break
        else:
            return []
    elif isinstance(obj, list):
        seq = obj
    else:
        return []
    sources = []
    for i, item in enumerate(seq):
        if isinstance(item, str):
            item = {"text": item}
        if not isinstance(item, dict):
            continue
        meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
        sources.append({
            "rank": i + 1,
            "chunk_id": str(item.get("chunk_id") or item.get("id") or item.get("node_id") or meta.get("chunk_id") or ""),
            "title": str(item.get("file_name") or item.get("document") or item.get("source") or item.get("title") or meta.get("file_name") or meta.get("source") or f"Nguồn {i+1}"),
            "text": str(item.get("text") or item.get("content") or item.get("page_content") or item.get("chunk_text") or item.get("passage") or item.get("excerpt") or ""),
            "score": item.get("score", item.get("similarity", item.get("similarity_score"))),
            "quote": str(item.get("quote") or item.get("evidence_quote") or item.get("highlight") or ""),
        })
    return sources


def normalize_result(data: Any, method: str) -> dict:
    original = data
    if isinstance(data, list):
        matches = [x for x in data if isinstance(x, dict) and str(x.get("method", "")).lower() in (method, method.replace("graphrag", "graph"))]
        data = matches[0] if matches else (data[0] if data else {})
    if not isinstance(data, dict):
        data = {"answer": str(data)}
    for wrapper in ["data", "result", "response"]:
        if isinstance(data.get(wrapper), dict):
            data = data[wrapper]
    for key in [method, method.replace("graphrag", "graph")]:
        if isinstance(data.get(key), dict):
            data = data[key]
    if isinstance(data.get("results"), list):
        return normalize_result(data["results"], method)
    answer = data.get("answer") or data.get("response") or data.get("final_answer") or data.get("output") or data.get("text") or ""
    if isinstance(answer, dict):
        answer = answer.get("text") or answer.get("answer") or json.dumps(answer, ensure_ascii=False)
    sources = normalize_sources(data)
    if not sources and isinstance(original, dict):
        sources = normalize_sources(original)
    graph = data.get("graph") or data.get("graph_data") or data.get("kg") or {}
    relationships = data.get("relations") or data.get("relationships") or (graph.get("edges", []) if isinstance(graph, dict) else [])
    return {
        "method": method,
        "answer": str(answer),
        "sources": sources,
        "latency": data.get("latency_s", data.get("elapsed_s", data.get("latency", data.get("duration_s")))),
        "hypothesis": data.get("hypothetical_document") or data.get("hyde_document") or data.get("hypothesis") or "",
        "graph": graph,
        "relations": relationships if isinstance(relationships, list) else [],
        "raw": data,
    }


def query(base: str, route: str, question: str, method: str, spec: dict, timeout: int = 600) -> dict:
    if not route:
        raise RuntimeError("Chưa chọn endpoint hỏi đáp của FastAPI.")
    payload = build_payload(question, method, spec, route)
    try:
        resp = requests.post(base.rstrip("/") + route, json=payload, timeout=(5, timeout))
    except requests.RequestException as exc:
        raise RuntimeError(f"Không kết nối được backend {base}: {exc}") from exc
    if not resp.ok:
        raise RuntimeError(f"{route} trả HTTP {resp.status_code}. Payload keys={list(payload)}. Chi tiết: {resp.text[:550]}")
    return normalize_result(_json_obj(resp), method)


def upload(base: str, route: str, file_name: str, contents: bytes) -> dict:
    if not route:
        raise RuntimeError("Backend chưa có endpoint tải tài liệu. Không ghi file trực tiếp vào kho index.")
    resp = requests.post(base.rstrip("/") + route, files={os.getenv("RAG_UPLOAD_FIELD", "file"): (file_name, contents)}, timeout=TIMEOUT)
    if not resp.ok:
        raise RuntimeError(f"Upload lỗi HTTP {resp.status_code}: {resp.text[:500]}")
    return _json_obj(resp)


def stream_query(base: str, route: str, question: str, method: str, spec: dict, on_token, timeout: int = 600) -> dict:
    """Consume a conventional SSE endpoint while preserving final source metadata.
    This must be opt-in: an existing backend's SSE schema is not known in advance.
    """
    payload = build_payload(question, method, spec, route)
    tokens = []
    final = None
    event_name, lines = "message", []

    def accept_event(name: str, contents: str):
        nonlocal final
        if not contents.strip() or contents.strip() == "[DONE]":
            return
        try:
            obj = json.loads(contents)
        except json.JSONDecodeError:
            obj = contents
        if isinstance(obj, dict):
            kind = str(obj.get("type") or obj.get("event") or name or "").lower()
            if kind in ("error", "failed"):
                raise RuntimeError(str(obj.get("message") or obj))
            if kind in ("done", "complete", "final", "result", "sources") or any(k in obj for k in ("sources", "retrieved_contexts", "relationships", "graph_data")):
                final = obj if final is None else {**final, **obj}
            token = obj.get("token") or obj.get("delta") or obj.get("answer_delta")
            if isinstance(token, dict):
                token = token.get("content") or token.get("text")
            if isinstance(token, str) and token:
                tokens.append(token)
                on_token("".join(tokens))
            elif isinstance(obj.get("answer"), str) and not tokens:
                final = obj
        elif isinstance(obj, str) and name in ("token", "delta", "message"):
            tokens.append(obj)
            on_token("".join(tokens))

    try:
        with requests.post(base.rstrip("/") + route, json=payload, stream=True, headers={"Accept":"text/event-stream"}, timeout=(5, timeout)) as resp:
            if not resp.ok:
                raise RuntimeError(f"SSE HTTP {resp.status_code}: {resp.text[:500]}")
            ct = resp.headers.get("content-type", "")
            if "text/event-stream" not in ct:
                return normalize_result(_json_obj(resp), method)
            for raw_line in resp.iter_lines(decode_unicode=True):
                if raw_line is None:
                    continue
                line = raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, bytes) else raw_line
                if line == "":
                    if lines:
                        accept_event(event_name, "\n".join(lines))
                    event_name, lines = "message", []
                elif line.startswith("event:"):
                    event_name = line[6:].strip()
                elif line.startswith("data:"):
                    lines.append(line[5:].lstrip())
            if lines:
                accept_event(event_name, "\n".join(lines))
    except requests.RequestException as exc:
        raise RuntimeError(f"Lỗi kết nối SSE: {exc}") from exc
    if final is None:
        final = {}
    if tokens and not final.get("answer"):
        final["answer"] = "".join(tokens)
    return normalize_result(final, method)
