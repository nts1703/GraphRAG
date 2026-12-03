"""Real token streaming for interactive web RAG. Benchmarks remain untouched.

Ollama's generate(stream=True) returns deltas progressively, not one final text.
Only the final answer is generated; retrieved sources remain raw/original.
"""
from __future__ import annotations
import time
from typing import Callable

from . import benchmark_core as core
from .language import answer_prompt


def _stream_ollama(graph, prompt: str):
    # Use the SAME model/configuration as the loaded graph engine. Respect the
    # GPU launcher's OLLAMA_NUM_GPU and the web engine's num_ctx settings.
    from ollama import Client
    llm = graph.llm
    settings = dict(getattr(llm, 'additional_kwargs', None) or {})
    settings.setdefault('num_gpu', getattr(graph, 'OLLAMA_NUM_GPU', -1))
    settings.setdefault('num_ctx', 4096)
    settings.setdefault('num_predict', 700)
    settings['temperature'] = float(getattr(llm, 'temperature', 0.1))
    model = getattr(llm, 'model', None) or graph.LLM_MODEL
    host = getattr(graph, 'OLLAMA_BASE_URL', 'http://127.0.0.1:11434')
    timeout = float(getattr(llm, 'request_timeout', 400) or 400)
    client = Client(host=host, timeout=timeout)
    # The essential change: Ollama streams tokens instead of returning one response.
    for chunk in client.generate(model=model, prompt=prompt, options=settings, stream=True):
        piece = chunk.get('response', '') if isinstance(chunk, dict) else getattr(chunk, 'response', '')
        if piece:
            yield piece


def answer_stream(graph, question, method, index, docs, mapping, driver,
                  on_event: Callable[[str, dict], None], stopped=None) -> dict:
    started = time.perf_counter()
    on_event('phase', {'method': method, 'phase': 'retrieval', 'message':
                      'Đang tạo truy vấn và tìm tài liệu nguồn...'})
    chosen, vector, graph_chunks, entities, relations, hypothetical, timings = core.retrieve(
        graph, question, method, index, docs, mapping, driver)
    sections, used, used_rel = core.build_context(chosen, relations)
    # Source texts and KG relations are deliberately unchanged, in their original language.
    prompt, language_code = answer_prompt(question, '\n\n'.join(sections))
    on_event('phase', {'method': method, 'phase': 'generation',
                       'message': 'Đã truy xuất nguồn, đang sinh câu trả lời theo ngôn ngữ câu hỏi...'})
    begun = time.perf_counter()
    parts = []
    for piece in _stream_ollama(graph, prompt):
        if stopped is not None and stopped.is_set():
            raise RuntimeError('Yêu cầu đã bị ngắt kết nối')
        parts.append(piece)
        on_event('token', {'method': method, 'delta': piece})
    response = ''.join(parts).strip()
    if not response:
        raise RuntimeError('Ollama không tạo ra câu trả lời')
    timings['generation_s'] = time.perf_counter() - begun
    return dict(
        response=response, language_code=language_code,
        retrieved_chunks=used, hypothetical_document=hypothetical,
        entities=entities, relations_used=used_rel,
        retrieved_chunk_count=len(used), vector_count=len(vector),
        graph_count=len(graph_chunks), graph_used_count=sum(x['origin']=='Neo4j' for x in used),
        entity_count=len(entities), relation_used_count=len(used_rel),
        latency_s=time.perf_counter() - started, **timings)
