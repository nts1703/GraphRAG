"""Real token streaming for interactive web RAG. Benchmarks remain untouched.

Ollama's generate(stream=True) returns deltas progressively, not one final text.
Only the final answer is generated; retrieved sources remain raw/original.
"""
from __future__ import annotations
import time
from typing import Callable

from . import benchmark_core as core
from .language import answer_prompt
from .model_selection import choose_model, generate_once


def _stream_ollama(graph, prompt: str, model: str | None = None):
    from .model_selection import generate_stream
    yield from generate_stream(graph, prompt, model)


def answer_stream(graph, question, method, index, docs, mapping, driver,
                  on_event: Callable[[str, dict], None], stopped=None, model: str | None = None) -> dict:
    model = choose_model(model)
    started = time.perf_counter()
    on_event('phase', {'method': method, 'phase': 'retrieval', 'message':
                      'Đang tạo truy vấn và tìm tài liệu nguồn...'})
    chosen, vector, graph_chunks, entities, relations, hypothetical, timings = core.retrieve(
        graph, question, method, index, docs, mapping, driver,
        hyde_generate=lambda prompt: generate_once(graph, prompt, model))
    sections, used, used_rel = core.build_context(chosen, relations)
    # Source texts and KG relations are deliberately unchanged, in their original language.
    prompt, language_code = answer_prompt(question, '\n\n'.join(sections))
    on_event('phase', {'method': method, 'phase': 'generation',
                       'message': 'Đã truy xuất nguồn, đang sinh câu trả lời theo ngôn ngữ câu hỏi...'})
    begun = time.perf_counter()
    parts = []
    for piece in _stream_ollama(graph, prompt, model):
        if stopped is not None and stopped.is_set():
            raise RuntimeError('Yêu cầu đã bị ngắt kết nối')
        parts.append(piece)
        on_event('token', {'method': method, 'delta': piece})
    response = ''.join(parts).strip()
    if not response:
        raise RuntimeError('Ollama không tạo ra câu trả lời')
    timings['generation_s'] = time.perf_counter() - begun
    return dict(
        response=response, model=model, language_code=language_code,
        retrieved_chunks=used, hypothetical_document=hypothetical,
        entities=entities, relations_used=used_rel,
        retrieved_chunk_count=len(used), vector_count=len(vector),
        graph_count=len(graph_chunks), graph_used_count=sum(x['origin']=='Neo4j' for x in used),
        entity_count=len(entities), relation_used_count=len(used_rel),
        latency_s=time.perf_counter() - started, **timings)
