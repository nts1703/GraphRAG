# Technical data collection for GraphRAG report

Course: Hoc sau; Topic 2: Xay dung he thong RAG nang cao (GraphRAG) cho kho tri thuc doanh nghiep
Lecturer: Nguyen Huu Tuan

This ZIP contains aggregated metadata only; no .env, passwords, indexed vector files, PDF content, or complete predictions.

## Items
### collected_at_local
```json
"20261202_130101"
```

### root
```json
"D:\\Ki1_Nam4\\Hoc_Sau\\GraphRAG"
```

### documents_and_chunks
```json
{
  "path": "data\\chunks\\chunks.jsonl",
  "exists": true,
  "chunk_count": 51470,
  "distinct_source_names": 1106,
  "avg_chunk_chars": 1733.3,
  "min_chunk_chars": 52,
  "max_chunk_chars": 6182,
  "avg_chunk_tokens_metadata": 507.9,
  "token_counts_available_for": 51470,
  "discovered_document_folders": [
    {
      "folder": "data\\raw",
      "pdf": 1167,
      "docx": 1,
      "doc": 0,
      "txt": 6
    }
  ]
}
```

### faiss_indexes
```json
[
  {
    "path": "data\\indexes\\naive_faiss\\faiss.index",
    "size_MB": 210.82,
    "vectors": 51470,
    "dimension": 1024,
    "index_type": "IndexFlatIP"
  }
]
```

### rag_lab_overlay
```json
{
  "manifest": "data\\rag_lab_ingest\\active.json",
  "document_count": 1,
  "declared_vectors": 18,
  "embedding_model": "BAAI/bge-m3",
  "active_generation": "g_8273f0fa7ac04763a4c4f47e5fff01ec",
  "active_index_exists": true,
  "active_index_path": "data\\rag_lab_ingest\\versions\\g_8273f0fa7ac04763a4c4f47e5fff01ec\\index.faiss"
}
```

### questions
```json
{
  "path": "data\\evaluation\\questions_to_review.csv",
  "count": 80,
  "by_type": {
    "direct": 32,
    "relation": 22,
    "multi_hop": 15,
    "synthesis": 11
  },
  "columns": [
    "question_id",
    "question_type",
    "question",
    "reference",
    "source_chunk_ids",
    "source_documents",
    "evidence_quotes",
    "evidence_text",
    "auto_check",
    "verified",
    "review_note",
    "review_status",
    "quality_flags",
    "original_question",
    "original_reference",
    "original_question_type",
    "reference_before_excerpt_review",
    "source_chunk_ids_before_excerpt_review",
    "evidence_quotes_before_excerpt_review",
    "excerpt_review_status",
    "excerpt_review_note",
    "review_scope",
    "human_verified",
    "pdf_evidence_pages",
    "pdf_check_status",
    "pdf_review_note",
    "question_modified",
    "reference_modified",
    "rerun_predictions_required",
    "rerun_ragas_required"
  ]
}
```

### benchmark
```json
{
  "prediction_rows": 240,
  "score_rows": 240,
  "predictions_by_method": {
    "naive": 80,
    "hyde": 80,
    "graphrag": 80
  },
  "prediction_columns": [
    "question_id",
    "method",
    "question",
    "question_hash",
    "question_type",
    "run_id",
    "utc",
    "response",
    "retrieved_contexts",
    "retrieved_chunk_ids",
    "retrieved_chunks",
    "candidate_vector_ids",
    "candidate_graph_ids",
    "entities",
    "relations_retrieved",
    "relations_used",
    "hypothetical_document",
    "context_chars",
    "retrieved_chunk_count",
    "vector_count",
    "graph_count",
    "graph_used_count",
    "entity_count",
    "relation_count",
    "relation_used_count",
    "latency_s",
    "hyde_s",
    "vector_s",
    "graph_s",
    "generation_s"
  ],
  "score_columns": [
    "question_id",
    "method",
    "question_type",
    "fingerprint",
    "evaluation_config_hash",
    "run_id",
    "judge_model",
    "embed_model",
    "errors",
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "factual_correctness"
  ],
  "valid_metric_values": 1151,
  "expected_metric_values": 1200,
  "missing_metric_values": 49
}
```

### experiment_config
```json
"saved sanitized to experiment_config_sanitized.json"
```

### neo4j
```json
{
  "status": "connected",
  "counts": {
    "all_nodes": 21834,
    "all_relationships": 32719,
    "KGChunk": 2219,
    "KGEntity": 9477,
    "KG_RELATION": 7450,
    "legacy_Entity": 10137,
    "legacy_RELATED": 8101
  }
}
```

### environment
```json
{
  "python": "3.10.0",
  "windows_or_os": "Windows-10-10.0.26200-SP0",
  "cpu_name": "Intel64 Family 6 Model 141 Stepping 1, GenuineIntel",
  "python_executable": "python.exe",
  "versions": {
    "llama-index-core": "0.14.25",
    "llama-index-embeddings-huggingface": "0.8.0",
    "llama-index-llms-ollama": "0.11.0",
    "faiss-cpu": "1.15.1",
    "neo4j": "5.28.8",
    "torch": "2.6.0+cu124",
    "transformers": "5.19.0",
    "ragas": "0.4.3",
    "fastapi": "0.162.5",
    "pydantic": "2.14.1"
  },
  "ollama": "ollama version is 0.40.19",
  "gpu": "NVIDIA GeForce RTX 2050, 4096 MiB, 555.97",
  "node": "v24.14.0",
  "git_commit": "not available (exit=128)"
}
```
