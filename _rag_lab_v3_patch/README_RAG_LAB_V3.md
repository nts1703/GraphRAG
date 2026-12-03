# RAG LAB v3 – Progress, Language, Ollama streaming

**Version type:** incremental patch for RAG LAB v2 Document Ingestion. Must be installed in the GraphRAG project root, without overwriting the benchmark, FAISS, Neo4j or GPU launcher.

## New features

1. **Document ingestion progress:** real upload-byte progress from the browser (XHR); backend phase/chunk progress during PDF/DOCX parsing, BGE-M3 embeddings, KG extraction, Neo4j writing, and FAISS publishing. Progress is weighted by processing steps, **not a reliable time remaining estimate**. File-by-file progress and file success/errors.
2. **Language-matched answers:** detect the language of the QUESTION (not sources); use a strict generation prompt for all 3 retrieval methods. Source excerpts, chunk IDs and Neo4j evidence stay in their ORIGINAL language. Supports Vietnamese with/without diacritics and other languages with `langdetect`; accuracy depends on question length and Qwen2.5:3b behavior. A language-aware prompt is not a hard guarantee for every language.
3. **Real answer streaming:** native `ollama.Client.generate(..., stream=True)` sends response deltas to SSE `token` events; web immediately appends text in each method card. Sources and latency appear in the final `result` event. When choosing all three, run sequentially to avoid GPU/RAM contention.

## Install (Windows PowerShell)

Stop the RAG LAB backend and frontend with Ctrl+C, keep Neo4j and Ollama running. Put ZIP in `D:\Ki1_Nam4\Hoc_Sau\GraphRAG`, then run:

```powershell
cd "D:\Ki1_Nam4\Hoc_Sau\GraphRAG"
Expand-Archive -LiteralPath ".\RAG_LAB_v3_Stream_Language_Progress.zip" -DestinationPath ".\_rag_lab_v3_patch" -Force
powershell -NoProfile -ExecutionPolicy Bypass -File ".\_rag_lab_v3_patch\APPLY_RAG_LAB_V3.ps1"
```

This installation automatically backs up replaced files under `rag_lab\_backups\v3_<timestamp>` and rolls back file replacements if installation/compilation fails.

## Start

Backend (terminal A):

```powershell
cd "D:\Ki1_Nam4\Hoc_Sau\GraphRAG"
powershell -NoProfile -ExecutionPolicy Bypass -File ".\rag_lab\start_backend_gpu.ps1"
```

Frontend (terminal B):

```powershell
cd "D:\Ki1_Nam4\Hoc_Sau\GraphRAG\rag_lab\frontend"
npm run dev
```

Open http://127.0.0.1:3000. Test `Nhân viên cần mặc gì?` on an English document using all three methods, and verify responses are Vietnamese while sources remain English. Also test one English question.

## API events

`POST /api/ask/stream` SSE: `started`, `progress`, `phase`, repeated `token` (`{method,delta}`), final `result` per method, `method_error` if a method fails, `finished`. `GET /api/ingest/jobs/{job_id}` adds `overall_percent`, `current_percent`, `phase`, each file `percent`.

## Validation status

16/16 isolated Python tests passed (including SSE live chunks and a mocked Ollama `.generate(stream=True)`). Frontend TSX files passed parser syntax checks. Full Next.js build and real-GPU/Neo4j end-to-end testing could not be run in the artifact environment. The local installer runs `npm run typecheck` if node_modules exists.

## Cautions

The new prompt is for **interactive web inference only** and does NOT change saved benchmark answers or their RAGAS scores. The GPU launcher and selected `RAG_GRAPH_FILE` remain unchanged. If no evidence supports an answer, the prompt instructs Qwen to explicitly say so; small models may still make mistakes, so verify cited sources for important claims.
