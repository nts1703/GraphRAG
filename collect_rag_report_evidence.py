#!/usr/bin/env python3
"""Read-only RAG project evidence audit. Writes only summarized reports, never modifies indexes/Neo4j."""
from __future__ import annotations
import csv
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import traceback
from collections import Counter
from datetime import datetime
from importlib import metadata
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path.cwd()
if not (ROOT / 'data').exists():
    raise SystemExit('ERROR: Hay chay tai thu muc goc GraphRAG, noi co thu muc data/')
STAMP = datetime.now().strftime('%Y%m%d_%H%M%S')
OUT = ROOT / 'report_evidence' / f'audit_{STAMP}'
OUT.mkdir(parents=True, exist_ok=True)
BENCH = ROOT / 'data/evaluation/benchmark_80q_qwen3b'
METRICS = ('faithfulness', 'answer_relevancy', 'context_precision', 'context_recall', 'factual_correctness')
METHODS = ('naive', 'hyde', 'graphrag')
results = {'collected_at_local': STAMP, 'root': str(ROOT), 'notes': [
    'Read-only snapshot; no FAISS, chunks, benchmark, Neo4j data were changed.',
    'The benchmark and the later RAG LAB ingestion may refer to DIFFERENT data snapshots.',
    'Missing RAGAS values remain missing, not zero.',
]}

def iter_jsonl(path):
    if not path.is_file():
        return
    with path.open('r', encoding='utf-8-sig') as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except Exception as e:
                results.setdefault('warnings', []).append(f'Invalid JSON at {path.name}:{n}: {type(e).__name__}')

def read_jsonl(path):
    return list(iter_jsonl(path))

def is_valid(v):
    return isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v) and 0 <= v <= 1

def safe_cmd(args, limit=1200):
    try:
        p = subprocess.run(args, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=8)
        return (p.stdout or '').strip()[:limit] if p.returncode == 0 else f'not available (exit={p.returncode})'
    except Exception as e:
        return f'not available ({type(e).__name__})'

def write_csv(name, rows, cols):
    with (OUT / name).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)

def add_error(section, e):
    results[section] = {'error': f'{type(e).__name__}: {str(e)[:220]}'}

# A. Documents / original chunks
try:
    source_chunk = ROOT / 'data/chunks/chunks.jsonl'
    chunks = {'path': str(source_chunk.relative_to(ROOT)), 'exists': source_chunk.is_file()}
    if source_chunk.is_file():
        count = 0
        names = set()
        total_chars = 0
        min_chars = None
        max_chars = 0
        tokens = []
        for row in iter_jsonl(source_chunk):
            count += 1
            name = row.get('file_name') or row.get('source')
            if name:
                names.add(str(name))
            t = row.get('text', '')
            length = len(t) if isinstance(t, str) else 0
            total_chars += length
            min_chars = length if min_chars is None else min(min_chars, length)
            max_chars = max(max_chars, length)
            n_tokens = row.get('n_tokens')
            if isinstance(n_tokens, (int, float)) and n_tokens > 0:
                tokens.append(n_tokens)
        chunks.update({'chunk_count': count, 'distinct_source_names': len(names),
                       'avg_chunk_chars': round(total_chars/count, 1) if count else None,
                       'min_chunk_chars': min_chars, 'max_chunk_chars': max_chars,
                       'avg_chunk_tokens_metadata': round(statistics.mean(tokens), 1) if tokens else None,
                       'token_counts_available_for': len(tokens)})
    roots = [ROOT/'data/raw', ROOT/'data/documents', ROOT/'data/documents_new', ROOT/'data/uploads', ROOT/'rag_lab/backend/uploads']
    by_folder = []
    for folder in roots:
        if folder.exists() and folder.is_dir():
            counts = Counter(p.suffix.lower() for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in {'.pdf','.docx','.doc','.txt'})
            by_folder.append({'folder': str(folder.relative_to(ROOT)), 'pdf': counts['.pdf'], 'docx':counts['.docx'], 'doc':counts['.doc'], 'txt':counts['.txt']})
    chunks['discovered_document_folders'] = by_folder
    results['documents_and_chunks'] = chunks
except Exception as e:
    add_error('documents_and_chunks', e)

# B. FAISS indexes
try:
    import faiss
    indexes = []
    seen = set()
    scan_roots = [ROOT/'data/indexes', ROOT/'rag_lab/backend', ROOT/'rag_lab/data']
    for folder in scan_roots:
        if folder.exists():
            for p in list(folder.rglob('faiss.index')) + list(folder.rglob('index.faiss')):
                if p.resolve() in seen:
                    continue
                seen.add(p.resolve())
                item = {'path': str(p.relative_to(ROOT)), 'size_MB': round(p.stat().st_size/1_000_000, 2)}
                try:
                    index = faiss.read_index(str(p))
                    item.update({'vectors': int(index.ntotal), 'dimension': int(index.d), 'index_type': type(index).__name__})
                    del index
                except Exception as e:
                    item['error'] = type(e).__name__ + ': ' + str(e)[:120]
                indexes.append(item)
    results['faiss_indexes'] = indexes
except Exception as e:
    add_error('faiss_indexes', e)

# B2. Versioned FAISS overlay added by RAG LAB v2/v3
try:
    active = ROOT / 'data/rag_lab_ingest/active.json'
    if active.exists():
        manifest = json.loads(active.read_text(encoding='utf-8-sig'))
        generation = manifest.get('generation')
        rec = {'manifest': str(active.relative_to(ROOT)),
               'document_count': len(manifest.get('documents', {})),
               'declared_vectors': manifest.get('vectors'),
               'embedding_model': manifest.get('embedding_model'),
               'active_generation': generation}
        if generation and generation.startswith('g_') and '/' not in generation and '\\' not in generation:
            path = ROOT / 'data/rag_lab_ingest/versions' / generation / 'index.faiss'
            rec['active_index_exists'] = path.exists()
            rec['active_index_path'] = str(path.relative_to(ROOT))
        results['rag_lab_overlay'] = rec
    else:
        results['rag_lab_overlay'] = {'status':'not found'}
except Exception as e:
    add_error('rag_lab_overlay',e)

# C. Questions / predictions / scores
try:
    qpath = ROOT/'data/evaluation/questions_to_review.csv'
    questions = []
    if qpath.exists():
        with qpath.open(encoding='utf-8-sig', newline='') as f:
            questions = list(csv.DictReader(f))
    results['questions'] = {'path': str(qpath.relative_to(ROOT)), 'count': len(questions),
                            'by_type': dict(Counter((r.get('question_type') or 'UNKNOWN') for r in questions)),
                            'columns': list(questions[0].keys()) if questions else []}

    preds = read_jsonl(BENCH/'predictions.jsonl')
    scores = read_jsonl(BENCH/'ragas_scores.jsonl')
    results['benchmark'] = {'prediction_rows': len(preds), 'score_rows': len(scores),
                            'predictions_by_method': dict(Counter(r.get('method', '?') for r in preds)),
                            'prediction_columns': list(preds[0].keys()) if preds else [],
                            'score_columns': list(scores[0].keys()) if scores else []}
    by_key = {}
    for r in scores:
        k=(r.get('question_id'),r.get('method'))
        by_key[k]=r
    valid_total = 0
    summary_rows = []
    for metric in METRICS:
        qids=set(r.get('question_id') for r in scores if r.get('question_id'))
        common = [q for q in qids if all(is_valid(by_key.get((q,m),{}).get(metric)) for m in METHODS)]
        for m in METHODS:
            good=[r[metric] for r in scores if r.get('method')==m and is_valid(r.get(metric))]
            valid_total += len(good)
            paired=[by_key[q,m][metric] for q in common]
            summary_rows.append({'metric':metric, 'method':m, 'valid_scores':len(good),
                                 'missing_scores':80-len(good) if len(qids)==80 else '',
                                 'matched_questions':len(common),
                                 'mean_all_valid':round(statistics.mean(good),8) if good else '',
                                 'mean_matched':round(statistics.mean(paired),8) if paired else ''})
    write_csv('ragas_metrics_audit.csv', summary_rows,
              ['metric','method','valid_scores','missing_scores','matched_questions','mean_all_valid','mean_matched'])
    results['benchmark'].update({'valid_metric_values':valid_total,
                                 'expected_metric_values':80*len(METHODS)*len(METRICS),
                                 'missing_metric_values':80*len(METHODS)*len(METRICS)-valid_total})
    lrows=[]
    for m in METHODS:
        vals=[float(r['latency_s']) for r in preds if r.get('method')==m and isinstance(r.get('latency_s'),(int,float)) and not isinstance(r.get('latency_s'),bool) and math.isfinite(r['latency_s']) and r['latency_s']>=0]
        lrows.append({'method':m, 'n':len(vals), 'mean_seconds':round(statistics.mean(vals),4) if vals else '',
                      'median_seconds':round(statistics.median(vals),4) if vals else '',
                      'min_seconds':round(min(vals),4) if vals else '',
                      'max_seconds':round(max(vals),4) if vals else ''})
    write_csv('benchmark_latency_audit.csv', lrows,
              ['method','n','mean_seconds','median_seconds','min_seconds','max_seconds'])
    for filename in ['02_summary_matched.csv','03_coverage.csv','05_by_question_type.csv','06_latency.csv']:
        src=BENCH/'report_partial'/filename
        if src.exists() and src.stat().st_size < 3_000_000:
            shutil.copy2(src, OUT/filename)
except Exception as e:
    add_error('benchmark', e)

# D. Config sanitized: no secrets, no endpoint addresses
try:
    configfile=BENCH/'experiment_config.json'
    BAD=('password','secret','api_key','access_key','token','auth','uri','url','host','private','connection','endpoint','credential')
    def scrub(obj, depth=0):
        if depth > 10:
            return '(nested data omitted)'
        if isinstance(obj, dict):
            return {k:scrub(v,depth+1) for k,v in obj.items() if not any(b in k.lower() for b in BAD)}
        if isinstance(obj, list):
            return [scrub(v,depth+1) for v in obj[:30]]
        if isinstance(obj, str) and len(obj)>350:
            return obj[:350]+'...(truncated)'
        return obj
    if configfile.is_file():
        config = json.loads(configfile.read_text(encoding='utf-8-sig'))
        (OUT/'experiment_config_sanitized.json').write_text(json.dumps(scrub(config),indent=2,ensure_ascii=False), encoding='utf-8')
        results['experiment_config'] = 'saved sanitized to experiment_config_sanitized.json'
    else:
        results['experiment_config'] = 'MISSING'
except Exception as e:
    add_error('experiment_config', e)

# E. Neo4j: only counts; never expose credentials
try:
    from dotenv import load_dotenv
    from neo4j import GraphDatabase
    load_dotenv(ROOT/'.env', override=False)
    uri=os.getenv('NEO4J_URI','bolt://127.0.0.1:7687')
    usr=os.getenv('NEO4J_USERNAME', os.getenv('NEO4J_USER','neo4j'))
    pw=os.getenv('NEO4J_PASSWORD')
    db=os.getenv('NEO4J_DATABASE','neo4j')
    if not pw:
        results['neo4j']={'status':'SKIPPED: NEO4J_PASSWORD is not available (never output passwords).'}
    else:
        with GraphDatabase.driver(uri, auth=(usr,pw), connection_timeout=5) as driver:
            driver.verify_connectivity()
            with driver.session(database=db) as session:
                queries={
                    'all_nodes':'MATCH (n) RETURN count(n) AS n',
                    'all_relationships':'MATCH ()-[r]->() RETURN count(r) AS n',
                    'KGChunk':'MATCH (n:KGChunk) RETURN count(n) AS n',
                    'KGEntity':'MATCH (n:KGEntity) RETURN count(n) AS n',
                    'KG_RELATION':'MATCH ()-[r:KG_RELATION]->() RETURN count(r) AS n',
                    'legacy_Entity':'MATCH (n:Entity) RETURN count(n) AS n',
                    'legacy_RELATED':'MATCH ()-[r:RELATED]->() RETURN count(r) AS n',
                }
                counts={name:session.run(q).single()['n'] for name,q in queries.items()}
                results['neo4j']={'status':'connected','counts':counts}
except Exception as e:
    results['neo4j']={'status':'UNAVAILABLE','reason':f'{type(e).__name__}: {str(e)[:150]}'}

# F. Environment, no secret variables
try:
    pkgs=['llama-index-core','llama-index-embeddings-huggingface','llama-index-llms-ollama','faiss-cpu','neo4j', 'torch','transformers','ragas','fastapi','pydantic']
    versions={}
    for p in pkgs:
        try: versions[p]=metadata.version(p)
        except metadata.PackageNotFoundError: versions[p]='not installed in this interpreter'
    results['environment']={'python':sys.version.split()[0], 'windows_or_os':platform.platform(),
                            'cpu_name':platform.processor() or '(not reported)',
                            'python_executable':Path(sys.executable).name,
                            'versions':versions,
                            'ollama':safe_cmd(['ollama','--version']),
                            'gpu':safe_cmd(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader']),
                            'node':safe_cmd(['node','--version']),
                            'git_commit':safe_cmd(['git','rev-parse','--short','HEAD'])}
except Exception as e:
    add_error('environment', e)

out_json=OUT/'audit_summary.json'
out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
lines = [
    '# Technical data collection for GraphRAG report',
    '',
    'Course: Hoc sau; Topic 2: Xay dung he thong RAG nang cao (GraphRAG) cho kho tri thuc doanh nghiep',
    'Lecturer: Nguyen Huu Tuan',
    '',
    'This ZIP contains aggregated metadata only; no .env, passwords, indexed vector files, PDF content, or complete predictions.',
    '',
    '## Items',
]
for k,v in results.items():
    if k not in {'notes'}:
        lines += [f'### {k}', '```json', json.dumps(v,ensure_ascii=False,indent=2,default=str), '```', '']
(OUT/'README_AUDIT.md').write_text('\n'.join(lines),encoding='utf-8')
zip_path=ROOT/'report_evidence'/f'RAG_REPORT_EVIDENCE_{STAMP}.zip'
with ZipFile(zip_path,'w', ZIP_DEFLATED) as z:
    for p in OUT.iterdir():
        if p.is_file():
            z.write(p,p.name)
print('='*66)
print('COMPLETED READ-ONLY AUDIT')
print('Folder:', OUT)
print('ZIP:', zip_path)
print('Benchmark:', results.get('benchmark',{}).get('prediction_rows'), 'predictions;', results.get('benchmark',{}).get('valid_metric_values'), 'valid metric scores')
print('Neo4j:', results.get('neo4j',{}).get('status'))
print('Next: upload the generated ZIP to the conversation.')
print('='*66)
