"""Wrapper for *official* microsoft/graphrag==3.3.0 CLI. No homemade GraphRAG.

Microsoft workspace is intentionally independent of original research FAISS/Neo4j.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT / 'data' / 'microsoft_graphrag_lab'
INPUT = WORKSPACE / 'input'
ORIGINALS = WORKSPACE / 'originals'
MANIFEST = WORKSPACE / 'documents.json'
SUCCESS = WORKSPACE / 'index_success.json'
SUPPORTED = {'.pdf','.docx','.txt'}
MAX_MB = 80
LOCK = threading.RLock()


def graphrag_exe():
    p = Path(sys.executable).parent / ('graphrag.exe' if os.name == 'nt' else 'graphrag')
    if not p.is_file():
        found = shutil.which('graphrag')
        if found: p = Path(found)
        else: raise RuntimeError('Chua cai microsoft graphrag. Chay INSTALL_STREAMLIT_MSGR.ps1')
    return str(p)


def command_run(args, root=WORKSPACE):
    """Start Microsoft CLI without shell; stdout logs are real, never fabricated."""
    return subprocess.Popen([graphrag_exe(), args[0], '--root', str(root), *args[1:]], cwd=str(ROOT),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, text=True, encoding='utf-8', errors='replace',
                            bufsize=1)


def cli_help():
    return subprocess.run([graphrag_exe(), '--help'], text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=25)


def ensure_workspace():
    for p in [WORKSPACE, INPUT, ORIGINALS]: p.mkdir(parents=True, exist_ok=True)


def load_manifest():
    if MANIFEST.is_file():
        return json.loads(MANIFEST.read_text(encoding='utf-8'))
    return {'documents': []}


def _save_manifest(data):
    tmp = MANIFEST.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, MANIFEST)


def extract_text(raw, filename):
    ext = Path(filename).suffix.lower()
    if ext == '.txt':
        try: text = raw.decode('utf-8-sig')
        except UnicodeDecodeError: text = raw.decode('cp1252', errors='replace')
    elif ext == '.pdf':
        import fitz
        doc = fitz.open(stream=raw, filetype='pdf')
        try: text = '\n\n'.join(page.get_text(sort=True) for page in doc)
        finally: doc.close()
    elif ext == '.docx':
        from docx import Document
        from io import BytesIO
        d = Document(BytesIO(raw))
        segments = [p.text for p in d.paragraphs if p.text.strip()]
        for table in d.tables:
            for row in table.rows:
                segments.append(' | '.join(cell.text for cell in row.cells))
        text = '\n\n'.join(segments)
    else:
        raise ValueError(f'Khong ho tro {ext}: {filename}')
    if not text.strip() or len(text.strip()) < 30:
        raise ValueError(f'{filename}: Van ban qua ngan/khong doc duoc. PDF scan can OCR.')
    return text


def add_document(name, raw, text=None):
    ensure_workspace()
    name = Path(name.replace('\\','/')).name
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED: raise ValueError(f'Chi ho tro PDF/DOCX/TXT: {name}')
    if len(raw) > MAX_MB * 1024 * 1024: raise ValueError(f'{name}: Qua {MAX_MB} MB')
    sha = hashlib.sha256(raw).hexdigest()
    with LOCK:
        manifest = load_manifest()
        if any(doc['sha256'] == sha for doc in manifest['documents']):
            return {'status':'duplicate','name':name,'sha256':sha}
        if text is None: text = extract_text(raw, name)
        short = sha[:20]
        original = ORIGINALS / (short + ext)
        indexed = INPUT / (short + '.txt')
        # Write original and normalized text; plain text is passed to official GraphRAG.
        original.write_bytes(raw)
        indexed.write_text(f'DOCUMENT TITLE: {name}\n\n{text}', encoding='utf-8')
        entry={'name':name,'sha256':sha,'original':str(original.relative_to(WORKSPACE)),
               'input':str(indexed.relative_to(WORKSPACE)), 'characters':len(text),
               'added_at':datetime.now(timezone.utc).isoformat()}
        manifest['documents'].append(entry)
        _save_manifest(manifest)
        return {'status':'added', **entry}


def import_classic_overlay(max_documents=15):
    """Copy already added classic RAG chunks to MS input, never modify classic data.

    Different chunker means duplicated overlap; prefer original PDF/DOCX when available.
    """
    root = ROOT / 'data' / 'rag_lab_ingest'
    active = root / 'active.json'
    if not active.is_file():
        return [], 'Chua co kho tai lieu bo sung RAG LAB'
    record = json.loads(active.read_text(encoding='utf-8'))
    generation = record.get('generation')
    if not generation or not generation.startswith('g_'): return [], 'Khong tim thay ban chi muc bo sung'
    chunks_file = root / 'versions' / generation / 'chunks.jsonl'
    if not chunks_file.exists(): return [], 'Thieu chunks.jsonl trong kho bo sung'
    groups = {}
    for line in chunks_file.open(encoding='utf-8'):
        if not line.strip(): continue
        r = json.loads(line)
        fn = r.get('file_name') or 'unknown_document'
        groups.setdefault(fn, []).append((r.get('chunk_id',''),r.get('text','')))
    added=[]
    for fn,rows in list(sorted(groups.items()))[:max_documents]:
        text='\n\n'.join(t for _,t in sorted(rows))
        display=Path(fn).name + '.from_old_rag.txt'
        raw=text.encode('utf-8')
        added.append(add_document(display,raw,text))
    return added, f'Da quet {len(groups)} file trong kho bo sung'


def import_directory(folder, max_documents=12):
    src = Path(folder).expanduser().resolve()
    # avoid reading arbitrary network share/user secret directories from UI
    if ROOT not in src.parents and src != ROOT:
        raise ValueError('Chi cho phep thu muc ben trong du an GraphRAG')
    if not src.is_dir(): raise FileNotFoundError(str(src))
    items=[]
    for file in sorted(src.rglob('*')):
        if file.is_file() and file.suffix.lower() in SUPPORTED and file.stat().st_size <= MAX_MB*1024*1024:
            items.append(add_document(file.name,file.read_bytes()))
            if len(items)>=max_documents: break
    return items


def configure_from_init(model='qwen2.5:3b', embedding='bge-m3', api_base='http://127.0.0.1:11434'):
    """Patch *actual generated official 3.3 config* instead of shipping a stale schema."""
    import yaml
    settings=WORKSPACE/'settings.yaml'
    if not settings.is_file(): raise FileNotFoundError('Chua co settings.yaml. Hay khoi tao workspace.')
    payload=yaml.safe_load(settings.read_text(encoding='utf-8')) or {}
    if not isinstance(payload.get('completion_models'),dict) or not isinstance(payload.get('embedding_models'),dict):
        raise ValueError('Khong tim thay config models theo GraphRAG 3.x. Hay kiem tra graphrag --version.')
    for block,m in [('completion_models',model),('embedding_models',embedding)]:
        for name, cfg in payload[block].items():
            if not isinstance(cfg, dict): continue
            cfg['model_provider']='ollama'
            cfg['model']=m
            cfg['auth_method']='provider'
            cfg['api_base']=api_base
            cfg.pop('api_key',None)
            cfg.pop('api_version',None)
            cfg.pop('azure_deployment_name',None)
    chunk=payload.setdefault('chunking',{})
    chunk.update({'type':'tokens','size':512,'overlap':128})
    vstore=payload.setdefault('vector_store',{})
    vstore['type']='lancedb'
    vstore.setdefault('db_uri','output/lancedb')
    schema=vstore.setdefault('index_schema',{})
    for key in ('text_unit_text','entity_description','community_full_content'):
        obj=schema.setdefault(key,{})
        obj['vector_size']=1024  # Ollama BGE-M3 vector dimension
    # Avoid overloading 8 GB laptop during extraction.
    if isinstance(payload.get('extract_graph'),dict): payload['extract_graph']['max_gleanings']=0
    if isinstance(payload.get('embed_text'),dict):
        payload['embed_text']['batch_size']=1
    # backup before modifying
    shutil.copy2(settings, WORKSPACE/'settings.original.yaml') if not (WORKSPACE/'settings.original.yaml').exists() else None
    settings.write_text(yaml.safe_dump(payload,allow_unicode=True,sort_keys=False),encoding='utf-8')
    return settings


def current_index_ready():
    out=WORKSPACE/'output'
    # for 3.3: official index output Parquet, entities and community reports exist after success
    if not SUCCESS.exists(): return False
    if not (out/'entities.parquet').is_file() or not (out/'community_reports.parquet').is_file():
        return False
    return True


def mark_index_success(method):
    data={'indexed_at':datetime.now(timezone.utc).isoformat(),
          'method':method,'document_count':len(load_manifest()['documents'])}
    SUCCESS.write_text(json.dumps(data,indent=2),encoding='utf-8')


def latest_index_state():
    if not SUCCESS.exists(): return None
    return json.loads(SUCCESS.read_text(encoding='utf-8'))


def count_artifacts():
    output=WORKSPACE/'output'
    return {p.stem:int(p.stat().st_size) for p in output.glob('*.parquet')} if output.is_dir() else {}


def stream_cli_process(command):
    proc=command_run(command)
    try:
        for line in proc.stdout:
            yield line.rstrip('\n')
        return_code=proc.wait()
        if return_code!=0:
            raise RuntimeError(f'Microsoft GraphRAG exit code={return_code}; xem nhat ky phia tren')
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)
