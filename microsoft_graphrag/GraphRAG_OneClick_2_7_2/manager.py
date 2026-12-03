#!/usr/bin/env python3
"""One-click local GraphRAG 2.7.2 experiment launcher. No changes outside this package."""
from __future__ import annotations

import argparse
from datetime import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT / 'workspace'
CHUNK_COUNT_DEFAULT = 10
CHAT_MODEL = 'qwen2.5:3b'
EMBED_MODEL = 'bge-m3'
EXPECTED_DIM = 1024


def abort(message: str) -> None:
    raise SystemExit(f'ERROR: {message}')


def banner(text: str) -> None:
    print(f'\n========== {text} ==========', flush=True)


def http_json(url: str, data: dict | None = None, timeout: int = 45) -> dict:
    payload = json.dumps(data).encode('utf-8') if data is not None else None
    request = urllib.request.Request(url, data=payload, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def preflight() -> None:
    banner('KIEM TRA MOI TRUONG')
    try:
        version = importlib.metadata.version('graphrag')
    except importlib.metadata.PackageNotFoundError:
        abort('Chua cai graphrag trong Python dang dung. Kich hoat venv va cai graphrag==2.7.2.')
    print(f'GraphRAG: {version} | Python: {sys.executable}')
    if version != '2.7.2':
        abort('Bo ZIP nay chi danh cho graphrag==2.7.2. Khong tu dong sua/phu thuộc moi truong.')
    try:
        import yaml  # noqa: F401
    except ImportError:
        abort('Can cai PyYAML: python -m pip install pyyaml')
    try:
        tags = http_json('http://127.0.0.1:11434/api/tags')
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        abort(f'Khong ket noi duoc Ollama tai localhost:11434: {exc}. Hay mo Ollama.')
    found = [str(m.get('name', '')) for m in tags.get('models', [])]
    print('Ollama models:', ', '.join(found) or '(trong)')
    for model in (CHAT_MODEL, EMBED_MODEL):
        if model not in found and model + ':latest' not in found:
            abort(f'Thieu {model}. Chay: ollama pull {model}')
    try:
        resp = http_json('http://127.0.0.1:11434/api/embed', {'model': EMBED_MODEL, 'input': 'Test embedding BGE-M3'}, timeout=120)
        embeddings = resp['embeddings']
        dim = len(embeddings[0])
        if dim != EXPECTED_DIM:
            abort(f'Embedding dimension={dim}; can {EXPECTED_DIM}.')
        print('Embedding dimensions:', dim)
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError) as exc:
        abort(f'Khong tao duoc embedding BGE-M3: {exc}')


def graphrag_cmd() -> list[str]:
    # Prefer graphrag.exe in the SAME virtual environment as sys.executable.
    binary = Path(sys.executable).with_name('graphrag.exe' if os.name == 'nt' else 'graphrag')
    if binary.is_file():
        return [str(binary)]
    candidate = shutil.which('graphrag')
    if candidate:
        return [candidate]
    abort('Khong tim thay lenh graphrag trong venv. Hay cai lai graphrag==2.7.2.')


def run_cli(args: list[str], log_name: str | None = None) -> None:
    cmd = graphrag_cmd() + args
    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYTHONUTF8'] = '1'
    env['PYTHONUNBUFFERED'] = '1'
    print('LENH:', ' '.join(cmd), flush=True)
    if not log_name:
        result = subprocess.run(cmd, cwd=ROOT, env=env, check=False)
        if result.returncode:
            abort(f'Graphrag exit code {result.returncode}.')
        return
    log_dir = ROOT / 'logs'
    log_dir.mkdir(exist_ok=True)
    logfile = log_dir / log_name
    with logfile.open('a', encoding='utf-8') as log:
        log.write('\n' + '=' * 28 + f' {datetime.now().isoformat()} ' + '=' * 28 + '\n')
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', bufsize=1)
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
        except KeyboardInterrupt:
            print('\nDa nhan Ctrl+C; dang dung qua trinh con...')
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise SystemExit(130)
        code = proc.wait()
        print(f'\nLOG: {logfile}')
        if code:
            abort(f'Graphrag ket thuc voi code={code}. Xem log o tren.')


def find_chunks() -> Path | None:
    # When unpacked under microsoft_graphrag, shared RAG project is typically two parents up.
    candidates = [p / 'data' / 'chunks' / 'chunks.jsonl'
                  for p in [ROOT, *ROOT.parents]]
    # Known path for this user's existing project.
    candidates.append(Path(r'D:\Ki1_Nam4\Hoc_Sau\GraphRAG\data\chunks\chunks.jsonl'))
    return next((p for p in candidates if p.is_file()), None)


def create_demo_input(n: int = CHUNK_COUNT_DEFAULT, source_path: Path | None = None) -> Path:
    if n < 1 or n > 200:
        abort('--chunks phai nam trong 1..200 de tranh index hang loat ngoai y muon.')
    folder = WORKSPACE / 'input'
    folder.mkdir(parents=True, exist_ok=True)
    existing = [p for p in folder.iterdir() if p.is_file()]
    if existing:
        print('Input da ton tai, KHONG ghi de: ', ', '.join(p.name for p in existing))
        return existing[0]
    source = source_path or find_chunks()
    if not source or not source.is_file():
        abort('Khong tim thay data/chunks/chunks.jsonl. Dat tai lieu .txt vao workspace/input hoac chay --source DUONG_DAN.')
    texts = []
    with source.open('r', encoding='utf-8-sig') as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line.lstrip('\ufeff'))
            except json.JSONDecodeError as exc:
                abort(f'Loi JSONL trong {source}: {exc}')
            text = str(row.get('text') or '').lstrip('\ufeff').strip()
            if text:
                texts.append(text)
            if len(texts) >= n:
                break
    if not texts:
        abort(f'Khong co truong text hop le trong {source}')
    dest = folder / 'demo_from_existing_chunks.txt'
    dest.write_text('\n\n'.join(texts) + '\n', encoding='utf-8')  # UTF-8 no BOM on Windows
    print(f'Da tao: {dest} (tu {len(texts)} chunks; test input, KHONG phai dataset danh gia)')
    return dest


def make_workspace() -> None:
    WORKSPACE.mkdir(exist_ok=True)
    setting = WORKSPACE / 'settings.yaml'
    if not setting.exists():
        banner('KHOI TAO WORKSPACE RIENG')
        run_cli(['init', '--root', str(WORKSPACE)])
        if not setting.exists():
            abort('graphrag init khong tao ra settings.yaml')
    import yaml
    with setting.open(encoding='utf-8-sig') as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        abort('settings.yaml khong hop le')
    models = cfg.setdefault('models', {})
    for name, model, model_type in [('default_chat_model', CHAT_MODEL, 'chat'),
                                    ('default_embedding_model', EMBED_MODEL, 'embedding')]:
        item = models.setdefault(name, {})
        item.update({'type': model_type, 'model_provider': 'openai', 'auth_type': 'api_key',
                     'api_key': '${GRAPHRAG_API_KEY}', 'model': model,
                     'api_base': 'http://127.0.0.1:11434/v1', 'concurrent_requests': 1,
                     'max_retries': 2})
        item['tokens_per_minute'] = None
        item['requests_per_minute'] = None
        if model_type == 'chat':
            item['model_supports_json'] = True
    cfg.setdefault('chunks', {}).update({'size': 512, 'overlap': 100})
    cfg['vector_store'] = {
        'default_vector_store': {
            'type': 'lancedb', 'db_uri': 'output/lancedb', 'container_name': 'default',
            'embeddings_schema': {
                'entity.description': {'vector_size': EXPECTED_DIM},
                'text_unit.text': {'vector_size': EXPECTED_DIM},
                'community.full_content': {'vector_size': EXPECTED_DIM},
            },
        }
    }
    cfg.setdefault('embed_text', {}).update({'model_id': 'default_embedding_model',
                                             'vector_store_id': 'default_vector_store'})
    for stale in ('completion_models', 'embedding_models', 'chunking'):
        cfg.pop(stale, None)
    # Save independently: no writes to user's old root settings.yaml.
    with setting.open('w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    envfile = WORKSPACE / '.env'
    if envfile.exists():
        lines = [s for s in envfile.read_text(encoding='utf-8-sig').splitlines()
                 if not s.lstrip().startswith('GRAPHRAG_API_KEY=')]
    else:
        lines = []
    lines.append('GRAPHRAG_API_KEY=ollama')
    envfile.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    from graphrag.config.load_config import load_config
    validated = load_config(WORKSPACE)
    assert validated.models['default_chat_model'].model == CHAT_MODEL
    assert validated.models['default_embedding_model'].model == EMBED_MODEL
    assert validated.chunks.size == 512 and validated.chunks.overlap == 100
    print('CONFIG HOP LE:', CHAT_MODEL, '+', EMBED_MODEL, '| chunks 512/100 | dim 1024')
    print('Workspace DOC LAP:', WORKSPACE)


def show_status() -> None:
    banner('TRANG THAI INDEX')
    out = WORKSPACE / 'output'
    if not out.exists():
        print('Chua co output. Chay START.ps1 de tao index thu nghiem.')
        return
    files = sorted(out.rglob('*.parquet'))
    if not files:
        print('Chua co file parquet trong', out)
        return
    for p in files:
        record_count = ''
        try:
            import pyarrow.parquet as pq
            record_count = f' | rows={pq.ParquetFile(p).metadata.num_rows}'
        except Exception:
            pass
        print(f'{p.relative_to(out)} | {p.stat().st_size:,} bytes{record_count}')
    names = {p.name for p in files}
    needed = {'entities.parquet', 'relationships.parquet', 'communities.parquet', 'community_reports.parquet'}
    if needed.issubset(names):
        print('Da tim thay cac file graph quan trong. Kiem tra them log pipeline de xac nhan ket thuc.')
    else:
        print('Output CHUA DU danh muc graph: ', ', '.join(sorted(needed - names)))


def main() -> None:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description='One-click GraphRAG 2.7.2 local Ollama')
    parser.add_argument('action', choices=('demo', 'status', 'query', 'prepare'))
    parser.add_argument('--method', choices=('local', 'global', 'basic'), default='local')
    parser.add_argument('--question', default='What is Hugging Face?')
    parser.add_argument('--chunks', type=int, default=CHUNK_COUNT_DEFAULT)
    parser.add_argument('--source', type=Path, default=None)
    args = parser.parse_args()
    if args.action == 'status':
        show_status()
        return
    preflight()
    make_workspace()
    if args.action in ('prepare', 'demo'):
        create_demo_input(n=args.chunks, source_path=args.source)
        if args.action == 'prepare':
            return
        banner('INDEX TEST')
        print('Luu y: Index voi Qwen2.5-3B co the that bai neu JSON khong hop le.')
        run_cli(['index', '--root', str(WORKSPACE), '--method', 'standard'], 'index.log')
        banner('INDEX HOAN TAT - HAY KIEM TRA OUTPUT')
        show_status()
    elif args.action == 'query':
        if not (WORKSPACE / 'output').exists():
            abort('Chua co output. Hay chay START.ps1 de index truoc.')
        banner('TRUY VAN ' + args.method.upper())
        run_cli(['query', '--root', str(WORKSPACE), '--method', args.method, '--query', args.question], 'query.log')


if __name__ == '__main__':
    main()
