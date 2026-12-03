"""Run from GraphRAG root. Reuses uploaded graph engine's index and Neo4j helpers.
No reference answer is passed to any model. Outputs are committed atomically.
"""
import argparse, csv, hashlib, importlib.util, json, os, platform, random, sys, time
from collections import Counter
from pathlib import Path
from datetime import datetime, timezone

METHODS = ('naive', 'hyde', 'graphrag')
HYDE_PROMPT = '''You are an expert in enterprise documents, AI governance, policies, and compliance.
Write a concise hypothetical passage (100-180 words) that would likely answer the following question.
Question: {question}
Write only the hypothetical passage. Do not add explanations or introductions.'''
PROMPT = '''You are a question-answering assistant for an enterprise knowledge repository.
Answer using ONLY the provided evidence. Source document passages are primary evidence; any knowledge graph relations are supplementary and may be noisy. Do not invent facts. If evidence is insufficient, state that clearly. Cite supporting chunk IDs using [chunk_id]. Answer in the same language as the question, concisely.

EVIDENCE:
{context}

QUESTION:
{question}

ANSWER:'''

# Web-only language policy: the source evidence is kept unchanged.
# This file lives inside rag_lab; the old benchmark scores are unaffected.
def _web_language_prompt(question: str, context: str) -> str:
    q = question.lower()
    vi_marks = (
        "Ă Ă¡áº¡áº£Ă£Äƒáº±áº¯áº·áº³áºµĂ¢áº§áº¥áº­áº©áº«Ă¨Ă©áº¹áº»áº½Ăªá»áº¿á»‡á»ƒá»…"
        "Ă¬Ă­á»‹á»‰Ä©Ă²Ă³á»á»ĂµĂ´á»“á»‘á»™á»•á»—Æ¡á»á»›á»£á»Ÿá»¡"
        "Ă¹Ăºá»¥á»§Å©Æ°á»«á»©á»±á»­á»¯á»³Ă½á»µá»·á»¹Ä‘"
    )
    # Handles accented Vietnamese and several common unaccented queries.
    tokens = set(q.replace('?', ' ').replace(',', ' ').replace('.', ' ').split())
    plain_vi = {'nhan', 'vien', 'phai', 'lam', 'gi', 'nguoi',
                'cach', 'the', 'nao', 'cho', 'toi', 'khong', 'duoc', 've'}
    is_vi = any(c in vi_marks for c in q) or len(tokens & plain_vi) >= 3
    if is_vi:
        rule = (
            'QUY Táº®C NGĂ”N NGá»® Báº®T BUá»˜C: CĂ¢u há»i lĂ  tiáº¿ng Viá»‡t. '
            'ToĂ n bá»™ cĂ¢u tráº£ lá»i pháº£i viáº¿t báº±ng TIáº¾NG VIá»†T tá»± nhiĂªn, '
            'bao gá»“m tiĂªu Ä‘á», giáº£i thĂ­ch vĂ  cĂ¡c má»¥c liá»‡t kĂª. '
            'KhĂ´ng pha tiáº¿ng Indonesia, tiáº¿ng Malay hoáº·c tiáº¿ng Anh vĂ o cĂ¢u vÄƒn; '
            'chá»‰ giá»¯ nguyĂªn tĂªn riĂªng, thuáº­t ngá»¯ tháº­t sá»± cáº§n thiáº¿t vĂ  mĂ£ trĂ­ch dáº«n. '
            'TĂ i liá»‡u nguá»“n cĂ³ thá»ƒ viáº¿t báº±ng ngĂ´n ngá»¯ khĂ¡c: hĂ£y diá»…n giáº£i '
            'báº±ng tiáº¿ng Viá»‡t, khĂ´ng sao chĂ©p nguyĂªn cĂ¢u ngoáº¡i ngá»¯. '
            'Náº¿u báº±ng chá»©ng khĂ´ng Ä‘á»§ thĂ¬ nĂ³i rĂµ khĂ´ng tĂ¬m tháº¥y Ä‘á»§ thĂ´ng tin '
            'trong tĂ i liá»‡u. KhĂ´ng tá»± suy Ä‘oĂ¡n.'
        )
        end = 'CHá»ˆ VIáº¾T CĂ‚U TRáº¢ Lá»œI Báº°NG TIáº¾NG VIá»†T:'
    else:
        rule = (
            'MANDATORY OUTPUT LANGUAGE: Answer in the same language as '
            'the user question. For an English question, answer entirely '
            'in English. The evidence may use a different language; '
            'translate and summarize as needed. Preserve proper nouns '
            'and chunk citation IDs. If evidence is insufficient, say so. '
            'Do not invent facts.'
        )
        end = 'ANSWER IN THE LANGUAGE OF THE QUESTION:'
    base = PROMPT.format(context=context, question=question)
    return f'{rule}\n\n{base}\n\n{rule}\n{end}\n'

MAX_CHUNKS, SEED_CHUNKS, GRAPH_CHUNKS = 8, 4, 4
MAX_CHUNK_CHARS, MAX_CONTEXT_CHARS, RELATION_CHARS = 1000, 11000, 1800


def digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def read_questions(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows or any(not (r.get('question_id','').strip() and r.get('question','').strip()) for r in rows):
        raise ValueError('CSV must contain nonempty question_id and question')
    by_id = {r['question_id'].strip(): r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError('Duplicate question_id')
    return dict(sorted(by_id.items()))


def read_jsonl(path):
    if not path.exists():
        return []
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def atomic_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        f.write(content); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def save_jsonl(path, rows):
    atomic_text(path, ''.join(json.dumps(r, ensure_ascii=False, allow_nan=False)+'\n' for r in rows))


def find_graph(root, explicit):
    if explicit:
        return explicit.resolve()
    files = list((root/'src').rglob('query_engine_graph.py'))
    if (root/'query_engine_graph.py').is_file(): files.append(root/'query_engine_graph.py')
    if len(files) != 1:
        raise RuntimeError(f'Found {len(files)} graph engine files. Use --graph-file PATH.')
    return files[0]


def load_graph(path):
    spec = importlib.util.spec_from_file_location('benchmark_graph_engine', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def unique_chunks(items):
    seen = set(); out = []
    for item in items:
        cid = str(item['chunk_id'])
        if cid not in seen and str(item.get('text') or '').strip():
            seen.add(cid); out.append(item)
    return out


def retrieve(g, question, method, index, docs, mapping, driver, hyde_generate=None):
    import numpy as np
    times = {}; hypothetical = ''; entities = []; relations = []; graph = []
    t = time.perf_counter()
    if method == 'hyde':
        hypothetical = (hyde_generate(HYDE_PROMPT.format(question=question)) if hyde_generate is not None
                        else g.llm.complete(HYDE_PROMPT.format(question=question)).text).strip()
        if not hypothetical: raise RuntimeError('Empty hypothetical passage')
    times['hyde_s'] = time.perf_counter()-t if method == 'hyde' else 0.0
    t = time.perf_counter()
    if method == 'hyde':
        embedding = g.embed_model.get_text_embedding(hypothetical)
    else:
        embedding = g.embed_model.get_query_embedding(question)
    v = np.asarray(embedding, dtype=np.float32).reshape(1,-1)
    if v.shape[1] != index.d: raise ValueError('Embedding dimension mismatch')
    scores, indices = index.search(v, MAX_CHUNKS)
    vector = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0: continue
        node = docs[mapping[str(int(idx))]]
        meta = node.metadata or {}
        vector.append(dict(chunk_id=str(meta.get('chunk_id') or node.node_id), file_name=str(meta.get('file_name') or ''), text=node.text, score=float(score), origin='FAISS'))
    vector = unique_chunks(vector)
    times['vector_s'] = time.perf_counter()-t
    t = time.perf_counter()
    if method == 'graphrag':
        seeds = [x['chunk_id'] for x in vector[:SEED_CHUNKS]]
        names = g.entities_from_question(driver, question) + g.entities_from_chunks(driver, seeds)
        entities = list(dict.fromkeys(x['name'] for x in names if x.get('name')))[:g.MAX_ENTITIES]
        relations = g.retrieve_relations(driver, entities, seeds)
        # Exclude only seeds: an additional graph result may also be in the lower-ranked vector candidates.
        graph = unique_chunks(g.retrieve_graph_chunks(driver, relations, set(seeds)))[:GRAPH_CHUNKS]
        chosen = unique_chunks(vector[:SEED_CHUNKS] + graph + vector[SEED_CHUNKS:])[:MAX_CHUNKS]
    else:
        chosen = vector[:MAX_CHUNKS]
    times['graph_s'] = time.perf_counter()-t if method == 'graphrag' else 0.0
    return chosen, vector, graph, entities, relations, hypothetical, times


def build_context(chunks, relations):
    sections = []; used = []; used_rel = []; graph_lines = []
    for item in chunks:
        text = item['text'][:MAX_CHUNK_CHARS].strip()
        if not text: continue
        section = f"[CHUNK: {item['chunk_id']}]\nDocument: {item['file_name']}\n{text}"
        if len('\n\n'.join(sections+[section])) > MAX_CONTEXT_CHARS: break
        sections.append(section)
        used.append({**{k:v for k,v in item.items() if k != 'text'}, 'text': text})
    if relations:
        for r in relations:
            if not r.get('source') or not r.get('target'): continue
            line = f"{r['source']} --[{r.get('predicate') or 'RELATED'}]--> {r['target']} (source_chunk: {r.get('chunk_id') or 'Unknown'})"
            block = 'KNOWLEDGE GRAPH RELATIONS (supplementary):\n'+'\n'.join(graph_lines+[line])
            if len(block)>RELATION_CHARS or len('\n\n'.join(sections+[block]))>MAX_CONTEXT_CHARS: continue
            graph_lines.append(line); used_rel.append(r)
        if graph_lines: sections.append('KNOWLEDGE GRAPH RELATIONS (supplementary):\n'+'\n'.join(graph_lines))
    return sections, used, used_rel


def answer(g, question, method, index, docs, mapping, driver):
    t = time.perf_counter()
    chosen, vector, graph, entities, relations, hypothetical, timings = retrieve(g, question, method, index, docs, mapping, driver)
    sections, used, used_rel = build_context(chosen, relations)
    context = '\n\n'.join(sections)
    start = time.perf_counter()
    # Same prompt and same LLM configuration for all three systems.
    response = g.llm.complete(_web_language_prompt(question, context or '(No retrieved evidence)')).text.strip()
    if not response: raise RuntimeError('Empty answer')
    timings['generation_s'] = time.perf_counter()-start
    return dict(response=response, retrieved_contexts=sections, retrieved_chunk_ids=[x['chunk_id'] for x in used],
                retrieved_chunks=used, candidate_vector_ids=[x['chunk_id'] for x in vector],
                candidate_graph_ids=[x['chunk_id'] for x in graph], entities=entities, relations_retrieved=relations,
                relations_used=used_rel, hypothetical_document=hypothetical, context_chars=len(context),
                retrieved_chunk_count=len(used), vector_count=len(vector), graph_count=len(graph),
                graph_used_count=sum(x['origin']=='Neo4j' for x in used), entity_count=len(entities),
                relation_count=len(relations), relation_used_count=len(used_rel),
                latency_s=time.perf_counter()-t, **timings)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--questions',type=Path,default=Path('data/evaluation/questions_to_review.csv')); p.add_argument('--outdir',type=Path,default=Path('data/evaluation/benchmark')); p.add_argument('--graph-file',type=Path); p.add_argument('--max-questions',type=int); p.add_argument('--status',action='store_true'); args=p.parse_args()
    questions=read_questions(args.questions); out=args.outdir; out.mkdir(parents=True,exist_ok=True)
    if args.max_questions is not None and args.max_questions<1: p.error('--max-questions must be positive')
    ids=list(questions)[:args.max_questions]; pred=out/'predictions.jsonl'; failures=out/'failures.jsonl'; manifest=out/'experiment_config.json'
    old=read_jsonl(pred); results={(r['question_id'],r['method']):r for r in old}
    if len(results)!=len(old): raise ValueError('Duplicate existing predictions')
    qhash={qid:digest(row['question'].strip()) for qid,row in questions.items()}
    for (qid,method),row in results.items():
        if method not in METHODS or qid not in questions or row.get('question_hash')!=qhash[qid]:
            raise ValueError('Existing predictions mismatch question text. Use a new --outdir when questions change.')
    todo=sum((qid,m) not in results for qid in ids for m in METHODS)
    print(f'Existing {len(results)}/{len(questions)*3}; selected {len(ids)*3-todo}/{len(ids)*3}; pending {todo}',flush=True)
    if args.status or not todo: return
    # Read-only graph and shared embedding/index load (no import of two additional model instances).
    from dotenv import load_dotenv
    root=Path.cwd(); load_dotenv(root/'.env'); path=find_graph(root,args.graph_file)
    g=load_graph(path)
    if not g.NEO4J_PASSWORD: raise RuntimeError('Missing NEO4J_PASSWORD in .env')
    index,docs,mapping=g.load_faiss()
    driver=g.GraphDatabase.driver(g.NEO4J_URI,auth=(g.NEO4J_USER,g.NEO4J_PASSWORD))
    try:
        driver.verify_connectivity()
        with driver.session(database=g.NEO4J_DATABASE) as session:
            graph_counts={}
            for name,cypher in [('chunks','MATCH (c:KGChunk) WHERE c.text IS NOT NULL RETURN count(c) AS n'),('entities','MATCH (e:KGEntity) RETURN count(e) AS n'),('relations','MATCH ()-[r:KG_RELATION]->() RETURN count(r) AS n')]:
                graph_counts[name]=session.run(cypher).single()['n']
        config={'protocol':'controlled_v1','questions_hash':digest(qhash),'question_count':len(questions),'llm':g.LLM_MODEL,'embedding':g.EMBEDDING_MODEL,'embedding_device':g.DEVICE,'ollama_num_gpu':g.OLLAMA_NUM_GPU,'temperature':0.1,'num_ctx':8192,'num_predict':700,'faiss_vectors':int(index.ntotal),'faiss_dim':int(index.d),'index_files_sha256':{n:file_hash(g.INDEX_DIR/n) for n in ('faiss.index','docstore.json','index_store.json')},'graph_counts':graph_counts,'graph_engine_sha256':file_hash(path),'runner_sha256':file_hash(Path(__file__)),'max_chunks':MAX_CHUNKS,'graph_seed_chunks':SEED_CHUNKS,'max_graph_chunks':GRAPH_CHUNKS,'max_chunk_chars':MAX_CHUNK_CHARS,'max_context_chars':MAX_CONTEXT_CHARS,'relation_chars':RELATION_CHARS,'max_entities':g.MAX_ENTITIES,'max_relations':g.MAX_RELATIONS,'answer_prompt':PROMPT,'hyde_prompt':HYDE_PROMPT,'method_order':'rotate each question','timing':'warm-up excluded; per-request elapsed wall time','platform':platform.platform(),'python':platform.python_version()}
        run_id=digest(config)
        if manifest.exists():
            previous=json.loads(manifest.read_text(encoding='utf-8'))
            if previous.get('run_id')!=run_id: raise RuntimeError('Benchmark configuration changed. Use a different --outdir; do not mix results.')
        elif results: raise RuntimeError('Missing manifest for existing predictions')
        else: atomic_text(manifest,json.dumps({'run_id':run_id,'created_utc':now(),**config},ensure_ascii=False,indent=2))
        if any(r.get('run_id')!=run_id for r in results.values()): raise RuntimeError('Mixed experiment IDs')
        print('Warm-up (not measured)...',flush=True)
        g.embed_model.get_query_embedding('Warm-up question'); g.llm.complete('Reply with OK only.')
        errors=read_jsonl(failures)
        for i,qid in enumerate(ids):
            question=questions[qid]['question'].strip()
            order=METHODS[i%3:]+METHODS[:i%3]
            for method in order:
                key=(qid,method)
                if key in results: continue
                print(f'[{len(results)+1}/{len(questions)*3}] {qid} {method}',flush=True)
                try:
                    result=answer(g,question,method,index,docs,mapping,driver)
                except Exception as exc:
                    errors.append(dict(question_id=qid,method=method,run_id=run_id,error=f'{type(exc).__name__}: {exc}',utc=now()))
                    save_jsonl(failures,errors); print('FAILED:',exc,flush=True); continue
                record=dict(question_id=qid,method=method,question=question,question_hash=qhash[qid],question_type=questions[qid].get('question_type',''),run_id=run_id,utc=now(),**result)
                # Only commit after successful prediction; errors are separate and retried next run.
                save_jsonl(pred,[*results.values(),record]); results[key]=record
                print(f"Saved {qid} {method}: {result['latency_s']:.2f}s, {result['retrieved_chunk_count']} chunks",flush=True)
    finally: driver.close()
    print(f'Completed {len(results)}/{len(questions)*3}. Rerun same command to retry missing pairs.')

if __name__=='__main__':
    try: main()
    except KeyboardInterrupt: print('\nStopped. Committed rows are safe. Rerun to resume.'); sys.exit(130)
