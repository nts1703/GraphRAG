
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tiếp tục bộ câu hỏi RAGAS từ CSV đã có, CHỈ bổ sung synthesis.

Windows / GraphRAG:
    python src/evaluation/create_ragas_groundtruth.py --mode inspect
    python src/evaluation/create_ragas_groundtruth.py --mode complete-synthesis
    python src/evaluation/create_ragas_groundtruth.py --mode export

- CSV là nguồn chính: không sinh lại hay ghi đè câu đã có.
- Neo4j cung cấp KGChunk.text và quan hệ có provenance.
- Ollama Qwen tạo câu hỏi/đáp án + bước kiểm tra riêng.
- Từng câu mới được ghi ngay vào JSONL VÀ CSV, có thể chạy tiếp.
- verified=no cho mọi câu mới, cần người kiểm tra trước khi chấm RAGAS.
"""

import argparse
import csv
import itertools
import json
import os
import random
import re
import shutil
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

BASE_COLUMNS = [
    "question_id", "question_type", "question", "reference",
    "source_chunk_ids", "source_documents", "evidence_quotes",
    "evidence_text", "auto_check", "verified", "review_note",
]
EXTRA_COLUMNS = [
    "review_status", "quality_flags", "original_question",
    "original_reference", "original_question_type",
]
BANNED_ENTITIES = {
    "company", "the company", "companies", "directors", "director", "the board",
    "board", "board of directors", "employee", "employees", "shareholders",
    "shareholder", "document", "data", "business", "committee", "person",
    "persons", "meeting", "information", "process", "policy", "organization",
    "government", "management", "financial", "performance", "system",
}
TOPIC_ANCHORS = [
    "risk management", "copyright", "fair use", "artificial intelligence",
    "AI risk management", "training data", "human rights", "corporate governance",
    "internal control", "privacy policy", "data protection", "transparency",
    "risk assessment", "intellectual property", "audit committee",
    "compliance", "machine learning", "fairness", "stakeholders",
    "model evaluation", "NIST", "Hugging Face", "responsible AI", "safety",
]


def normalized(value):
    value = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return re.sub(r"\s+", " ", value).strip()


def stamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def read_review(path):
    if not path.exists():
        return [], list(BASE_COLUMNS + EXTRA_COLUMNS)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = list(reader.fieldnames or [])
    ids = [r.get("question_id", "") for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Trùng question_id trong CSV, cần kiểm tra trước khi chạy!")
    for c in BASE_COLUMNS + EXTRA_COLUMNS:
        if c not in fields:
            fields.append(c)
    return rows, fields


def read_jsonl(path):
    if not path.exists():
        return []
    result = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if isinstance(rec, dict):
                    result.append(rec)
            except json.JSONDecodeError:
                print(f"[CẢNH BÁO] JSONL lỗi dòng {i}; bỏ qua.")
    return result


def clean_audit_row(row):
    out = {k: row.get(k, "") for k in BASE_COLUMNS + EXTRA_COLUMNS}
    for k in ("source_chunk_ids", "source_documents", "evidence_quotes"):
        if isinstance(out[k], list):
            separator = " | " if k == "evidence_quotes" else ";"
            out[k] = separator.join(str(v) for v in out[k])
    out["verified"] = "no"
    out["review_status"] = "REVIEW_REQUIRED"
    out["quality_flags"] = "AUTO_GENERATED;HUMAN_CHECK_REQUIRED"
    return out


def atomic_write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def sync_existing(review_path, audit_path):
    """CSV có quyền ưu tiên; chỉ nhập thêm ID mới từ JSONL, không sửa dòng cũ."""
    rows, columns = read_review(review_path)
    by_id = {r["question_id"]: r for r in rows}
    added = 0
    for record in read_jsonl(audit_path):
        qid = record.get("question_id")
        if not qid or qid in by_id:
            continue
        row = clean_audit_row(record)
        rows.append(row)
        by_id[qid] = row
        added += 1
    if added:
        atomic_write_csv(review_path, rows, columns)
        print(f"[ĐỒNG BỘ] Đã phục hồi {added} câu mới từ JSONL vào CSV.")
    return rows, columns


def get_ids(row):
    src = row.get("source_chunk_ids", "")
    if isinstance(src, list):
        return tuple(str(s) for s in src)
    return tuple(v.strip() for v in str(src).split(";") if v.strip())


def counts(rows):
    return Counter(r.get("question_type") for r in rows)


def next_id(rows):
    ids = [int(m.group(1)) for r in rows
           if (m := re.fullmatch(r"Q(\d+)", r.get("question_id", "")))]
    return max(ids, default=0) + 1


def open_neo4j():
    try:
        from neo4j import GraphDatabase
    except ImportError as exc:
        raise RuntimeError("Cài neo4j: python -m pip install neo4j") from exc
    passwd = os.getenv("NEO4J_PASSWORD")
    if not passwd:
        raise RuntimeError(".env thiếu NEO4J_PASSWORD")
    driver = GraphDatabase.driver(
        os.getenv("NEO4J_URI", "bolt://127.0.0.1:7687"),
        auth=(os.getenv("NEO4J_USERNAME") or os.getenv("NEO4J_USER", "neo4j"), passwd),
    )
    driver.verify_connectivity()
    return driver


def neo4j_data():
    chunks = {}
    edges = []
    driver = open_neo4j()
    try:
        with driver.session(database=os.getenv("NEO4J_DATABASE", "neo4j")) as s:
            for r in s.run("""
                MATCH (c:KGChunk)
                WHERE c.id IS NOT NULL AND c.text IS NOT NULL
                  AND trim(c.text) <> ''
                RETURN c.id AS id, c.text AS text, c.file_name AS document
            """):
                chunks[str(r["id"])] = {
                    "text": str(r["text"]), "document": str(r["document"] or "")
                }
            for r in s.run("""
                MATCH (a:KGEntity)-[e:KG_RELATION]->(b:KGEntity)
                WHERE e.chunk_id IS NOT NULL
                RETURN a.name AS a, b.name AS b,
                       e.predicate AS predicate, e.chunk_id AS cid
            """):
                row = dict(r)
                if (row["cid"] in chunks and row["a"] and row["b"]):
                    edges.append(row)
    finally:
        driver.close()
    return chunks, edges


def readable_english(text):
    if any(c in text for c in ("ǰ", "�", "ķ", "ĵ", "ų")):
        return False
    words = re.findall(r"[A-Za-z]{2,}", text)
    if len(words) < 75:
        return False
    other = sum(1 for c in text if c.isalpha() and not c.isascii())
    total = sum(1 for c in text if c.isalpha())
    if total and other / total > 0.15:
        return False
    common = sum(w.lower() in {"the", "and", "for", "with", "from", "that", "are", "this", "their", "shall", "will"} for w in words)
    return common >= 7


def token_set(text):
    return set(re.findall(r"[a-z]{4,}", text.lower()))


def overlap(a, b):
    x, y = token_set(a[:2200]), token_set(b[:2200])
    return len(x & y) / len(x | y) if x and y else 0.0


def excerpt(text, anchor, max_chars=2550):
    pos = normalized(text).find(normalized(anchor))
    # Casefold+NFKC index is sufficiently close for English-only excerpts.
    start = max(0, pos - 300) if pos >= 0 else 0
    return text[start:start + max_chars].strip()


def synthesis_pool(chunks, edges, seed=42):
    """Ưu tiên 3 văn bản khác nhau cùng chủ đề; nếu cần dùng 3 chunks khác nhau."""
    rng = random.Random(seed)
    good = {cid: row for cid, row in chunks.items() if readable_english(row["text"])}
    by_anchor = defaultdict(set)

    for e in edges:
        cid = str(e["cid"])
        if cid not in good:
            continue
        for name in (e["a"], e["b"]):
            value = normalized(name)
            if (len(value) < 5 or len(value) > 70 or value in BANNED_ENTITIES
                    or not re.search(r"[a-z]{4,}", value)
                    or any(ord(c) > 127 for c in value)):
                continue
            if value in normalized(good[cid]["text"]):
                by_anchor[value].add(cid)

    for term in TOPIC_ANCHORS:
        key = normalized(term)
        for cid, r in good.items():
            if key in normalized(r["text"]):
                by_anchor[key].add(cid)

    candidates = []
    seen = set()
    for anchor, cids in by_anchor.items():
        if len(cids) < 3:
            continue
        # Avoid anchors with hundreds of unrelated sources (e.g. generic words).
        ids = sorted(cids)
        rng.shuffle(ids)
        ids = ids[:24]
        triples = list(itertools.combinations(ids, 3))
        rng.shuffle(triples)
        accepted_this_anchor = 0
        for chosen in triples:
            if accepted_this_anchor >= 14:
                break
            docs = {good[cid]["document"] for cid in chosen}
            if not all(good[cid]["document"] for cid in chosen):
                continue
            if any(overlap(good[x]["text"], good[y]["text"]) > .62
                   for x, y in itertools.combinations(chosen, 2)):
                continue
            key = tuple(sorted(chosen))
            if key in seen:
                continue
            seen.add(key)
            accepted_this_anchor += 1
            candidates.append((len(docs), anchor, chosen))

    # Randomize separately within cross-document and same-document cases.
    cross = [c for c in candidates if c[0] == 3]
    mixed = [c for c in candidates if c[0] == 2]
    single = [c for c in candidates if c[0] == 1]
    rng.shuffle(cross)
    rng.shuffle(mixed)
    rng.shuffle(single)
    # Interleave pools: trying only cross-document triplets may waste many
    # local Qwen calls when documents concern unrelated organizations.
    queues = (cross, mixed, single)
    positions = [0, 0, 0]
    combined = []
    while any(positions[i] < len(queues[i]) for i in range(3)):
        for i in (0, 0, 1, 2):
            if positions[i] < len(queues[i]):
                combined.append(queues[i][positions[i]])
                positions[i] += 1
    return combined


def build_context(chunks, ids, anchor):
    pieces = []
    extracts = {}
    for cid in ids:
        row = chunks[cid]
        part = excerpt(row["text"], anchor)
        extracts[cid] = part
        pieces.append(f"[CHUNK_ID: {cid}]\n[DOCUMENT: {row['document']}]\n{part}")
    return "\n\n".join(pieces), extracts


SYSTEM_GENERATE = """You are creating a high-quality, source-grounded academic benchmark.
Generate exactly ONE English synthesis question requiring THREE distinct supplied chunks.
Return ONLY one JSON object of this form:
{
  "question": "one precise, natural English question",
  "reference": "complete but concise English answer, explicitly combining all 3 sources",
  "evidence": [
    {"chunk_id": "ID of chunk 1", "quote": "literal 15-200 char quote from chunk 1"},
    {"chunk_id": "ID of chunk 2", "quote": "literal 15-200 char quote from chunk 2"},
    {"chunk_id": "ID of chunk 3", "quote": "literal 15-200 char quote from chunk 3"}
  ]
}
Hard constraints:
- Ask about a meaningful relationship, synthesis, or comparison across THREE sources.
- Each of the three sources must contribute a DISTINCT fact necessary to answer.
- Do not invent claims or assume different companies are the same company.
- If sources cover different organizations, explicitly compare them without conflating them.
- Do not ask a question answerable from only one or two sources.
- Quotes must be literal text copied from the displayed excerpt for the given chunk ID.
- Do not include chunk IDs or invented document labels in the question.
- Do not just concatenate three unrelated facts to pass the check.
- Avoid Thai, Indonesian, Chinese and broken PDF encoding in answers.
If you cannot make a valid three-source question, return
{"question":"", "reference":"", "evidence":[]}.
"""

SYSTEM_CHECK = """Act as a strict second-stage evidence checker for a RAG benchmark.
Return JSON only:
{"supported":true,"needs_all_sources":true,"same_topic":true,"reason":"brief reason"}
Set supported=true only if the proposed answer's factual claims are supported by the supplied chunks.
Set needs_all_sources=true only when EACH of the three sources contributes essential nonredundant information.
Set same_topic=true only if the question is coherent (not 3 unrelated facts) and does not mix organizations.
Otherwise set false. Do not trust the generator's evidence quotes without comparison.
"""


def ollama_json(system, user, num_predict=900, timeout=420):
    url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/") + "/api/chat"
    model = os.getenv("LLM_MODEL", "qwen2.5:7b")
    payload = {
        "model": model, "stream": False, "format": "json", "keep_alive": "20m",
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "options": {"temperature": 0.1, "num_ctx": 8192, "num_predict": num_predict},
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last = None
    for attempt in range(2):
        try:
            request = Request(url, data=data,
                              headers={"Content-Type": "application/json"}, method="POST")
            with urlopen(request, timeout=timeout) as response:
                raw = json.loads(response.read().decode("utf-8"))
            content = str(raw.get("message", {}).get("content", "")).strip()
            if content.startswith("```"):
                content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content).strip()
            result = json.loads(content)
            if not isinstance(result, dict):
                raise ValueError("LLM did not return JSON object")
            return result
        except (HTTPError, URLError, OSError, ValueError, json.JSONDecodeError) as exc:
            last = exc
            if attempt == 0:
                time.sleep(2)
    raise RuntimeError(f"Ollama failed after retry: {last}")


def english_response_ok(text):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    return sum(c.isascii() for c in letters) / len(letters) > .97


def validate_generated(obj, extracts, existing_questions):
    question = str(obj.get("question") or "").strip()
    answer = str(obj.get("reference") or "").strip()
    evidence = obj.get("evidence")
    if len(question) < 35 or len(answer) < 65:
        return None, "question/answer missing or too short"
    if not english_response_ok(question + answer):
        return None, "non-English question or reference"
    if normalized(question) in existing_questions:
        return None, "exact duplicate question"
    if any(normalized(question)[:90] == q[:90] for q in existing_questions):
        return None, "near-duplicate question prefix"
    if not isinstance(evidence, list) or len(evidence) != 3:
        return None, "expected 3 evidence objects"
    by_id = {}
    for item in evidence:
        if not isinstance(item, dict):
            return None, "invalid evidence entry"
        cid, quote = str(item.get("chunk_id") or ""), str(item.get("quote") or "").strip()
        if cid not in extracts or cid in by_id:
            return None, "invalid/duplicated chunk ID"
        if len(quote) < 15 or len(quote) > 240:
            return None, "quote length outside 15..240"
        if normalized(quote) not in normalized(extracts[cid]):
            return None, f"quote not present in displayed excerpt: {cid}"
        by_id[cid] = quote
    if set(by_id) != set(extracts):
        return None, "not all 3 chunks cited"
    return by_id, "ok"


def append_jsonl(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_tried(path):
    return {tuple(r.get("chunks", [])) for r in read_jsonl(path) if r.get("chunks")}


def run_completion(args, outdir):
    review = outdir / "questions_to_review.csv"
    audit = outdir / "question_candidates.jsonl"
    attempts_file = outdir / "synthesis_attempts.jsonl"
    rows, columns = sync_existing(review, audit)
    if not rows:
        raise RuntimeError("Không tìm thấy 71 câu cũ. Hãy chép CSV đã sửa vào data/evaluation/questions_to_review.csv trước!")
    have = counts(rows)
    print(f"[HIỆN CÓ] {len(rows)} câu; synthesis = {have['synthesis']}/{args.target_synthesis}")
    if have["synthesis"] >= args.target_synthesis:
        print("Đã đủ synthesis, KHÔNG gọi Qwen và KHÔNG thay đổi các câu cũ.")
        return
    print("[KẾT NỐI] Đọc KGChunk + quan hệ có nguồn từ Neo4j...")
    chunks, edges = neo4j_data()
    pool = synthesis_pool(chunks, edges, args.seed)
    print(f"[DỮ LIỆU] {len(chunks)} chunks, {len(edges)} relations, {len(pool)} nhóm 3 chunks ứng viên")
    tried = load_tried(attempts_file)
    used_sets = {tuple(sorted(get_ids(row))) for row in rows if row.get("question_type") == "synthesis"}
    questions = {normalized(row.get("question")) for row in rows}
    remaining = args.target_synthesis - have["synthesis"]
    print(f"[MỤC TIÊU] Chỉ sinh tiếp {remaining} câu synthesis; không sinh lại câu cũ.")

    # A one-time safety copy of review data; never replace existing backup.
    backup = review.with_name("questions_to_review_before_completion.csv")
    if not backup.exists():
        shutil.copy2(review, backup)
        print("[SAO LƯU]", backup)

    ntries = 0
    qid = next_id(rows)
    for distinct_docs, anchor, cids in pool:
        if have["synthesis"] >= args.target_synthesis or ntries >= args.max_attempts:
            break
        key = tuple(sorted(cids))
        if key in tried or key in used_sets:
            continue
        ntries += 1
        context, extracts = build_context(chunks, cids, anchor)
        prompt = (
            f"Shared topic/entity: {anchor}\n"
            f"Source documents: {distinct_docs} distinct PDFs\n"
            "Write a 3-source synthesis QUESTION, ANSWER, and exact quoted evidence.\n\n"
            + context
        )
        reason = ""
        try:
            obj = ollama_json(SYSTEM_GENERATE, prompt)
            quotes, reason = validate_generated(obj, extracts, questions)
            if quotes is None:
                print(f"[THỬ {ntries}] Bỏ qua: {reason}", flush=True)
                continue
            # Second-stage model check, not a substitute for human review.
            check = ollama_json(
                SYSTEM_CHECK,
                f"TOPIC: {anchor}\nQUESTION: {obj['question']}\n"
                f"ANSWER: {obj['reference']}\nEVIDENCE:\n{context}",
                num_predict=270,
            )
            if not all(check.get(x) is True for x in
                       ("supported", "needs_all_sources", "same_topic")):
                reason = "second-stage check failed: " + str(check.get("reason", ""))
                print(f"[THỬ {ntries}] Bỏ qua: {reason}", flush=True)
                continue
            new = {
                "question_id": f"Q{qid:03d}", "question_type": "synthesis",
                "question": str(obj["question"]).strip(),
                "reference": str(obj["reference"]).strip(),
                "source_chunk_ids": list(cids),
                "source_documents": [chunks[cid]["document"] for cid in cids],
                "evidence_quotes": [quotes[cid] for cid in cids],
                "evidence_text": context, "auto_check": str(check.get("reason", "")),
                "verified": "no", "review_note": (
                    "AUTO GENERATED; verify factual claims and whether all 3 chunks are essential."
                ),
                "review_status": "REVIEW_REQUIRED",
                "quality_flags": "NEW_SYNTHESIS;HUMAN_CHECK_REQUIRED",
            }
            # First commit audit (recovery), then CSV. Both are append-only logically.
            append_jsonl(audit, new)
            rows.append(clean_audit_row(new))
            # Additional note/status from new record, not inherited from old CSV.
            rows[-1]["review_note"] = new["review_note"]
            rows[-1]["quality_flags"] = new["quality_flags"]
            atomic_write_csv(review, rows, columns)
            have["synthesis"] += 1
            questions.add(normalized(new["question"]))
            used_sets.add(key)
            print(f"[ĐÃ LƯU Q{qid:03d}] synthesis {have['synthesis']}/{args.target_synthesis}: "
                  f"{new['question']}", flush=True)
            qid += 1
            reason = "accepted"
        except KeyboardInterrupt:
            print("\nĐã ngắt; các câu được chấp nhận trước đó đã lưu trong CSV/JSONL.")
            raise
        except Exception as exc:
            reason = f"error: {type(exc).__name__}: {exc}"
            print(f"[THỬ {ntries}] {reason}", flush=True)
        finally:
            # Prevent repeated expensive Qwen calls for rejected triplets on rerun.
            append_jsonl(attempts_file, {
                "chunks": list(key), "topic": anchor, "result": reason,
            })
            tried.add(key)

    print("\n" + "=" * 60)
    print("TỔNG CSV:", len(rows), "câu; synthesis:", have["synthesis"], "/", args.target_synthesis)
    print("Mới thử trong lượt này:", ntries)
    print("CSV:", review)
    print("JSONL:", audit)
    if have["synthesis"] < args.target_synthesis:
        print("CHƯA ĐỦ: Hãy chạy lại --mode complete-synthesis --seed 43 ")
        print("hoặc tăng --max-attempts 200; chương trình sẽ KHÔNG sinh lại câu cũ.")
    print("TẤT CẢ CÂU MỚI: verified=no — PHẢI DUYỆT THỦ CÔNG.")


def run_export(outdir):
    review = outdir / "questions_to_review.csv"
    rows, cols = read_review(review)
    if not rows:
        raise FileNotFoundError(f"Chưa có file: {review}")
    chosen = []
    for row in rows:
        ok = normalized(row.get("verified")) in ("yes", "true", "1")
        if not ok:
            continue
        if row.get("review_status") == "REPLACE_REQUIRED":
            raise ValueError(f"Không thể xuất câu cần thay thế: {row.get('question_id')}")
        if not row.get("question", "").strip() or not row.get("reference", "").strip():
            raise ValueError(f"Thiếu question/reference: {row.get('question_id')}")
        if not get_ids(row):
            raise ValueError(f"Thiếu nguồn: {row.get('question_id')}")
        chosen.append(row)
    output_csv = outdir / "test_questions.csv"
    output_jsonl = outdir / "test_questions.jsonl"
    atomic_write_csv(output_csv, chosen, cols)
    with output_jsonl.open("w", encoding="utf-8") as f:
        for row in chosen:
            record = dict(row)
            record["source_chunk_ids"] = list(get_ids(row))
            record["source_documents"] = [v.strip() for v in
                                          row.get("source_documents", "").split(";") if v.strip()]
            record["verified"] = True
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print("Verified rows:", len(chosen), "(of", len(rows), "candidates)")
    print("RAGAS CSV:", output_csv)
    print("RAGAS JSONL:", output_jsonl)
    if len(chosen) < 80:
        print("Chưa đủ 80 câu đã được người kiểm chứng; KHÔNG nên chấm final benchmark.")


def run_inspect(outdir, args):
    rows, _ = sync_existing(outdir / "questions_to_review.csv",
                            outdir / "question_candidates.jsonl")
    print("CSV:", len(rows), "rows. Types:", dict(counts(rows)))
    chunks, edges = neo4j_data()
    pool = synthesis_pool(chunks, edges, args.seed)
    print("Neo4j chunks:", len(chunks), "relations:", len(edges))
    print("Synthesis candidate 3-chunk groups:", len(pool))
    print("Cross-document:", sum(x[0] == 3 for x in pool))
    print("2-document:", sum(x[0] == 2 for x in pool))
    print("Single-document:", sum(x[0] == 1 for x in pool))
    print("Synthesis remaining:", max(0, args.target_synthesis - counts(rows)["synthesis"]))


def main():
    parser = argparse.ArgumentParser(description="Resume synthesis generation without regenerating old 71 questions")
    parser.add_argument("--mode", choices=("inspect", "complete-synthesis", "generate", "sync", "export"),
                        default="complete-synthesis")
    parser.add_argument("--outdir", type=Path, default=None)
    parser.add_argument("--target-synthesis", type=int, default=10)
    parser.add_argument("--max-attempts", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    # Expected path: GRAPH_RAG/src/evaluation/create_ragas_groundtruth.py
    project_root = Path(__file__).resolve().parents[2]
    try:
        from dotenv import load_dotenv
        load_dotenv(project_root / ".env")
    except ImportError:
        print("Chưa cài python-dotenv; sẽ dùng biến môi trường có sẵn.")
    outdir = args.outdir if args.outdir is not None else project_root / "data" / "evaluation"
    if not outdir.is_absolute():
        outdir = project_root / outdir
    outdir.mkdir(parents=True, exist_ok=True)
    print("Project:", project_root)
    print("Data:", outdir)
    if args.mode == "export":
        run_export(outdir)
    elif args.mode == "sync":
        rows, _ = sync_existing(outdir / "questions_to_review.csv",
                                 outdir / "question_candidates.jsonl")
        print("Đồng bộ xong:", len(rows), "câu", dict(counts(rows)))
    elif args.mode == "inspect":
        run_inspect(outdir, args)
    else:
        run_completion(args, outdir)


if __name__ == "__main__":
    main()
