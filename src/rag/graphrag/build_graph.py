import os
import json
import re
from pathlib import Path
from dotenv import load_dotenv
from tqdm import tqdm
from neo4j import GraphDatabase

from llama_index.llms.ollama import Ollama

# ====================== CẤU HÌNH ======================
load_dotenv()

CHUNKS_FILE = Path("data/chunks/chunks.jsonl")
PROGRESS_FILE = Path("data/indexes/graph_progress.json")   # lưu tiến độ
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "graphrag123")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

MAX_CHUNKS = 1000       # mục tiêu lần này

# ====================== LLM ======================
print(">>> Đang kết nối Qwen2.5-7B...")
llm = Ollama(
    model=LLM_MODEL,
    base_url=OLLAMA_BASE_URL,
    request_timeout=400.0,          # tăng timeout
    temperature=0.1,
    additional_kwargs={
        "num_gpu": 0,
        "num_ctx": 2048,
        "num_predict": 400,
    },
)

# ====================== PROMPT ======================
EXTRACT_PROMPT = """Trích xuất các thực thể và mối quan hệ quan trọng từ đoạn văn bản doanh nghiệp dưới đây.
Chỉ trả về JSON đúng định dạng, không giải thích:

{{
  "entities": [
    {{"name": "tên", "type": "Person/Organization/Policy/Process/Document/Other"}}
  ],
  "relations": [
    {{"source": "thực thể 1", "relation": "quan hệ", "target": "thực thể 2"}}
  ]
}}

Đoạn văn:
\"\"\"
{text}
\"\"\"
"""

# ====================== NEO4J ======================
def get_driver():
    return GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

def create_constraints(driver):
    with driver.session() as session:
        session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE")

def add_entity(tx, name, etype):
    tx.run(
        "MERGE (e:Entity {name: $name}) SET e.type = $etype",
        name=name, etype=etype
    )

def add_relation(tx, source, relation, target):
    tx.run(
        """
        MATCH (a:Entity {name: $source})
        MATCH (b:Entity {name: $target})
        MERGE (a)-[r:RELATED {type: $relation}]->(b)
        """,
        source=source, relation=relation, target=target
    )

def save_to_neo4j(driver, entities, relations):
    with driver.session() as session:
        for ent in entities:
            name = str(ent.get("name", "")).strip()
            etype = str(ent.get("type", "Other")).strip()
            if name:
                session.execute_write(add_entity, name, etype)

        for rel in relations:
            source = str(rel.get("source", "")).strip()
            relation = str(rel.get("relation", "")).strip()
            target = str(rel.get("target", "")).strip()
            if source and target and relation:
                session.execute_write(add_relation, source, relation, target)

# ====================== TIẾN ĐỘ ======================
def load_progress():
    if PROGRESS_FILE.exists():
        with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
            return set(json.load(f))
    return set()

def save_progress(done_ids):
    PROGRESS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
        json.dump(list(done_ids), f, ensure_ascii=False)

# ====================== PARSE JSON ======================
def parse_llm_json(text: str):
    text = text.strip()
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return {"entities": [], "relations": []}
    try:
        return json.loads(match.group())
    except Exception:
        return {"entities": [], "relations": []}

# ====================== LOAD CHUNKS ======================
def load_chunks(max_chunks: int = 300):
    chunks = []
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= max_chunks:
                break
            data = json.loads(line)
            chunks.append({
                "chunk_id": data["chunk_id"],
                "text": data["text"],
                "file_name": data.get("file_name", ""),
            })
    return chunks

# ====================== MAIN ======================
def main():
    print(f">>> Mục tiêu: {MAX_CHUNKS} chunks")
    chunks = load_chunks(MAX_CHUNKS)
    print(f">>> Đã load {len(chunks)} chunks")

    done_ids = load_progress()
    print(f">>> Đã xử lý trước đó: {len(done_ids)} chunks")

    driver = get_driver()
    create_constraints(driver)
    print(">>> Đã kết nối Neo4j")

    success = 0
    failed = 0
    skipped = 0

    for chunk in tqdm(chunks, desc="Extracting"):
        chunk_id = chunk["chunk_id"]

        if chunk_id in done_ids:
            skipped += 1
            continue

        try:
            # Chỉ lấy 600 ký tự đầu để giảm thời gian sinh
            text = chunk["text"][:600]
            prompt = EXTRACT_PROMPT.format(text=text)

            response = llm.complete(prompt)
            result = parse_llm_json(response.text)

            entities = result.get("entities", [])
            relations = result.get("relations", [])

            if entities or relations:
                save_to_neo4j(driver, entities, relations)
                success += 1
            else:
                failed += 1

            # Đánh dấu đã xử lý (kể cả khi không có entity)
            done_ids.add(chunk_id)
            save_progress(done_ids)

        except Exception as e:
            print(f"\n[Lỗi] {chunk_id}: {e}")
            failed += 1
            # Vẫn đánh dấu để không bị kẹt lại mãi
            done_ids.add(chunk_id)
            save_progress(done_ids)
            continue

    driver.close()

    print("\n" + "=" * 60)
    print("KẾT QUẢ")
    print(f"Thành công : {success}")
    print(f"Thất bại   : {failed}")
    print(f"Bỏ qua     : {skipped}")
    print(f"Tổng đã xử lý: {len(done_ids)}")
    print("=" * 60)

if __name__ == "__main__":
    main()