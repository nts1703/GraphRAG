
import os
import re
import json
import time
from pathlib import Path

import faiss
import numpy as np
import torch

from dotenv import load_dotenv
from neo4j import GraphDatabase

from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama


# ==========================================================
# 1. CẤU HÌNH
# ==========================================================

load_dotenv()

INDEX_DIR = (
    Path(os.getenv("DATA_INDEX_DIR", "data/indexes"))
    / "naive_faiss"
)

NEO4J_URI = os.getenv(
    "NEO4J_URI", "bolt://127.0.0.1:7687"
)

NEO4J_USER = os.getenv(
    "NEO4J_USERNAME",
    os.getenv("NEO4J_USER", "neo4j")
)

NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "BAAI/bge-m3"
)

LLM_MODEL = "qwen2.5:3b"

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL", "http://localhost:11434"
)
OLLAMA_NUM_GPU = int(os.getenv("OLLAMA_NUM_GPU", "-1"))

# Số chunks FAISS ban đầu
VECTOR_TOP_K = 8

# Số chunks đồ thị bổ sung tối đa
GRAPH_TOP_K = 4

# Giới hạn entities và relations
MAX_ENTITIES = 20
MAX_RELATIONS = 25

# Giới hạn nội dung đưa vào Qwen
MAX_CONTEXT_CHARS = 11000
MAX_CHUNK_CHARS = 1300


# ==========================================================
# 2. LOAD MODELS
# ==========================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(">>> Embedding device:", DEVICE)

print(">>> Đang tải BGE-M3...")

embed_model = HuggingFaceEmbedding(
    model_name=EMBEDDING_MODEL,
    device=DEVICE,
    embed_batch_size=4,
    trust_remote_code=True
)

print(">>> Đang kết nối Qwen2.5-7B...")

llm = Ollama(
    model=LLM_MODEL,
    base_url=OLLAMA_BASE_URL,
    request_timeout=400.0,
    temperature=0.1,
    additional_kwargs={
        "num_gpu": OLLAMA_NUM_GPU,
        "num_ctx": 8192,
        "num_predict": 700
    }
)


# ==========================================================
# 3. TẢI MAPPING TỪ INDEX_STORE.JSON
# ==========================================================

def find_nodes_mappings(data):
    found = []

    def walk(obj):
        if isinstance(obj, dict):
            mapping = obj.get("nodes_dict")

            if isinstance(mapping, dict):
                found.append(mapping)

            for value in obj.values():
                walk(value)

        elif isinstance(obj, list):
            for value in obj:
                walk(value)

        elif isinstance(obj, str):
            value = obj.strip()

            if value.startswith(("{", "[")):
                try:
                    walk(json.loads(value))
                except (ValueError, TypeError, RecursionError):
                    pass

    walk(data)

    return found


# ==========================================================
# 4. LOAD FAISS + DOCSTORE
# ==========================================================

def load_faiss():

    print(">>> Đang nạp FAISS...")

    faiss_path = INDEX_DIR / "faiss.index"
    docstore_path = INDEX_DIR / "docstore.json"
    mapping_path = INDEX_DIR / "index_store.json"

    for path in (faiss_path, docstore_path, mapping_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(
                f"Thiếu hoặc rỗng: {path}"
            )

    faiss_index = faiss.read_index(str(faiss_path))

    print(">>> FAISS vectors:", faiss_index.ntotal)

    print(">>> Đang nạp docstore...")

    docstore = SimpleDocumentStore.from_persist_path(
        str(docstore_path)
    )

    # Lấy danh sách nodes đúng một lần
    docs = docstore.docs

    print(">>> Docstore nodes:", len(docs))

    print(">>> Đang nạp mapping...")

    with mapping_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    candidates = find_nodes_mappings(data)

    valid = [
        m for m in candidates
        if len(m) == faiss_index.ntotal
        and all(
            str(i) in m
            for i in range(faiss_index.ntotal)
        )
    ]

    if len(valid) != 1:
        raise ValueError(
            "Không xác định được mapping FAISS duy nhất. "
            f"Candidates={len(candidates)}, valid={len(valid)}"
        )

    mapping = valid[0]

    # Kiểm tra IDs với set để tối ưu hiệu năng
    node_ids = set(docs.keys())

    missing = [
        node_id
        for node_id in mapping.values()
        if node_id not in node_ids
    ]

    if missing:
        raise ValueError(
            f"Mapping chứa node không tồn tại: {missing[:5]}"
        )

    print(">>> Mapping:", len(mapping))
    print(">>> Khôi phục FAISS thành công!")

    return faiss_index, docs, mapping


# ==========================================================
# 5. VECTOR RETRIEVAL
# ==========================================================

def vector_retrieve(question, faiss_index, docs, mapping):

    embedding = embed_model.get_query_embedding(question)

    vector = np.asarray(
        embedding,
        dtype=np.float32
    ).reshape(1, -1)

    if vector.shape[1] != faiss_index.d:
        raise ValueError("Embedding dimension không khớp")

    scores, indices = faiss_index.search(
        vector, VECTOR_TOP_K
    )

    results = []
    seen = set()

    for score, idx in zip(scores[0], indices[0]):

        if idx < 0:
            continue

        node_id = mapping.get(str(int(idx)))

        if node_id is None:
            raise ValueError(
                f"Không có mapping cho FAISS ID {idx}"
            )

        node = docs[node_id]

        meta = node.metadata or {}

        chunk_id = str(
            meta.get("chunk_id") or node.node_id
        )

        if chunk_id in seen:
            continue

        seen.add(chunk_id)

        results.append({
            "chunk_id": chunk_id,
            "file_name": meta.get("file_name", "Unknown"),
            "text": node.text,
            "score": float(score),
            "origin": "FAISS"
        })

    return results


# ==========================================================
# 6. TÁCH TỪ KHÓA
# ==========================================================

STOPWORDS = {
    "what", "which", "when", "where", "who", "why",
    "how", "the", "and", "are", "was", "were", "for",
    "from", "with", "into", "that", "this", "does",
    "did", "has", "have", "about", "their", "these",
    "your", "can", "could", "would", "should",
    "những", "được", "trong", "theo", "như", "nào",
    "của", "với", "cho", "các", "một", "tại",
    "đâu", "điều", "này", "là", "gì", "và",
    "hãy", "trình", "bày"
}


def extract_keywords(question):

    words = re.findall(
        r"[\wÀ-ỹ]+",
        question.lower(),
        flags=re.UNICODE
    )

    keywords = []

    for word in words:
        if len(word) < 4:
            continue

        if word in STOPWORDS:
            continue

        if word not in keywords:
            keywords.append(word)

    return keywords[:12]


# ==========================================================
# 7. NEO4J QUERY HELPER
# ==========================================================

def run_cypher(driver, query, **params):

    with driver.session(database=NEO4J_DATABASE) as session:
        result = session.run(query, **params)
        return [dict(record) for record in result]


# ==========================================================
# 8. TÌM ENTITIES TỪ VECTOR CHUNKS
# ==========================================================

def entities_from_chunks(driver, chunk_ids):

    if not chunk_ids:
        return []

    query = """
    MATCH (c:KGChunk)-[:MENTIONS]->(e:KGEntity)
    WHERE c.id IN $chunk_ids

    RETURN
        e.name AS name,
        count(DISTINCT c) AS frequency

    ORDER BY frequency DESC, name
    LIMIT $limit
    """

    return run_cypher(
        driver,
        query,
        chunk_ids=chunk_ids,
        limit=MAX_ENTITIES
    )


# ==========================================================
# 9. TÌM ENTITIES TRỰC TIẾP TỪ CÂU HỎI
# ==========================================================

def entities_from_question(driver, question):

    keywords = extract_keywords(question)

    if not keywords:
        return []

    query = """
    MATCH (e:KGEntity)

    WHERE any(
        keyword IN $keywords
        WHERE toLower(e.name) CONTAINS keyword
    )

    WITH e,
         size([
             keyword IN $keywords
             WHERE toLower(e.name) CONTAINS keyword
         ]) AS hits

    RETURN
        e.name AS name,
        hits

    ORDER BY hits DESC, size(e.name), e.name
    LIMIT $limit
    """

    return run_cypher(
        driver,
        query,
        keywords=keywords,
        limit=10
    )


# ==========================================================
# 10. TRUY XUẤT RELATIONS TỪ KNOWLEDGE GRAPH
# ==========================================================

def retrieve_relations(driver, entity_names, chunk_ids):

    if not entity_names and not chunk_ids:
        return []

    query = """
    MATCH (a:KGEntity)-[r:KG_RELATION]->(b:KGEntity)

    WHERE
        r.chunk_id IN $chunk_ids
        OR a.name IN $entity_names
        OR b.name IN $entity_names

    WITH a, r, b,
         CASE
             WHEN r.chunk_id IN $chunk_ids THEN 3
             ELSE 1
         END AS priority

    RETURN
        a.name AS source,
        r.predicate AS predicate,
        b.name AS target,
        r.chunk_id AS chunk_id

    ORDER BY priority DESC, source, target
    LIMIT $limit
    """

    return run_cypher(
        driver,
        query,
        entity_names=entity_names,
        chunk_ids=chunk_ids,
        limit=MAX_RELATIONS
    )


# ==========================================================
# 11. BỔ SUNG CHUNKS TỪ GRAPH
# ==========================================================

def retrieve_graph_chunks(
    driver,
    relations,
    existing_chunk_ids
):

    # Lấy các chunk nguồn của các quan hệ đã tìm được
    graph_ids = []

    for rel in relations:
        cid = rel.get("chunk_id")

        if cid and cid not in existing_chunk_ids:
            if cid not in graph_ids:
                graph_ids.append(cid)

        if len(graph_ids) >= GRAPH_TOP_K:
            break

    if not graph_ids:
        return []

    query = """
    MATCH (c:KGChunk)
    WHERE c.id IN $chunk_ids
      AND c.text IS NOT NULL

    RETURN
        c.id AS chunk_id,
        c.file_name AS file_name,
        c.text AS text
    """

    records = run_cypher(
        driver,
        query,
        chunk_ids=graph_ids
    )

    by_id = {
        r["chunk_id"]: r
        for r in records
    }

    results = []

    for cid in graph_ids:

        rec = by_id.get(cid)

        if not rec:
            continue

        results.append({
            "chunk_id": cid,
            "file_name": rec.get("file_name") or "Unknown",
            "text": rec.get("text") or "",
            "score": None,
            "origin": "Neo4j"
        })

    return results


# ==========================================================
# 12. HYBRID RETRIEVAL
# ==========================================================

def hybrid_retrieve(
    question,
    driver,
    faiss_index,
    docs,
    mapping
):

    print("\n>>> Bước 1: Vector retrieval...")

    vector_chunks = vector_retrieve(
        question,
        faiss_index,
        docs,
        mapping
    )

    vector_ids = [
        item["chunk_id"]
        for item in vector_chunks
    ]

    print(">>> Vector chunks:", len(vector_chunks))

    print(">>> Bước 2: Truy xuất entities...")

    matched_by_chunks = entities_from_chunks(
        driver, vector_ids
    )

    matched_by_question = entities_from_question(
        driver, question
    )

    # Ưu tiên entities khớp trực tiếp câu hỏi
    entity_names = []

    for item in matched_by_question + matched_by_chunks:

        name = item.get("name")

        if name and name not in entity_names:
            entity_names.append(name)

        if len(entity_names) >= MAX_ENTITIES:
            break

    print(">>> Entities:", len(entity_names))

    print(">>> Bước 3: Truy xuất quan hệ Neo4j...")

    relations = retrieve_relations(
        driver,
        entity_names,
        vector_ids
    )

    print(">>> Relations:", len(relations))

    print(">>> Bước 4: Lấy văn bản từ Graph...")

    graph_chunks = retrieve_graph_chunks(
        driver,
        relations,
        set(vector_ids)
    )

    print(">>> Graph chunks:", len(graph_chunks))

    # Hợp nhất các chunks, không lặp chunk_id
    merged = []
    seen = set()

    for item in vector_chunks + graph_chunks:

        cid = item["chunk_id"]

        if cid in seen:
            continue

        if not item["text"].strip():
            continue

        seen.add(cid)
        merged.append(item)

    return {
        "chunks": merged,
        "entities": entity_names,
        "relations": relations,
        "vector_count": len(vector_chunks),
        "graph_count": len(graph_chunks)
    }


# ==========================================================
# 13. TẠO CONTEXT CHO QWEN
# ==========================================================

def build_context(data):

    chunks = data["chunks"]
    relations = data["relations"]

    sections = []
    used_chunks = []

    # Phần 1: văn bản nguồn
    for item in chunks:

        if len(used_chunks) >= VECTOR_TOP_K + GRAPH_TOP_K:
            break

        cid = item["chunk_id"]
        file_name = item["file_name"]

        text = item["text"][:MAX_CHUNK_CHARS]

        section = (
            f"[CHUNK: {cid}]\n"
            f"Document: {file_name}\n"
            f"Source: {item['origin']}\n"
            f"Content:\n{text}\n"
        )

        current_length = sum(
            len(s) for s in sections
        )

        # Dành chỗ cho một số quan hệ đồ thị
        if current_length + len(section) > MAX_CONTEXT_CHARS - 2300:
            break

        sections.append(section)
        used_chunks.append(item)

    # Phần 2: relations
    graph_lines = []

    for rel in relations:

        source = rel.get("source") or ""
        predicate = rel.get("predicate") or "RELATED"
        target = rel.get("target") or ""
        cid = rel.get("chunk_id") or "Unknown"

        if not source or not target:
            continue

        graph_lines.append(
            f"- {source} --[{predicate}]--> {target} "
            f"(source_chunk: {cid})"
        )

    relation_text = "\n".join(graph_lines)

    combined = (
        "===== SOURCE DOCUMENTS =====\n\n"
        + "\n".join(sections)
        + "\n===== KNOWLEDGE GRAPH RELATIONS =====\n\n"
        + relation_text
    )

    return combined[:MAX_CONTEXT_CHARS], used_chunks


# ==========================================================
# 14. PROMPT HỎI ĐÁP
# ==========================================================

ANSWER_PROMPT = """
You are a question-answering assistant for an enterprise
knowledge repository.

Answer the user's question using ONLY the provided evidence.

The evidence contains:
1. Source document chunks retrieved using BGE-M3 and FAISS.
2. Knowledge graph relations retrieved from Neo4j.

Rules:
- Give a precise, factual answer.
- Do not invent facts.
- Use source documents as the primary evidence.
- Graph relations are supplementary evidence.
- Do not treat an unsupported graph relation as proven.
- If the evidence is insufficient, state that clearly.
- Cite supporting chunk IDs using [chunk_id].
- Answer in the same language as the user's question.

EVIDENCE:
{context}

USER QUESTION:
{question}

ANSWER:
"""


# ==========================================================
# 15. HIỂN THỊ NGUỒN
# ==========================================================

def print_sources(chunks, relations):

    print("\n" + "-" * 60)
    print("NGUỒN VĂN BẢN ĐÃ ĐƯA VÀO QWEN")
    print("-" * 60)

    for i, item in enumerate(chunks, 1):

        score = item.get("score")

        score_text = (
            f"{score:.4f}"
            if score is not None
            else "N/A"
        )

        print(
            f"[{i}] {item['file_name']}\n"
            f"    Chunk ID: {item['chunk_id']}\n"
            f"    Nguồn: {item['origin']}\n"
            f"    Score: {score_text}"
        )

    print("\nQUAN HỆ TRI THỨC THAM KHẢO:")

    for rel in relations[:10]:

        print(
            f"  {rel['source']} "
            f"--[{rel['predicate']}]--> "
            f"{rel['target']}"
        )


# ==========================================================
# 16. MAIN
# ==========================================================

def main():

    if not NEO4J_PASSWORD:
        raise ValueError(
            "Thiếu NEO4J_PASSWORD trong file .env"
        )

    # Load FAISS một lần
    faiss_index, docs, mapping = load_faiss()

    # Kết nối Neo4j
    print(">>> Đang kết nối Neo4j...")

    driver = GraphDatabase.driver(
        NEO4J_URI,
        auth=(NEO4J_USER, NEO4J_PASSWORD)
    )

    try:
        driver.verify_connectivity()

        print(">>> Kết nối Neo4j thành công!")

        print("\n" + "=" * 65)
        print("HYBRID GRAPHRAG - SẴN SÀNG HỎI ĐÁP")
        print("BGE-M3 + FAISS + NEO4J + QWEN2.5-7B")
        print("Gõ 'exit' hoặc 'quit' để thoát")
        print("=" * 65)

        while True:

            try:
                question = input("\nCâu hỏi: ").strip()

            except (KeyboardInterrupt, EOFError):
                break

            if question.lower() in {"exit", "quit", "q"}:
                break

            if not question:
                continue

            start = time.perf_counter()

            try:

                # 1. Hybrid retrieval
                data = hybrid_retrieve(
                    question,
                    driver,
                    faiss_index,
                    docs,
                    mapping
                )

                # 2. Xây dựng context
                context, used_chunks = build_context(data)

                if not used_chunks and not data["relations"]:
                    print(
                        "\nKhông tìm thấy chứng cứ phù hợp."
                    )
                    continue

                # 3. Gọi Qwen2.5-7B
                print(
                    "\n>>> Đang sinh câu trả lời bằng Qwen..."
                )

                prompt = ANSWER_PROMPT.format(
                    context=context,
                    question=question
                )

                response = llm.complete(prompt)

                elapsed = time.perf_counter() - start

                # 4. Hiển thị câu trả lời
                print("\n" + "=" * 65)
                print("CÂU TRẢ LỜI - HYBRID GRAPHRAG")
                print("=" * 65)

                print(response.text.strip())

                # 5. Hiển thị nguồn
                print_sources(
                    used_chunks,
                    data["relations"]
                )

                print(
                    f"\nThời gian xử lý: {elapsed:.2f} giây"
                )

                print(
                    f"Vector chunks: {data['vector_count']} | "
                    f"Graph chunks: {data['graph_count']} | "
                    f"Relations: {len(data['relations'])}"
                )

            except Exception as exc:

                print(
                    "\nLỗi truy vấn:",
                    type(exc).__name__,
                    str(exc)
                )

    finally:
        driver.close()

    print("\nĐã thoát GraphRAG.")


if __name__ == "__main__":
    main()
