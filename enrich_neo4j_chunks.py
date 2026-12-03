
import os
import json
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase

# ==========================================
# 1. CẤU HÌNH
# ==========================================

load_dotenv()

CHUNKS_FILE = Path("data/chunks/chunks.jsonl")

NEO4J_URI = os.getenv(
    "NEO4J_URI", "bolt://127.0.0.1:7687"
)

NEO4J_USER = os.getenv(
    "NEO4J_USERNAME",
    os.getenv("NEO4J_USER", "neo4j")
)

NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

NEO4J_DATABASE = os.getenv(
    "NEO4J_DATABASE", "neo4j"
)

BATCH_SIZE = 500

# Chỉ MATCH, tuyệt đối không MERGE tạo chunk mới
CYPHER = """
UNWIND $rows AS row

MATCH (c:KGChunk {id: row.chunk_id})

SET c.text = row.text,
    c.file_name = row.file_name

RETURN count(c) AS updated
"""


# ==========================================
# 2. ĐỌC CHUNKS THEO BATCH
# ==========================================

def read_batches():

    batch = []

    with CHUNKS_FILE.open(
        "r", encoding="utf-8"
    ) as f:

        for line in f:

            if not line.strip():
                continue

            data = json.loads(line)

            cid = data.get("chunk_id")
            text = data.get("text")

            if not cid or not text:
                continue

            batch.append({
                "chunk_id": str(cid),
                "text": str(text),
                "file_name": str(
                    data.get("file_name") or ""
                )
            })

            if len(batch) >= BATCH_SIZE:
                yield batch
                batch = []

    if batch:
        yield batch


# ==========================================
# 3. CẬP NHẬT NEO4J
# ==========================================

def main():

    if not CHUNKS_FILE.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy: {CHUNKS_FILE}"
        )

    if not NEO4J_PASSWORD:
        raise ValueError(
            "Chưa có NEO4J_PASSWORD trong .env"
        )

    print(">>> Đang kết nối Neo4j...")

    driver = GraphDatabase.driver(
        NEO4J_URI,
        auth=(NEO4J_USER, NEO4J_PASSWORD)
    )

    total_read = 0
    total_updated = 0

    try:
        driver.verify_connectivity()

        print(">>> Kết nối thành công!")
        print(">>> Đang bổ sung văn bản...")

        for batch in read_batches():

            records, _, _ = driver.execute_query(
                CYPHER,
                rows=batch,
                database_=NEO4J_DATABASE
            )

            updated = records[0]["updated"]

            total_read += len(batch)
            total_updated += updated

            print(
                f"Đã đọc: {total_read} | "
                f"Đã cập nhật: {total_updated}",
                end="\r"
            )

        print("\n" + "=" * 50)
        print("HOÀN THÀNH")
        print("Tổng chunks đọc:", total_read)
        print("Số lượt cập nhật:", total_updated)
        print("=" * 50)

    finally:
        driver.close()


if __name__ == "__main__":
    main()
