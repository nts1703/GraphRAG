import json
from pathlib import Path
from dotenv import load_dotenv
import os
from tqdm import tqdm
from neo4j import GraphDatabase

load_dotenv()

TRIPLETS_FILE = Path("data/indexes/extracted_triplets_final.jsonl")
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "graphrag123")

def get_driver():
    return GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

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

def main():
    if not TRIPLETS_FILE.exists():
        raise FileNotFoundError(f"Không tìm thấy file: {TRIPLETS_FILE}")

    driver = get_driver()
    print(">>> Đã kết nối Neo4j")

    # Tạo constraint nếu chưa có
    with driver.session() as session:
        session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE")

    total_entities = 0
    total_relations = 0
    total_chunks = 0

    with open(TRIPLETS_FILE, "r", encoding="utf-8") as f:
        lines = f.readlines()

    print(f">>> Đang import {len(lines)} chunks...")

    with driver.session() as session:
        for line in tqdm(lines, desc="Importing"):
            data = json.loads(line)
            total_chunks += 1

            entities = data.get("entities", [])
            relations = data.get("relations", [])

            for ent in entities:
                name = str(ent.get("name", "")).strip()
                etype = str(ent.get("type", "Other")).strip()
                if name:
                    session.execute_write(add_entity, name, etype)
                    total_entities += 1

            for rel in relations:
                source = str(rel.get("source", "")).strip()
                relation = str(rel.get("relation", "")).strip()
                target = str(rel.get("target", "")).strip()
                if source and target and relation:
                    session.execute_write(add_relation, source, relation, target)
                    total_relations += 1

    driver.close()

    print("\n" + "="*50)
    print("IMPORT HOÀN TẤT")
    print(f"Số chunks đã import : {total_chunks}")
    print(f"Số entity đã ghi    : {total_entities}")
    print(f"Số relation đã ghi  : {total_relations}")
    print("="*50)
    print("Bạn có thể kiểm tra lại bằng Neo4j Browser:")
    print("  MATCH (n:Entity) RETURN count(n)")
    print("  MATCH ()-[r:RELATED]->() RETURN count(r)")

if __name__ == "__main__":
    main()