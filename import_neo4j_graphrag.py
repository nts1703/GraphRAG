"""Import GraphRAG JSONL (last chunk_id wins) into a local Neo4j database.

Setup on Windows:
    pip install neo4j python-dotenv
    python import_neo4j_graphrag.py --input extracted_triplets_final.jsonl

Read credentials from .env in current working directory, or environment:
    NEO4J_URI=bolt://127.0.0.1:7687
    NEO4J_USERNAME=neo4j
    NEO4J_PASSWORD=your-password
    NEO4J_DATABASE=neo4j

Does not delete existing Neo4j data. Uses MERGE to avoid duplicates on reruns.
"""
import argparse
import json
import os
from pathlib import Path
from neo4j import GraphDatabase
from dotenv import load_dotenv

QUERY_CONSTRAINT_ENTITY = "CREATE CONSTRAINT graphrag_entity_key IF NOT EXISTS FOR (e:KGEntity) REQUIRE e.key IS UNIQUE"
QUERY_CONSTRAINT_CHUNK = "CREATE CONSTRAINT graphrag_chunk_id IF NOT EXISTS FOR (c:KGChunk) REQUIRE c.id IS UNIQUE"
QUERY_ENTITIES = """
UNWIND $rows AS row
MERGE (c:KGChunk {id: row.chunk_id})
WITH c, row
UNWIND row.entities AS ent
MERGE (e:KGEntity {key: ent.key})
  ON CREATE SET e.name = ent.name, e.type = ent.type
MERGE (c)-[:MENTIONS]->(e)
"""
QUERY_RELATIONS = """
UNWIND $rows AS row
UNWIND row.relations AS rel
MATCH (a:KGEntity {key: rel.source_key})
MATCH (b:KGEntity {key: rel.target_key})
MERGE (a)-[r:KG_RELATION {predicate: rel.relation, chunk_id: row.chunk_id}]->(b)
"""


def load_rows(path):
    latest = {}
    bad = []
    with path.open('r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                cid = str(record['chunk_id'])
                if not cid:
                    raise ValueError('empty chunk ID')
                latest[cid] = record
            except (ValueError, KeyError, TypeError) as exc:
                bad.append((line_num, str(exc)))
    if bad:
        print('WARNING: Invalid lines (first 5):', bad[:5])
    rows, omitted_relations = [], 0
    for cid, rec in latest.items():
        entities = {}
        for e in rec.get('entities') or []:
            if not isinstance(e, dict): continue
            name = str(e.get('name') or '').strip()
            if not name: continue
            key = name.casefold()
            entities[key] = {'key': key, 'name': name, 'type':str(e.get('type') or 'Other')}
        rels, seen = [], set()
        for rel in rec.get('relations') or []:
            if not isinstance(rel, dict): continue
            s = str(rel.get('source') or '').strip().casefold()
            t = str(rel.get('target') or '').strip().casefold()
            pred = str(rel.get('relation') or '').strip()
            k = (s, pred, t)
            if not s or not t or not pred or s not in entities or t not in entities:
                omitted_relations += 1
                continue
            if k in seen: continue
            seen.add(k)
            rels.append({'source_key':s, 'target_key':t, 'relation':pred})
        if entities or rels:
            rows.append({'chunk_id':cid, 'entities':list(entities.values()), 'relations':rels})
    return rows, len(latest), omitted_relations


def chunks(items, batch_size):
    for start in range(0, len(items), batch_size):
        yield items[start:start + batch_size]


def main():
    parser = argparse.ArgumentParser(description='Import GraphRAG into Neo4j without duplicates')
    parser.add_argument('--input', type=Path, default=Path('extracted_triplets_final.jsonl'))
    parser.add_argument('--batch-size', type=int, default=100)
    args = parser.parse_args()
    if args.batch_size <= 0: parser.error('--batch-size must be positive')
    if not args.input.is_file(): parser.error(f'File not found: {args.input}')

    load_dotenv()
    uri = os.getenv('NEO4J_URI', 'bolt://127.0.0.1:7687')
    username = os.getenv('NEO4J_USERNAME', 'neo4j')
    password = os.getenv('NEO4J_PASSWORD')
    database = os.getenv('NEO4J_DATABASE', 'neo4j')
    if not password:
        parser.error('NEO4J_PASSWORD is missing. Set it in .env or in the environment.')

    rows, unique_chunks, omitted_relations = load_rows(args.input)
    print(f'Unique chunk_ids: {unique_chunks}; chunks with data: {len(rows)}; invalid relation endpoints skipped: {omitted_relations}')
    print(f'Ready to import into Neo4j at {uri}, database {database}')
    with GraphDatabase.driver(uri, auth=(username, password)) as driver:
        driver.verify_connectivity()
        driver.execute_query(QUERY_CONSTRAINT_ENTITY, database_=database)
        driver.execute_query(QUERY_CONSTRAINT_CHUNK, database_=database)
        for i, batch in enumerate(chunks(rows, args.batch_size), 1):
            driver.execute_query(QUERY_ENTITIES, rows=batch, database_=database)
            driver.execute_query(QUERY_RELATIONS, rows=batch, database_=database)
            if i % 10 == 0 or i == (len(rows) + args.batch_size - 1) // args.batch_size:
                print(f'Imported {min(i * args.batch_size, len(rows))}/{len(rows)} chunk rows')
        counts, _, _ = driver.execute_query('''
            MATCH (e:KGEntity) WITH count(e) AS entities
            MATCH (c:KGChunk) WITH entities, count(c) AS chunks
            MATCH ()-[r:KG_RELATION]->() RETURN entities, chunks, count(r) AS relations
        ''', database_=database)
        if counts:
            print('Neo4j node/relation counts:', dict(counts[0]))
    print('Done. Existing unrelated data was not deleted. Rerunning merges the same graph facts.')


if __name__ == '__main__':
    main()
