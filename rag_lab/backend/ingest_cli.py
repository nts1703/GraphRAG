"""Batch import any number of DOCX/PDF/TXT files directly from a folder.

Run from GraphRAG root:
  python -m rag_lab.backend.ingest_cli --folder data/documents_new
The job uses the same FAISS overlay and Neo4j graph as the website.
"""
import argparse
import hashlib
import time
from pathlib import Path

from .ingest import MAX_FILE_MB, SUPPORTED, manager


def main():
    parser = argparse.ArgumentParser(description="Batch ingest documents into FAISS + Neo4j")
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    folder = args.folder.resolve()
    if not folder.is_dir():
        parser.error(f"Khong co thu muc: {folder}")
    items = []
    for file in sorted(folder.rglob("*")):
        if not file.is_file() or file.suffix.lower() not in SUPPORTED:
            continue
        if file.stat().st_size > MAX_FILE_MB * 1024 * 1024:
            print(f"SKIP file vuot {MAX_FILE_MB}MB: {file}")
            continue
        h = hashlib.sha256()
        with file.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
        items.append({"name": str(file.relative_to(folder)).replace("\\", "/"), "path": str(file), "sha": h.hexdigest()})
    if not items:
        print("Khong co file hop le (.pdf, .docx, .txt)")
        return
    job_id = manager.submit(items)
    print(f"Processing {len(items)} files. Job ID: {job_id}")
    last = None
    while True:
        info = manager.job_status(job_id)
        state = (info["processed"], info["progress"])
        if state != last:
            print(f"{info['processed']}/{info['total']}: {info['progress']}", flush=True)
            last = state
        if info["state"] == "finished":
            print(f"FINISHED success={info['success']} duplicate={info['skipped']} failed={info['failed']}")
            for item in info["files"]:
                if item["status"] != "success":
                    print(item["status"], item["name"], item.get("message", ""))
            break
        time.sleep(1)


if __name__ == "__main__":
    main()
