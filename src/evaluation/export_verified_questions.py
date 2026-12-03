
import csv
import json
from pathlib import Path
from collections import Counter

OUTPUT_DIR = Path("data/evaluation")

REVIEW_FILE = OUTPUT_DIR / "questions_to_review.csv"

FINAL_CSV = OUTPUT_DIR / "test_questions.csv"
FINAL_JSONL = OUTPUT_DIR / "test_questions.jsonl"


def export_verified():
    if not REVIEW_FILE.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy: {REVIEW_FILE}"
        )

    verified_rows = []

    with REVIEW_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames

        for row in reader:
            status = (
                row.get("verified") or ""
            ).strip().lower()

            if status not in ("yes", "true", "1"):
                continue

            if not row.get("question", "").strip():
                raise ValueError(
                    f"Thiếu câu hỏi: {row['question_id']}"
                )

            if not row.get("reference", "").strip():
                raise ValueError(
                    f"Thiếu đáp án: {row['question_id']}"
                )

            if not row.get("source_chunk_ids", "").strip():
                raise ValueError(
                    f"Thiếu nguồn: {row['question_id']}"
                )

            verified_rows.append(row)

    ids = [r["question_id"] for r in verified_rows]

    if len(set(ids)) != len(ids):
        raise ValueError(
            "Có question_id bị trùng trong dữ liệu"
        )

    # Xuất CSV tương thích script RAGAS
    with FINAL_CSV.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )
        writer.writeheader()
        writer.writerows(verified_rows)

    # Xuất JSONL
    with FINAL_JSONL.open(
        "w",
        encoding="utf-8"
    ) as f:
        for row in verified_rows:
            item = dict(row)

            item["source_chunk_ids"] = [
                x.strip()
                for x in row["source_chunk_ids"].split(";")
                if x.strip()
            ]

            item["source_documents"] = [
                x.strip()
                for x in row["source_documents"].split(";")
                if x.strip()
            ]

            item["verified"] = True

            f.write(
                json.dumps(
                    item, ensure_ascii=False
                ) + "\n"
            )

    stats = Counter(
        row["question_type"]
        for row in verified_rows
    )

    print("\n" + "=" * 55)
    print("KẾT QUẢ GROUND TRUTH")
    print("=" * 55)

    print("Tổng câu đã kiểm chứng:", len(verified_rows))

    for kind in (
        "direct",
        "relation",
        "multi_hop",
        "synthesis",
        "unanswerable"
    ):
        print(f"{kind}: {stats[kind]}")

    print("\nCSV:", FINAL_CSV)
    print("JSONL:", FINAL_JSONL)

    if len(verified_rows) < 80:
        print(
            "\nCẢNH BÁO: Chưa đủ 80 câu đã kiểm chứng."
        )


if __name__ == "__main__":
    export_verified()
