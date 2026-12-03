"""List source PDFs for Ground Truth verification and optionally package them.

Usage:
    python list_groundtruth_pdfs.py
    python list_groundtruth_pdfs.py --pdf-dir "D:\\Data\\PDF"
    python list_groundtruth_pdfs.py --zip
    python list_groundtruth_pdfs.py --csv "data/evaluation/questions_to_review_80_ragas.csv" --pdf-dir "D:\\Data\\PDF" --zip

Only Python standard library is required.
"""
import argparse
import csv
import os
import re
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path

DEFAULT_CSVS = (
    "data/evaluation/questions_to_review_80_ragas.csv",
    "questions_to_review_80_ragas.csv",
    "data/evaluation/benchmark/questions_to_review_80_ragas.csv",
    "data/evaluation/questions_to_review_80_da_sua.csv",
    "questions_to_review_80_da_sua.csv",
    "data/evaluation/questions_to_review.csv",
    "questions_to_review.csv",
)
SKIP_DIRS = {
    ".git", ".venv", ".venv_ragas", "venv", "node_modules", "__pycache__",
    ".idea", ".vscode", "indexes", "site-packages", ".cache",
}


def pick_csv(specified):
    if specified:
        file = Path(specified).expanduser()
        if not file.is_file():
            raise FileNotFoundError(f"Khong thay CSV: {file}")
        return file
    for name in DEFAULT_CSVS:
        p = Path(name)
        if p.is_file():
            return p
    raise FileNotFoundError(
        "Khong thay CSV 80 cau. Hay copy questions_to_review_80_ragas.csv "
        "vao thu muc du an, hoac truyen --csv <duong_dan>."
    )


def parse_doc_names(cell):
    """Handles semicolon-separated source_documents, including repeated entries."""
    names = set()
    for part in re.split(r"[;|\n]+", str(cell or "")):
        s = part.strip().strip("[]()'\" \t\r")
        if not s:
            continue
        s = s.replace("\\", "/").rsplit("/", 1)[-1].strip()
        if s.casefold().endswith(".pdf"):
            names.add(s)
    return names


def pdf_index(folder):
    """Index PDF files by filename, not by guessed source or embeddings."""
    idx = defaultdict(list)
    for current, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if d.casefold() not in SKIP_DIRS]
        for name in files:
            if name.casefold().endswith(".pdf"):
                idx[name.casefold()].append(Path(current) / name)
    return idx


def save_csv(path, headers, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def make_zip(path, doc_names, idx, csv_path, report_paths):
    count = 0
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        z.write(csv_path, arcname="questions_to_verify.csv")
        for report in report_paths:
            z.write(report, arcname=f"reports/{report.name}")
        for name in sorted(doc_names, key=str.casefold):
            choices = idx.get(name.casefold(), [])
            if not choices:
                continue
            z.write(choices[0], arcname=f"pdf/{name}")
            count += 1
    return count


def main():
    ap = argparse.ArgumentParser(description="Liet ke PDF can kiem chung RAGAS")
    ap.add_argument("--csv", help="Duong dan CSV 80 cau hoi")
    ap.add_argument("--pdf-dir", default=".", help="Thu muc chua PDF (duyet ca thu muc con)")
    ap.add_argument("--zip", action="store_true", help="Tao ZIP 13 cau uu tien va ZIP tat ca 80 cau")
    args = ap.parse_args()

    source = pick_csv(args.csv).resolve()
    pdf_dir = Path(args.pdf_dir).expanduser().resolve()
    if not pdf_dir.is_dir():
        raise NotADirectoryError(f"Thu muc PDF khong ton tai: {pdf_dir}")

    with source.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        needed = {"question_id", "question", "reference", "source_documents"}
        if not needed.issubset(reader.fieldnames or []):
            raise ValueError(f"CSV thieu cac cot: {sorted(needed-set(reader.fieldnames or []))}")
        questions = list(reader)

    if len(questions) != 80:
        print(f"CANH BAO: File chi co {len(questions)} cau (du kien 80).")
        print("Hay dung ban questions_to_review_80_ragas.csv moi nhat de khong thieu PDF.")
    ids = [r["question_id"].strip() for r in questions]
    if len(set(ids)) != len(ids):
        raise ValueError("CSV co question_id bi trung; hay kiem tra truoc.")

    docs = defaultdict(set)
    priority_docs = defaultdict(set)
    no_docs = []
    priority_questions = []
    for row in questions:
        qid = row["question_id"].strip()
        verified = row.get("verified", "").strip().casefold()
        status = row.get("review_status", "").strip().upper()
        pending = verified not in {"yes", "true", "1"} or status == "PDF_REVIEW_REQUIRED"
        if pending:
            priority_questions.append(qid)
        names = parse_doc_names(row.get("source_documents", ""))
        if not names:
            no_docs.append(qid)
        for name in names:
            docs[name].add(qid)
            if pending:
                priority_docs[name].add(qid)

    print(f"\nCSV: {source}")
    print(f"PDF root: {pdf_dir}")
    print("Dang tim cac file PDF tren may...")
    idx = pdf_index(pdf_dir)

    out = Path("data/evaluation/PDF_CAN_KIEM_CHUNG")
    out.mkdir(parents=True, exist_ok=True)
    all_rows, priority_rows, missing = [], [], []
    for name in sorted(docs, key=str.casefold):
        locations = idx.get(name.casefold(), [])
        row = {
            "ten_pdf": name,
            "so_cau_hoi": len(docs[name]),
            "ma_cau_hoi": ", ".join(sorted(docs[name])),
            "so_cau_uu_tien": len(priority_docs.get(name, [])),
            "ma_cau_uu_tien": ", ".join(sorted(priority_docs.get(name, []))),
            "tim_thay_tren_may": "YES" if locations else "NO",
            "duong_dan_pdf": str(locations[0]) if locations else "",
        }
        all_rows.append(row)
        if name in priority_docs:
            priority_rows.append(row)
        if not locations:
            missing.append(name)

    headers = list(all_rows[0].keys()) if all_rows else [
        "ten_pdf", "so_cau_hoi", "ma_cau_hoi", "so_cau_uu_tien",
        "ma_cau_uu_tien", "tim_thay_tren_may", "duong_dan_pdf",
    ]
    all_csv = out / "01_PDF_toan_bo_80_cau.csv"
    priority_csv = out / "02_PDF_uu_tien_13_cau.csv"
    save_csv(all_csv, headers, all_rows)
    save_csv(priority_csv, headers, priority_rows)

    # Copy the *exact* question/reference/evidence CSV used to select these PDFs.
    qa_copy = out / "03_CAU_HOI_VA_DAP_AN_GOC.csv"
    shutil.copy2(source, qa_copy)

    text_path = out / "00_DANH_SACH_PDF.txt"
    summary = [
        "DANH SACH TAI LIEU CAN KIEM CHUNG GROUND TRUTH",
        f"Nguon: {source}",
        f"Tong cau hoi: {len(questions)}",
        f"Cau uu tien (chua xac nhan so bo): {len(priority_questions)}",
        f"So PDF khac nhau cho tat ca cau: {len(docs)}",
        f"So PDF can cho nhom uu tien: {len(priority_docs)}",
        f"Tim thay tai dia phuong: {len(docs) - len(missing)}/{len(docs)}",
        "",
        "=== PDF UU TIEN (CAN KIEM TRA TRUOC) ===",
    ]
    for r in priority_rows:
        summary.append(f"{r['ten_pdf']} | {r['ma_cau_uu_tien']} | {r['tim_thay_tren_may']}")
    summary.append("\n=== TAT CA PDF (80 CAU HOI) ===")
    for r in all_rows:
        summary.append(f"{r['ten_pdf']} | {r['ma_cau_hoi']} | {r['tim_thay_tren_may']}")
    if missing:
        summary.append("\n=== KHONG TIM THAY PDF TREN MAY ===")
        summary.extend(missing)
    if no_docs:
        summary.append("\n=== CAU HOI KHONG CO TEN SOURCE PDF ===")
        summary.extend(no_docs)
    text_path.write_text("\n".join(summary) + "\n", encoding="utf-8-sig")

    print("\n" + "=" * 70)
    print("KET QUA")
    print(f"Cau hoi: {len(questions)} | Cau uu tien: {len(priority_questions)}")
    print(f"PDF duy nhat: {len(docs)} | PDF uu tien: {len(priority_docs)}")
    print(f"Tim thay tren may: {len(docs)-len(missing)}/{len(docs)}")
    print("=" * 70)
    print("\n15 PDF UU TIEN (neu dung bo 80 cau hien tai):")
    for r in priority_rows:
        print(f"  {r['ten_pdf']:<53} {r['ma_cau_uu_tien']}")
    print("\nFILE DA TAO:")
    for path in (text_path, all_csv, priority_csv, qa_copy):
        print("  ", path)

    if args.zip:
        if not idx or len(missing) == len(docs):
            print("\nCHUA TAO ZIP PDF: Khong tim thay PDF tai --pdf-dir.")
        else:
            reports = [text_path, all_csv, priority_csv]
            z1 = out / "04_GUI_TRUOC_13_CAU_UU_TIEN.zip"
            z2 = out / "05_GUI_TAT_CA_80_CAU.zip"
            n1 = make_zip(z1, priority_docs, idx, qa_copy, reports)
            n2 = make_zip(z2, docs, idx, qa_copy, reports)
            print(f"\nZIP uu tien: {z1} | {n1}/{len(priority_docs)} PDF")
            print(f"ZIP toan bo: {z2} | {n2}/{len(docs)} PDF")
            if missing:
                print("CHU Y: ZIP THIEU PDF. Kiem tra 00_DANH_SACH_PDF.txt")
    print("\nHoan thanh. Khong chinh sua file RAGAS/FAISS/Neo4j.")


if __name__ == "__main__":
    main()
