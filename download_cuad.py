
from pathlib import Path
from huggingface_hub import snapshot_download
from shutil import copy2
import hashlib
REPO_ID = "theatticusproject/cuad"
DOWNLOAD_DIR = Path("cuad_download")
OUTPUT_DIR = Path("data/raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print("Dang tai hop dong PDF tu Hugging Face...")
snapshot_download(
    repo_id=REPO_ID,
    repo_type="dataset",
    allow_patterns=["CUAD_v1/full_contract_pdf/**"],
    local_dir=str(DOWNLOAD_DIR),
    max_workers=4
)
SOURCE_DIR = DOWNLOAD_DIR / "CUAD_v1" / "full_contract_pdf"
pdf_files = sorted(SOURCE_DIR.rglob("*"))
pdf_files = [p for p in pdf_files if p.is_file() and p.suffix.lower() == ".pdf"]
print(f"Tim thay {len(pdf_files)} file PDF")
def get_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()
existing_hashes = set()
for f in OUTPUT_DIR.rglob("*"):
    if f.is_file():
        existing_hashes.add(get_hash(f))
added = 0
skipped = 0
for i, pdf in enumerate(pdf_files, 1):
    file_hash = get_hash(pdf)
    if file_hash in existing_hashes:
        skipped += 1
        continue
    filename = f"cuad_contract_{i:03d}.pdf"
    destination = OUTPUT_DIR / filename
    number = i
    while destination.exists():
        number += 1
        destination = OUTPUT_DIR / f"cuad_contract_{number:03d}.pdf"
    copy2(pdf, destination)
    existing_hashes.add(file_hash)
    added += 1
    print(f"[{added}] Da luu: {destination.name}")
print("=" * 40)
print(f"Tong PDF trong CUAD: {len(pdf_files)}")
print(f"Tai lieu moi duoc them: {added}")
print(f"Tai lieu trung da bo qua: {skipped}")
print(f"Thu muc luu: {OUTPUT_DIR.resolve()}")
