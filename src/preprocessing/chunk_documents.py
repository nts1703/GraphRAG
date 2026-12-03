import os
import json
import re
from pathlib import Path
from typing import List, Dict, Any

import fitz  # pymupdf
import tiktoken
from docx import Document
from tqdm import tqdm

# ====================== CẤU HÌNH ======================
RAW_DIR = Path("data/raw")
CHUNK_DIR = Path("data/chunks")
CHUNK_SIZE = 512
OVERLAP = 128
ENCODING_NAME = "cl100k_base"  # gần đúng với Qwen & BGE-M3

CHUNK_DIR.mkdir(parents=True, exist_ok=True)

# ====================== HÀM TIỆN ÍCH ======================
def get_tokenizer():
    return tiktoken.get_encoding(ENCODING_NAME)

def clean_text(text: str) -> str:
    """Làm sạch văn bản cơ bản"""
    if not text:
        return ""
    
    # Loại bỏ ký tự điều khiển, form feed
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    
    # Gộp nhiều khoảng trắng / xuống dòng
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    
    # Loại bỏ số trang kiểu "Page 12" hoặc "- 15 -"
    text = re.sub(r"(?i)(page|trang)\s*\d+", " ", text)
    text = re.sub(r"-\s*\d+\s*-", " ", text)
    
    return text.strip()

def extract_text_from_pdf(file_path: Path) -> str:
    """Trích xuất text từ PDF bằng pymupdf"""
    try:
        doc = fitz.open(file_path)
        texts = []
        for page in doc:
            texts.append(page.get_text("text"))
        doc.close()
        return "\n".join(texts)
    except Exception as e:
        print(f"[ERROR] PDF {file_path.name}: {e}")
        return ""

def extract_text_from_docx(file_path: Path) -> str:
    try:
        doc = Document(file_path)
        return "\n".join([p.text for p in doc.paragraphs])
    except Exception as e:
        print(f"[ERROR] DOCX {file_path.name}: {e}")
        return ""

def extract_text_from_txt(file_path: Path) -> str:
    try:
        return file_path.read_text(encoding="utf-8", errors="ignore")
    except Exception as e:
        print(f"[ERROR] TXT {file_path.name}: {e}")
        return ""

def chunk_text(text: str, tokenizer, chunk_size: int = 512, overlap: int = 128) -> List[str]:
    """Chunk theo token với overlap"""
    tokens = tokenizer.encode(text)
    chunks = []
    
    start = 0
    while start < len(tokens):
        end = start + chunk_size
        chunk_tokens = tokens[start:end]
        chunk_text = tokenizer.decode(chunk_tokens)
        chunks.append(chunk_text)
        
        if end >= len(tokens):
            break
        start += chunk_size - overlap
    
    return chunks

# ====================== MAIN ======================
def main():
    tokenizer = get_tokenizer()
    all_files = list(RAW_DIR.rglob("*.*"))
    
    # Chỉ lấy các đuôi hỗ trợ
    supported = {".pdf", ".docx", ".txt"}
    files = [f for f in all_files if f.suffix.lower() in supported]
    
    print(f"Tìm thấy {len(files)} file hỗ trợ (PDF/DOCX/TXT)")
    
    output_file = CHUNK_DIR / "chunks.jsonl"
    stats = {"total_files": 0, "total_chunks": 0, "failed_files": 0}
    
    with open(output_file, "w", encoding="utf-8") as f_out:
        for file_path in tqdm(files, desc="Processing"):
            try:
                # 1. Trích xuất text
                suffix = file_path.suffix.lower()
                if suffix == ".pdf":
                    raw_text = extract_text_from_pdf(file_path)
                elif suffix == ".docx":
                    raw_text = extract_text_from_docx(file_path)
                else:
                    raw_text = extract_text_from_txt(file_path)
                
                if not raw_text or len(raw_text.strip()) < 50:
                    stats["failed_files"] += 1
                    continue
                
                # 2. Làm sạch
                cleaned = clean_text(raw_text)
                
                # 3. Chunking
                chunks = chunk_text(cleaned, tokenizer, CHUNK_SIZE, OVERLAP)
                
                # 4. Ghi ra file
                relative_path = str(file_path.relative_to(RAW_DIR))
                for i, chunk in enumerate(chunks):
                    record = {
                        "chunk_id": f"{file_path.stem}_{i:04d}",
                        "source": relative_path,
                        "file_name": file_path.name,
                        "chunk_index": i,
                        "text": chunk,
                        "n_tokens": len(tokenizer.encode(chunk))
                    }
                    f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                
                stats["total_files"] += 1
                stats["total_chunks"] += len(chunks)
                
            except Exception as e:
                print(f"[FAILED] {file_path.name}: {e}")
                stats["failed_files"] += 1
    
    # Thống kê
    print("\n" + "="*50)
    print("KẾT QUẢ CHUNKING")
    print("="*50)
    print(f"File xử lý thành công : {stats['total_files']}")
    print(f"File lỗi / rỗng       : {stats['failed_files']}")
    print(f"Tổng số chunk         : {stats['total_chunks']}")
    print(f"File kết quả          : {output_file}")
    print("="*50)

if __name__ == "__main__":
    main()