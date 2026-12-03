import os
import json
from pathlib import Path
from dotenv import load_dotenv

from llama_index.core import (
    VectorStoreIndex,
    Settings,
    StorageContext,
)
from llama_index.core.schema import TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.faiss import FaissVectorStore
import faiss
from tqdm import tqdm

# ====================== LOAD CẤU HÌNH ======================
load_dotenv()

CHUNKS_DIR = Path(os.getenv("DATA_CHUNKS_DIR", "data/chunks"))
INDEX_DIR = Path(os.getenv("DATA_INDEX_DIR", "data/indexes"))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")

INDEX_DIR.mkdir(parents=True, exist_ok=True)

# ====================== CẤU HÌNH EMBEDDING ======================
print(">>> Đang tải mô hình embedding BGE-M3...")
embed_model = HuggingFaceEmbedding(
    model_name=EMBEDDING_MODEL,
    trust_remote_code=True,
    device="cuda",
    embed_batch_size=4,      # giữ 4 vì VRAM chỉ 4GB
)
Settings.embed_model = embed_model

# ====================== ĐỌC CHUNKS → TextNode ======================
def load_nodes(chunks_file: Path):
    nodes = []
    print(f">>> Đang đọc file chunks: {chunks_file}")
    
    with open(chunks_file, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Loading chunks"):
            data = json.loads(line)
            node = TextNode(
                text=data["text"],
                id_=data["chunk_id"],
                metadata={
                    "chunk_id": data["chunk_id"],
                    "source": data["source"],
                    "file_name": data["file_name"],
                    "chunk_index": data["chunk_index"],
                    "n_tokens": data.get("n_tokens", 0),
                },
            )
            nodes.append(node)
    
    print(f">>> Đã load {len(nodes):,} nodes")
    return nodes

# ====================== XÂY DỰNG INDEX ======================
def build_faiss_index(nodes):
    print(">>> Đang khởi tạo FAISS index...")
    
    d = 1024  # BGE-M3 dimension
    faiss_index = faiss.IndexFlatIP(d)
    
    vector_store = FaissVectorStore(faiss_index=faiss_index)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    
    print(">>> Đang tạo index từ nodes (insert theo batch)...")
    
    # Tạo index rỗng trước
    index = VectorStoreIndex(
        nodes=[],  # bắt đầu rỗng
        storage_context=storage_context,
    )
    
    # Insert theo batch nhỏ để tránh lỗi
    batch_size = 64
    for i in tqdm(range(0, len(nodes), batch_size), desc="Inserting batches"):
        batch = nodes[i : i + batch_size]
        index.insert_nodes(batch)
    
    return index

# ====================== LƯU INDEX ======================
def save_index(index):
    print(">>> Đang lưu index...")
    
    persist_dir = INDEX_DIR / "naive_faiss"
    persist_dir.mkdir(parents=True, exist_ok=True)
    
    # Cách lưu ổn định hơn, tránh lỗi graph_store
    try:
        # Lưu FAISS index
        faiss_index = index.vector_store._faiss_index
        faiss_path = persist_dir / "faiss.index"
        faiss.write_index(faiss_index, str(faiss_path))
        print(f">>> Đã lưu FAISS index: {faiss_path}")
        
        # Lưu docstore + index structure
        index.storage_context.persist(persist_dir=str(persist_dir))
        print(f">>> Đã lưu LlamaIndex storage: {persist_dir}")
        
    except Exception as e:
        print(f"Lỗi khi persist toàn bộ: {e}")
        print(">>> Thử lưu thủ công docstore...")
        
        # Phương án dự phòng: chỉ lưu FAISS + docstore
        import pickle
        docstore_path = persist_dir / "docstore.pkl"
        with open(docstore_path, "wb") as f:
            pickle.dump(index.storage_context.docstore, f)
        print(f">>> Đã lưu docstore: {docstore_path}")
# ====================== MAIN ======================
def main():
    chunks_file = CHUNKS_DIR / "chunks.jsonl"
    
    if not chunks_file.exists():
        raise FileNotFoundError(f"Không tìm thấy file: {chunks_file}")
    
    # 1. Load thành TextNode
    nodes = load_nodes(chunks_file)
    
    # 2. Build index
    index = build_faiss_index(nodes)
    
    # 3. Save
    save_index(index)
    
    print("\n" + "="*60)
    print("HOÀN THÀNH XÂY DỰNG NAIVE RAG INDEX")
    print("="*60)

if __name__ == "__main__":
    main()