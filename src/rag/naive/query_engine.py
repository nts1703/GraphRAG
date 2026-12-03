
import json
import os
from pathlib import Path

import faiss
import numpy as np
from dotenv import load_dotenv

from llama_index.core import Settings, QueryBundle
from llama_index.core.schema import NodeWithScore
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama


# ==========================================================
# 1. LOAD CẤU HÌNH
# ==========================================================

load_dotenv()

INDEX_DIR = (
    Path(os.getenv("DATA_INDEX_DIR", "data/indexes"))
    / "naive_faiss"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "BAAI/bge-m3"
)

LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "qwen2.5:7b"
)

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434"
)


# ==========================================================
# 2. LOAD EMBEDDING MODEL BGE-M3
# ==========================================================

print(">>> Đang tải embedding model...")

try:
    import torch
    embedding_device = (
        "cuda" if torch.cuda.is_available() else "cpu"
    )
except ImportError:
    embedding_device = "cpu"

print(">>> Embedding device:", embedding_device)

embed_model = HuggingFaceEmbedding(
    model_name=EMBEDDING_MODEL,
    trust_remote_code=True,
    device=embedding_device,
    embed_batch_size=4,
)

Settings.embed_model = embed_model


# ==========================================================
# 3. CẤU HÌNH QWEN2.5-7B QUA OLLAMA
# ==========================================================

print(">>> Đang kết nối Qwen2.5-7B qua Ollama...")

llm = Ollama(
    model=LLM_MODEL,
    base_url=OLLAMA_BASE_URL,
    request_timeout=300.0,
    temperature=0.1,
    additional_kwargs={
        "num_gpu": 0
    },
)

Settings.llm = llm


# ==========================================================
# 4. ĐỌC MAPPING GỐC TỪ INDEX_STORE.JSON
# ==========================================================

def find_nodes_mappings(data):
    """
    Tìm nodes_dict trong index_store.json.

    Hỗ trợ dữ liệu dạng dict, list
    hoặc chuỗi JSON lồng nhau.
    """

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

            candidate = obj.strip()

            if (
                candidate.startswith("{")
                or candidate.startswith("[")
            ):
                try:
                    walk(json.loads(candidate))

                except (
                    ValueError,
                    TypeError,
                    RecursionError
                ):
                    pass

    walk(data)

    return found


# ==========================================================
# 5. CUSTOM FAISS RETRIEVER
# ==========================================================

class FaissDocstoreRetriever(BaseRetriever):

    def __init__(
        self,
        faiss_index,
        docstore,
        id_mapping,
        similarity_top_k=5
    ):

        super().__init__()

        self.faiss_index = faiss_index
        self.docstore = docstore
        self.id_mapping = id_mapping
        self.similarity_top_k = similarity_top_k

    def _retrieve(self, query_bundle: QueryBundle):

        # Lấy câu hỏi
        question = query_bundle.query_str

        # Tạo embedding bằng BGE-M3
        embedding = (
            Settings.embed_model.get_query_embedding(
                question
            )
        )

        query_vector = np.asarray(
            embedding,
            dtype=np.float32
        ).reshape(1, -1)

        # Kiểm tra chiều vector
        if query_vector.shape[1] != self.faiss_index.d:

            raise ValueError(
                f"Embedding sai chiều: "
                f"{query_vector.shape[1]} != "
                f"{self.faiss_index.d}"
            )

        # Tìm kiếm trên FAISS
        scores, indices = self.faiss_index.search(
            query_vector,
            self.similarity_top_k
        )

        results = []

        for score, idx in zip(
            scores[0],
            indices[0]
        ):

            if idx < 0:
                continue

            # Lấy vector ID
            vector_id = str(int(idx))

            # Ánh xạ FAISS ID sang node ID
            node_id = self.id_mapping.get(
                vector_id
            )

            if node_id is None:

                raise ValueError(
                    f"Không có mapping cho "
                    f"FAISS vector {vector_id}"
                )

            # Lấy văn bản gốc
            node = self.docstore.get_node(
                node_id
            )

            results.append(
                NodeWithScore(
                    node=node,
                    score=float(score)
                )
            )

        return results


# ==========================================================
# 6. KHÔI PHỤC FAISS INDEX + DOCSTORE + MAPPING
# ==========================================================

def load_retriever(similarity_top_k=5):

    print(">>> Đang khôi phục Naive RAG...")

    faiss_path = INDEX_DIR / "faiss.index"

    docstore_path = (
        INDEX_DIR / "docstore.json"
    )

    index_store_path = (
        INDEX_DIR / "index_store.json"
    )

    # Kiểm tra các file
    for path in (
        faiss_path,
        docstore_path,
        index_store_path
    ):

        if (
            not path.is_file()
            or path.stat().st_size == 0
        ):

            raise FileNotFoundError(
                f"Thiếu hoặc rỗng: {path}"
            )

    # ------------------------------------------------------
    # 6.1. ĐỌC FAISS INDEX
    # ------------------------------------------------------

    print(">>> Đọc FAISS...")

    faiss_index = faiss.read_index(
        str(faiss_path)
    )

    print(
        "Số vectors:",
        faiss_index.ntotal
    )

    print(
        "Chiều vector:",
        faiss_index.d
    )

    # ------------------------------------------------------
    # 6.2. ĐỌC DOCSTORE
    # ------------------------------------------------------

    print(">>> Đọc docstore...")

    docstore = (
        SimpleDocumentStore.from_persist_path(
            str(docstore_path)
        )
    )

    print(
        "Số nodes:",
        len(docstore.docs)
    )

    # ------------------------------------------------------
    # 6.3. ĐỌC MAPPING TỪ INDEX_STORE.JSON
    # ------------------------------------------------------

    print(
        ">>> Đọc mapping trong index_store.json..."
    )

    with index_store_path.open(
        "r",
        encoding="utf-8"
    ) as f:

        index_data = json.load(f)

    candidates = find_nodes_mappings(
        index_data
    )

    valid_mappings = []

    for mapping in candidates:

        # Kiểm tra số phần tử
        if len(mapping) != faiss_index.ntotal:
            continue

        # Kiểm tra tất cả vị trí FAISS
        if all(
            str(i) in mapping
            for i in range(faiss_index.ntotal)
        ):

            valid_mappings.append(mapping)

    # Không cho phép suy đoán mapping
    if len(valid_mappings) != 1:

        raise ValueError(
            "Không xác định được mapping duy nhất. "
            f"Tìm thấy {len(candidates)} ứng viên, "
            f"{len(valid_mappings)} mapping khớp FAISS. "
            "Không tự suy đoán thứ tự vector."
        )

    id_mapping = valid_mappings[0]

    print(
        "Số mapping:",
        len(id_mapping)
    )

    # ------------------------------------------------------
    # 6.4. KIỂM TRA NODE ID
    # ------------------------------------------------------

        
    # ======================================================
    # 6.4. KIỂM TRA MAPPING - TỐI ƯU HIỆU NĂNG
    # ======================================================

    import time

    print(">>> Bắt đầu kiểm tra mapping...")
    start = time.perf_counter()

    # Chỉ lấy dictionary một lần
    docs = docstore.docs

    print(">>> Số nodes trong docstore:", len(docs))

    # Tạo tập hợp node IDs để tra cứu nhanh
    valid_node_ids = set(docs.keys())

    # Kiểm tra toàn bộ mapping
    missing_nodes = [
        node_id
        for node_id in id_mapping.values()
        if node_id not in valid_node_ids
    ]

    if missing_nodes:
        raise ValueError(
            "Mapping chứa node ID không tồn tại: "
            + str(missing_nodes[:10])
        )

    elapsed = time.perf_counter() - start

    print(">>> Mapping FAISS -> chunks hợp lệ!")
    print(f">>> Thời gian kiểm tra: {elapsed:.3f} giây")


    if missing_nodes:

        raise ValueError(
            "Mapping trỏ tới node không tồn tại: "
            + str(missing_nodes[:10])
        )

    print(
        ">>> Mapping FAISS -> chunks hợp lệ!"
    )

    # ------------------------------------------------------
    # 6.5. TẠO RETRIEVER
    # ------------------------------------------------------

    retriever = FaissDocstoreRetriever(
        faiss_index=faiss_index,
        docstore=docstore,
        id_mapping=id_mapping,
        similarity_top_k=similarity_top_k
    )

    print(
        ">>> NAIVE RAG ĐÃ NẠP THÀNH CÔNG!"
    )

    return retriever


# ==========================================================
# 7. HỆ THỐNG HỎI ĐÁP NAIVE RAG
# ==========================================================

def main():

    # Khôi phục retriever
    retriever = load_retriever(
        similarity_top_k=3
    )

    # Cấu hình tổng hợp câu trả lời
    response_synthesizer = (
        get_response_synthesizer(
            response_mode="compact",
            llm=llm
        )
    )

    # Tạo query engine
    query_engine = RetrieverQueryEngine(
        retriever=retriever,
        response_synthesizer=response_synthesizer
    )

    print("\n" + "=" * 60)

    print(
        "NAIVE RAG – SẴN SÀNG HỎI ĐÁP"
    )

    print(
        "Gõ 'exit' hoặc 'quit' để thoát"
    )

    print("=" * 60)

    # ------------------------------------------------------
    # VÒNG LẶP HỎI ĐÁP
    # ------------------------------------------------------

    while True:

        try:
            question = input(
                "\nCâu hỏi: "
            ).strip()

        except (
            EOFError,
            KeyboardInterrupt
        ):
            print("\nTạm biệt!")
            break

        if question.lower() in {
            "exit",
            "quit",
            "q"
        }:

            print("Tạm biệt!")
            break

        if not question:
            continue

        try:

            print(
                "\n>>> Đang truy xuất "
                "và sinh câu trả lời..."
            )

            response = query_engine.query(
                question
            )

            print(
                "\n" + "-" * 40
            )

            print("CÂU TRẢ LỜI:")

            print(
                response.response
            )

            print("-" * 40)

            # --------------------------------------------------
            # HIỂN THỊ NGUỒN
            # --------------------------------------------------

            print(
                "\nNguồn tham khảo:"
            )

            for i, node in enumerate(
                response.source_nodes,
                1
            ):

                meta = node.metadata or {}

                score = node.score

                score_text = (
                    f"{score:.4f}"
                    if score is not None
                    else "N/A"
                )

                file_name = meta.get(
                    "file_name",
                    "N/A"
                )

                chunk_index = meta.get(
                    "chunk_index",
                    "?"
                )

                print(
                    f"  [{i}] {file_name} "
                    f"| chunk {chunk_index} "
                    f"| score={score_text}"
                )

        except Exception as exc:

            print(
                f"Lỗi truy vấn: "
                f"{type(exc).__name__}: {exc}"
            )


# ==========================================================
# 8. CHẠY CHƯƠNG TRÌNH
# ==========================================================

if __name__ == "__main__":
    main()
