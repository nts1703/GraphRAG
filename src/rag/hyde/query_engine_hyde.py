
import os
import json
from pathlib import Path

import faiss
import numpy as np
import torch
from dotenv import load_dotenv

from llama_index.core import Settings, QueryBundle
from llama_index.core.schema import NodeWithScore
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama


# ==================================================
# 1. CẤU HÌNH
# ==================================================

load_dotenv()

INDEX_DIR = (
    Path(os.getenv("DATA_INDEX_DIR", "data/indexes"))
    / "naive_faiss"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "BAAI/bge-m3"
)

LLM_MODEL = os.getenv(
    "LLM_MODEL", "qwen2.5:7b"
)

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL", "http://localhost:11434"
)

TOP_K = 3

device = "cuda" if torch.cuda.is_available() else "cpu"

print(">>> Embedding device:", device)

embed_model = HuggingFaceEmbedding(
    model_name=EMBEDDING_MODEL,
    device=device,
    embed_batch_size=4,
    trust_remote_code=True
)

Settings.embed_model = embed_model

llm = Ollama(
    model=LLM_MODEL,
    base_url=OLLAMA_BASE_URL,
    request_timeout=300.0,
    temperature=0.1,
    additional_kwargs={"num_gpu": 0}
)

Settings.llm = llm


# ==================================================
# 2. PROMPT HYDE
# ==================================================

HYDE_PROMPT = """
You are an expert in enterprise documents,
AI governance, policies, and compliance.

Write a concise hypothetical passage (100-180 words)
that would likely answer the following question.

Question:
{question}

Write only the hypothetical passage.
Do not add explanations or introductions.
"""


def generate_hypothetical_document(question):
    prompt = HYDE_PROMPT.format(question=question)

    response = llm.complete(prompt)

    return response.text.strip()


# ==================================================
# 3. ĐỌC MAPPING FAISS
# ==================================================

def find_nodes_mappings(data):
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
            value = obj.strip()

            if value.startswith(("{", "[")):
                try:
                    walk(json.loads(value))
                except (ValueError, TypeError):
                    pass

    walk(data)
    return found


def load_faiss_data():
    print(">>> Đang tải FAISS cho HyDE...")

    faiss_path = INDEX_DIR / "faiss.index"
    docstore_path = INDEX_DIR / "docstore.json"
    mapping_path = INDEX_DIR / "index_store.json"

    for path in (faiss_path, docstore_path, mapping_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Thiếu file: {path}")

    faiss_index = faiss.read_index(str(faiss_path))

    docstore = SimpleDocumentStore.from_persist_path(
        str(docstore_path)
    )

    with mapping_path.open("r", encoding="utf-8") as f:
        index_data = json.load(f)

    candidates = find_nodes_mappings(index_data)

    valid = [
        mapping for mapping in candidates
        if len(mapping) == faiss_index.ntotal
        and all(str(i) in mapping for i in range(faiss_index.ntotal))
    ]

    if len(valid) != 1:
        raise ValueError(
            f"Mapping không hợp lệ: "
            f"{len(valid)} mapping phù hợp"
        )

    mapping = valid[0]

    # Lấy danh sách node một lần để tránh chậm
    docs = docstore.docs
    node_ids = set(docs.keys())

    missing = [
        node_id for node_id in mapping.values()
        if node_id not in node_ids
    ]

    if missing:
        raise ValueError(
            f"Mapping chứa node không tồn tại: {missing[:5]}"
        )

    print(">>> FAISS vectors:", faiss_index.ntotal)
    print(">>> Docstore nodes:", len(docs))
    print(">>> Mapping:", len(mapping))
    print(">>> Khôi phục FAISS thành công!")

    return faiss_index, docstore, mapping


# ==================================================
# 4. HYDE RETRIEVER
# ==================================================

class HyDERetriever(BaseRetriever):

    def __init__(
        self,
        faiss_index,
        docstore,
        mapping,
        similarity_top_k=3
    ):
        super().__init__()

        self.faiss_index = faiss_index
        self.docstore = docstore
        self.mapping = mapping
        self.similarity_top_k = similarity_top_k
        self.last_hypothetical_document = ""

    def _retrieve(self, query_bundle: QueryBundle):

        original_question = query_bundle.query_str

        # Bước 1: Sinh đoạn văn giả định
        print("\n>>> Sinh Hypothetical Document...")

        hypothetical_document = (
            generate_hypothetical_document(original_question)
        )

        if not hypothetical_document:
            raise ValueError("Hypothetical Document rỗng")

        self.last_hypothetical_document = hypothetical_document

        print("\nHypothetical Document:")
        print(hypothetical_document)

        # Bước 2: Embedding hypothetical document
        embedding = Settings.embed_model.get_text_embedding(
            hypothetical_document
        )

        vector = np.asarray(
            embedding,
            dtype=np.float32
        ).reshape(1, -1)

        if vector.shape[1] != self.faiss_index.d:
            raise ValueError("Embedding dimension không khớp")

        # Bước 3: FAISS search
        scores, indices = self.faiss_index.search(
            vector,
            self.similarity_top_k
        )

        results = []

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue

            node_id = self.mapping.get(str(int(idx)))

            if node_id is None:
                raise ValueError(
                    f"Không có mapping cho vector {idx}"
                )

            node = self.docstore.get_node(node_id)

            results.append(
                NodeWithScore(
                    node=node,
                    score=float(score)
                )
            )

        return results


# ==================================================
# 5. MAIN
# ==================================================

def main():

    faiss_index, docstore, mapping = load_faiss_data()

    retriever = HyDERetriever(
        faiss_index=faiss_index,
        docstore=docstore,
        mapping=mapping,
        similarity_top_k=TOP_K
    )

    response_synthesizer = get_response_synthesizer(
        response_mode="compact",
        llm=llm
    )

    query_engine = RetrieverQueryEngine(
        retriever=retriever,
        response_synthesizer=response_synthesizer
    )

    print("\n" + "=" * 60)
    print("HYDE RAG - SẴN SÀNG HỎI ĐÁP")
    print("Gõ exit để thoát")
    print("=" * 60)

    while True:

        try:
            question = input("\nCâu hỏi: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if question.lower() in {"exit", "quit", "q"}:
            break

        if not question:
            continue

        try:
            print("\n>>> Đang thực hiện HyDE RAG...")

            # Câu hỏi gốc được giữ nguyên.
            # Retriever tự sinh hypothetical document.
            response = query_engine.query(question)

            print("\n" + "=" * 50)
            print("CÂU TRẢ LỜI:")
            print(response.response)
            print("=" * 50)

            print("\nNguồn tham khảo:")

            for i, node in enumerate(
                response.source_nodes, 1
            ):
                meta = node.metadata or {}
                score = node.score

                score_str = (
                    f"{score:.4f}"
                    if score is not None else "N/A"
                )

                print(
                    f"[{i}] "
                    f"{meta.get('file_name', 'N/A')} "
                    f"| chunk {meta.get('chunk_index', '?')} "
                    f"| score={score_str}"
                )

        except Exception as exc:
            print(
                f"Lỗi: {type(exc).__name__}: {exc}"
            )


if __name__ == "__main__":
    main()
