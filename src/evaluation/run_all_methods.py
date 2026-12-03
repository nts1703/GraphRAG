import json
import os
from pathlib import Path
from dotenv import load_dotenv
from tqdm import tqdm
from datetime import datetime

load_dotenv()

# ====================== ĐƯỜNG DẪN ======================
QUESTIONS_FILE = Path("data/evaluation/test_questions.jsonl")
OUTPUT_FILE = Path("data/evaluation/all_answers.jsonl")
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

# ====================== IMPORT CÁC ENGINE ======================
# Naive RAG
import sys
sys.path.append(str(Path("src/rag/naive").resolve()))
sys.path.append(str(Path("src/rag/hyde").resolve()))
sys.path.append(str(Path("src/rag/graphrag").resolve()))

print(">>> Đang load các engine...")

# ---- Naive RAG ----
from query_engine import load_retriever as load_naive_retriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.llms.ollama import Ollama
from llama_index.core import Settings

llm = Ollama(
    model=os.getenv("LLM_MODEL", "qwen2.5:7b"),
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    request_timeout=180.0,
    temperature=0.1,
    additional_kwargs={"num_gpu": 0},
)
Settings.llm = llm

naive_retriever = load_naive_retriever(similarity_top_k=3)
naive_engine = RetrieverQueryEngine(
    retriever=naive_retriever,
    response_synthesizer=get_response_synthesizer(response_mode="compact", llm=llm),
)

# ---- HyDE ----
# Tái sử dụng logic HyDE đơn giản
from llama_index.core.prompts import PromptTemplate

HYDE_PROMPT = PromptTemplate(
    """Viết một đoạn văn bản giả định ngắn (khoảng 100-150 từ) như thể trích từ tài liệu doanh nghiệp, trả lời câu hỏi sau.
Chỉ viết nội dung đoạn văn, không giải thích.

Câu hỏi: {query_str}
"""
)

def run_hyde(question: str):
    # 1. Sinh hypothetical document
    hypo = llm.complete(HYDE_PROMPT.format(query_str=question)).text.strip()
    # 2. Dùng hypothetical document để retrieve + generate
    response = naive_engine.query(hypo)
    return {
        "answer": response.response,
        "contexts": [node.get_content() for node in response.source_nodes],
        "hypothetical_doc": hypo
    }

# ---- GraphRAG ----
from neo4j import GraphDatabase

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "graphrag123")

def search_graph(question: str, limit: int = 6):
    keywords = [w for w in question.replace("?", "").split() if len(w) > 2]
    cypher = """
    MATCH (e:Entity)
    WHERE any(keyword IN $keywords WHERE toLower(e.name) CONTAINS toLower(keyword))
    OPTIONAL MATCH (e)-[r:RELATED]-(other:Entity)
    RETURN e.name AS entity, e.type AS type,
           collect(DISTINCT {relation: r.type, target: other.name})[0..3] AS relations
    LIMIT $limit
    """
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    with driver.session() as session:
        records = list(session.run(cypher, keywords=keywords, limit=limit))
    driver.close()
    return records

def format_graph_context(records):
    if not records:
        return "Không tìm thấy thông tin liên quan."
    lines = []
    for rec in records:
        lines.append(f"- {rec['entity']} ({rec['type']})")
        for rel in rec["relations"] or []:
            if rel and rel.get("target"):
                lines.append(f"  → {rel.get('relation')} → {rel.get('target')}")
    return "\n".join(lines)

def run_graphrag(question: str):
    records = search_graph(question)
    context = format_graph_context(records)
    prompt = f"""Dựa trên thông tin Knowledge Graph sau:

{context}

Câu hỏi: {question}

Trả lời ngắn gọn, rõ ràng bằng tiếng Việt. Nếu không đủ thông tin thì nói rõ.
"""
    answer = llm.complete(prompt).text.strip()
    return {
        "answer": answer,
        "contexts": [context]
    }

# ====================== MAIN ======================
def main():
    # Load câu hỏi
    questions = []
    with open(QUESTIONS_FILE, "r", encoding="utf-8") as f:
        for line in f:
            questions.append(json.loads(line))
    
    print(f">>> Tổng số câu hỏi: {len(questions)}")
    
    results = []
    
    for q in tqdm(questions, desc="Evaluating"):
        qid = q["id"]
        question = q["question"]
        print(f"\n>>> Đang xử lý {qid}: {question[:60]}...")
        
        record = {
            "id": qid,
            "question": question,
            "timestamp": datetime.now().isoformat()
        }
        
        # 1. Naive RAG
        try:
            resp = naive_engine.query(question)
            record["naive"] = {
                "answer": resp.response,
                "contexts": [n.get_content() for n in resp.source_nodes]
            }
        except Exception as e:
            record["naive"] = {"answer": f"ERROR: {e}", "contexts": []}
        
        # 2. HyDE
        try:
            record["hyde"] = run_hyde(question)
        except Exception as e:
            record["hyde"] = {"answer": f"ERROR: {e}", "contexts": []}
        
        # 3. GraphRAG
        try:
            record["graphrag"] = run_graphrag(question)
        except Exception as e:
            record["graphrag"] = {"answer": f"ERROR: {e}", "contexts": []}
        
        results.append(record)
        
        # Lưu tạm sau mỗi câu (tránh mất dữ liệu)
        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    
    print("\n" + "="*60)
    print(f"Đã chạy xong {len(results)} câu hỏi")
    print(f"Kết quả lưu tại: {OUTPUT_FILE}")
    print("="*60)

if __name__ == "__main__":
    main()