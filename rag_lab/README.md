# RAG LAB v1 — Thí nghiệm RAG (Next.js + FastAPI)

Phiên bản đầu tiên chỉ thực hiện mục **Thí nghiệm RAG** như ảnh tham khảo: nhập câu hỏi tự do, chọn Naive RAG / HyDE / Hybrid GraphRAG hoặc chọn cả ba, chạy **truy xuất và sinh câu trả lời thực tế**, xem các đoạn nguồn, thời gian chạy, giả thuyết HyDE và quan hệ đồ thị Neo4j.

**Không sử dụng dữ liệu giả.** Những mục khác của sidebar được đặt ở chế độ chờ. **Không tự chấm RAGAS cho câu hỏi mới**: chấm RAGAS cần đáp án chuẩn và một lượt chạy giám khảo riêng, nên khu vực bên dưới chỉ hiển thị chỉ số vận hành thật.

## 1. Đặt đúng vào dự án GraphRAG

Giải nén thư mục `rag_lab` **trực tiếp** vào:

```text
D:\Ki1_Nam4\Hoc_Sau\GraphRAG\
├── .env                      # .env hiện có, không thay đổi
├── run_3systems.py           # giữ nguyên
├── data\indexes\naive_faiss\
│   ├── faiss.index
│   ├── docstore.json
│   └── index_store.json
├── data\evaluation\questions_to_review.csv   # tùy chọn: câu hỏi mẫu
├── query_engine_graph.py     # hoặc nằm trong src\...\query_engine_graph.py
└── rag_lab\
    ├── backend\
    ├── frontend\
    ├── start_rag_lab.ps1
    └── README.md
```

Không sao chép hay sửa các kết quả `predictions.jsonl`, `ragas_scores.jsonl`, mô hình hoặc dữ liệu FAISS/Neo4j. `backend/benchmark_core.py` là bản tách từ runner benchmark trước đó, để có cùng logic truy xuất và prompt cho ba phương pháp.

## 2. Chuẩn bị môi trường Python (PowerShell)

Mở terminal tại **thư mục gốc GraphRAG**:

```powershell
cd "D:\Ki1_Nam4\Hoc_Sau\GraphRAG"
& ".\venv\Scripts\Activate.ps1"
python -m pip install -r ".\rag_lab\backend\requirements.txt"
```

Bạn phải dùng môi trường Python **đã chạy được** FAISS / BGE-M3 / Neo4j / Qwen qua Ollama. Thông thường đó là `venv` của dự án, không phải `.venv_ragas` chỉ để chấm điểm. Nếu thiếu package, cài theo yêu cầu của repo hiện tại (`faiss`, `torch`, `llama_index`, `neo4j`...). Không cài lại FAISS index, không train lại.

Kiểm tra Python đã có các package chạy RAG:

```powershell
python -c "import faiss, torch, neo4j, llama_index; print('RAG imports OK')"
```

## 3. Kiểm tra Ollama và cấu hình

Ollama phải đang chạy trên máy. Theo mặc định bản web dùng **Qwen2.5-3B chạy CPU** và embedding **BGE-M3**. Các nguồn FAISS/Neo4j lấy từ dự án hiện tại.

```powershell
ollama list
ollama pull qwen2.5:3b   # chỉ khi ollama list chưa có mô hình này
```

Nếu file `query_engine_graph.py` có nhiều bản trong dự án hoặc nằm vị trí đặc biệt, cấu hình trước khi mở backend (ở cùng terminal):

```powershell
$env:RAG_GRAPH_FILE="src\rag\graphrag\query_engine_graph.py" # CHỈ ví dụ: sửa cho đúng đường dẫn thực tế
$env:RAG_LLM_MODEL="qwen2.5:3b"
$env:RAG_OLLAMA_NUM_GPU="0"
```

Để tìm đường dẫn thật:

```powershell
Get-ChildItem -Path . -Filter "query_engine_graph.py" -Recurse | Select-Object FullName
```

Nếu dùng Neo4j (phương pháp Hybrid GraphRAG), `.env` gốc phải có `NEO4J_URI`, `NEO4J_PASSWORD`, `NEO4J_USER`/`NEO4J_USERNAME` và `NEO4J_DATABASE` theo dự án. **Chỉ chọn Naive hoặc HyDE thì không bắt buộc Neo4j phải đang chạy.**

> Lưu ý: `RAG_GRAPH_FILE` là file động cơ do bạn đã triển khai. Script được kiểm tra trên phiên bản file `query_engine_graph.py` có các hàm `load_faiss`, `entities_from_question`, `entities_from_chunks`, `retrieve_relations` và `retrieve_graph_chunks`. Nếu repo của bạn đã đổi tên các hàm này, backend sẽ báo chính xác phần chưa tương thích để sửa adapter.

## 4. Cài frontend

Mở **terminal PowerShell thứ hai**:

```powershell
cd "D:\Ki1_Nam4\Hoc_Sau\GraphRAG\rag_lab\frontend"
Copy-Item .env.local.example .env.local -Force
npm install
npm run dev
```

Frontend: `http://127.0.0.1:3000`.

## 5. Chạy FastAPI backend

Trong **terminal Python của bước 2** (đứng tại thư mục GraphRAG):

```powershell
python -m uvicorn rag_lab.backend.main:app --host 127.0.0.1 --port 8000
```

Kiểm tra API trước bằng trình duyệt: `http://127.0.0.1:8000/api/health`.

Khi đã cài đầy đủ cả hai môi trường, có thể dùng `rag_lab\start_rag_lab.ps1` để mở hai cửa sổ server. Launcher chỉ nhận `venv`, `.venv`, `.venv_ragas` và dùng bản đầu tiên tìm thấy; nếu sai môi trường, hãy khởi động backend thủ công như trên.

## 6. Sử dụng trang Thí nghiệm RAG

1. Nhập bất kỳ câu hỏi về bộ 54 PDF hiện đã được lập chỉ mục, hoặc chọn câu hỏi từ danh sách 80 câu benchmark.
2. Nhấn vào một phương pháp để chỉ chạy phương pháp đó, hoặc nhấn **Chọn cả 3**.
3. Nhấn **Thử nghiệm**. Giao diện sẽ nhận từng kết quả theo lượt, không chờ toàn bộ ba phương pháp mới hiện.
4. Mở **Nguồn truy xuất** trong từng thẻ để xem văn bản/chunk thực sự được sử dụng.
5. Với HyDE: mở *Văn bản giả định*; với GraphRAG: xem *Quan hệ Neo4j* và đồ thị bên dưới.
6. Xem *Nhật ký xử lý* nếu có lỗi hoặc chờ mô hình.

Khi chọn **cả ba**, ứng dụng chạy tuần tự để tránh cạnh tranh CPU/GPU/RAM. Không có câu trả lời mẫu được dựng sẵn. Trạng thái Ollama/FAISS hiển thị trong góc trên; kết nối Neo4j được thử khi thực sự chọn GraphRAG.

## 7. Những gì chưa làm trong v1

- Các mục sidebar còn lại: Bộ câu hỏi, Kết quả đánh giá, Phân tích & So sánh, Kiến trúc hệ thống, Giới thiệu đề tài.
- Chấm RAGAS trực tiếp trên câu hỏi bất kỳ (thiếu ground truth).
- Lịch sử truy vấn bền vững, xác thực người dùng, triển khai public hosting.
- Streaming **từng token**: v1 streaming *từng phương pháp sau khi hoàn tất*, có nhật ký tiến trình.
- Hủy thực thi Ollama giữa chừng. Để tránh báo giả đã hủy, v1 không có nút hủy.

## 8. Kiểm tra cấu trúc/API (không chạy mô hình)

```powershell
cd "D:\Ki1_Nam4\Hoc_Sau\GraphRAG"
python -m pip install pytest httpx
python -m pytest -q rag_lab\backend\tests
```

## 9. Lưu ý bảo vệ đồ án

- Nhấn “Thử nghiệm” = **chạy mô hình thật**, có thể chậm vì FAISS 51.470 vector, BGE-M3, Ollama và Neo4j.
- Điểm RAGAS từ benchmark Q001–Q080 **không phải** điểm RAGAS của câu hỏi mới.
- Giá trị `score` trả về từ FAISS được ghi nhãn trung tính là **giá trị truy xuất**; chiều hướng tốt/xấu phụ thuộc loại chỉ mục/khoảng cách.
- Không sửa file benchmark cũ. Khi cần tái hiện đúng cấu hình benchmark, hãy thống nhất LLM và tham số theo manifest gốc. Cấu hình mặc định web (`qwen2.5:3b`, CPU) được chọn để nhẹ hơn trên laptop RAM 8GB.
- Website được thiết kế chạy cục bộ trên `127.0.0.1`, **chưa có bảo mật để mở ra Internet**.

---

*Thiết kế tham khảo: `reference_mockup.png`. Ảnh mockup dùng câu trả lời và chỉ số minh họa; ứng dụng thật không đưa các giá trị minh họa vào UI.*
