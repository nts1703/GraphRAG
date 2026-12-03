# RAG LAB Streamlit + Microsoft GraphRAG v3.3.0

## Mục tiêu
- Không xóa/chỉnh sửa FAISS gốc (51.470 vectors), Neo4j, benchmark hoặc website Next.js hiện có.
- Giao diện mới **Streamlit** (cổng 8501) với hai khu vực tách rời:
  1. **Thí nghiệm RAG (3 phương pháp cũ)**: Naive RAG, HyDE, Hybrid GraphRAG. Giữ nguồn truy xuất gốc, văn bản giả định HyDE, quan hệ Neo4j, lựa chọn 1/3 phương pháp, streaming thật qua FastAPI `/api/ask/stream` và quản lý PDF/DOCX/TXT có tiến độ qua API cũ.
  2. **Microsoft GraphRAG chính thức**: sử dụng CLI `graphrag init`, `graphrag index`, `graphrag query`, có Local, Global, DRIFT Search, câu trả lời và citation từ CLI chính thức. Index tạo riêng trong `data/microsoft_graphrag_lab`, không dùng và không đổi Neo4j cũ.
- Có trang xem benchmark 80 câu (read-only) và trạng thái Ollama/backend.

## Cài trên Windows (PowerShell)
Đặt ZIP vào `D:\Ki1_Nam4\Hoc_Sau\GraphRAG`, chạy:
```powershell
cd 'D:\Ki1_Nam4\Hoc_Sau\GraphRAG'
Expand-Archive '.\RAG_LAB_Streamlit_Microsoft_GraphRAG.zip' -DestinationPath '.' -Force
powershell -NoProfile -ExecutionPolicy Bypass -File '.\INSTALL_STREAMLIT_MSGR.ps1'
powershell -NoProfile -ExecutionPolicy Bypass -File '.\RUN_STREAMLIT_MSGR.ps1'
```
Truy cập `http://127.0.0.1:8501`.

## Yêu cầu môi trường
- **Python 3.11, 3.12 hoặc 3.13 64-bit** với `py` launcher. GraphRAG 3.3.0 không chạy trên `venv` Python 3.10 cũ.
- `rag_lab/backend` phiên bản v3 còn nguyên (backend đã hoạt động trước đó) và `rag_lab/start_backend_gpu.ps1` để tự mở backend cũ.
- Ollama đang chạy trên port 11434. Mô hình `qwen2.5:3b` có sẵn. Cho **Microsoft** cần thêm model embedding trong **Ollama**:
  `ollama pull bge-m3`
- Có internet khi cài `pip install graphrag==3.3.0`. **ZIP bao gồm integration code, không chứa wheel hoặc toàn bộ mã nguồn Microsoft**, được tải từ PyPI khi cài.
- Neo4j phải chạy nếu hỏi phương pháp Hybrid GraphRAG cũ; Microsoft GraphRAG official dùng Parquet + LanceDB độc lập, **không yêu cầu Neo4j**.

## Quy trình dùng Microsoft GraphRAG
1. Sidebar Microsoft GraphRAG > `Tài liệu riêng`: tải 1–5 file PDF/DOCX/TXT đầu tiên, hoặc chọn `Đồng bộ các tài liệu đã thêm trong RAG LAB cũ` (dùng chunks, không cần OCR; có thể bị trùng overlap).
2. `Khởi tạo & lập chỉ mục` > `Tạo settings.yaml bằng graphrag init` (một lần). Cấu hình tự động sửa provider Ollama, BGE-M3, vector 1024 và chunk 512/overlap 128. Nên dùng mô hình đủ tin cậy JSON.
3. Chọn `standard` và `Bắt đầu graphrag index`; **không đóng terminal** cho đến khi lệnh hoàn thành. Qwen2.5-3B có thể lỗi schema JSON; nếu thất bại xem log và cân nhắc model lớn hơn hoặc fast indexing.
4. Khi có `entities.parquet` và `community_reports.parquet`, sang `Hỏi đáp Microsoft`, chọn Local/Global/DRIFT và đặt câu hỏi. `graphrag query --streaming` dùng CLI chính thức, hiển thị log/đầu ra theo luồng khi nhận được (không hứa từng token nếu CLI/LLM chặn buffer).
5. Thêm tài liệu Microsoft sau index cần chạy lại index hoặc update; bản này dùng index toàn bộ workspace riêng để dễ tái lập.

## Lưu ý quan trọng
- Bản này **không nạp 51.470 chunks vào Microsoft trong một lần** do RAM laptop ~8 GB. Bắt đầu 1–5 file, tăng dần. Không tự khai rằng đó là phép so sánh công bằng cùng kho 51k.
- Quá trình chạy chính thức Microsoft GraphRAG còn phụ thuộc Ollama có trả JSON schema hợp lệ hay không. Chưa được kiểm thử đầu-cuối Microsoft GraphRAG trên máy Windows của bạn.
- BGE-M3 chạy qua **Ollama riêng cho Microsoft**, không dùng chung đối tượng HuggingFace embedding của ba phương pháp cũ; cùng model family nhưng cần kiểm tra version/normalization trước khi so sánh thực nghiệm.
- PDF scan không có lớp text cần OCR trước; sẽ báo lỗi, không lặng lẽ thêm file rỗng.
- Citation/nguồn của phương pháp cũ giữ text gốc; Microsoft giữ đầu ra CLI với dấu tham chiếu do GraphRAG cung cấp. Bảng Parquet và văn bản đầu vào có thể xem trong tab Kho tri thức.
- Chức năng ngôn ngữ được hướng dẫn bằng prompt cho MS qua `--response-type`; Qwen nhỏ vẫn có thể sai ngôn ngữ. Không tuyên bố bảo đảm 100% mọi ngôn ngữ.
- Việc thêm tài liệu mới vào hai kho cần đồng bộ thủ công nếu chỉ nhập ở một nơi. Hộp chọn sao chép từ giao diện Quản lý tài liệu hỗ trợ thực hiện cùng lúc.

## Kiểm tra
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File '.\CHECK_STREAMLIT_MSGR.ps1'
```

## Chính thức & tài liệu tham khảo
- https://github.com/microsoft/graphrag
- https://microsoft.github.io/graphrag/cli/
- https://microsoft.github.io/graphrag/config/models/
- https://microsoft.github.io/graphrag/index/byog/

Không dùng dữ liệu benchmark của các phương pháp cũ để gắn nhãn là kết quả của Microsoft GraphRAG.

## Correction: GraphRAG 3.3.0 dependency conflict
This fixed archive requires pandas >=3.0,<4 because GraphRAG 3.3.0 depends on pandas ~=3.0. The earlier archive incorrectly constrained pandas <3, causing pip ResolutionImpossible. Streamlit >=1.66,<2 supports pandas 3.x. The installation uses a dedicated virtual environment.
