# RAG LAB → Streamlit + Citation Highlighting + Knowledge Graph

## Gói này làm gì?

- Giao diện Streamlit có bố cục RAG LAB: hỏi đáp, chọn Naive/HyDE/Hybrid GraphRAG/cả 3, thẻ câu trả lời, thời gian, danh sách nguồn, điểm similarity, mã chunk, HyDE hypothetical document, quan hệ KG.
- Thêm trang **Citation highlighting**: tô sáng *quote được backend trả về*; nếu không có quote, chỉ tô từ khóa câu hỏi và gắn nhãn rõ đây **không phải** minh chứng xác thực.
- Có hỗ trợ **SSE streaming tùy chọn**, cần khai báo `RAG_STREAM_PATH` khớp API cũ.
- Thêm trang **Graph visualization**: hình mạng tương tác, zoom/pan, node/entity và edge/relation; lấy từ backend hoặc truy vấn Neo4j chỉ đọc, giới hạn theo chunk_id.
- Giữ chức năng **nạp PDF/DOCX/TXT** bằng cách gọi API cũ; không ghi trực tiếp vào kho index.
- Xem **website Next.js cũ** nguyên dạng trong tab riêng nếu website cũ còn hoạt động.
- **Không đổi** Qwen2.5-3B, Ollama, BGE-M3, FAISS, Neo4j và **không chỉnh** API/index hoặc benchmark.

## Cài và chạy trên Windows

1. Giải nén ZIP vào `D:\Ki1_Nam4\Hoc_Sau\GraphRAG\` (hoặc nơi khác nếu giữ launcher dùng Python venv đường dẫn trên).
2. Chạy `INSTALL.cmd` một lần.
3. Bật **FastAPI backend cũ** bằng lệnh bạn vẫn dùng để chạy website RAG LAB. Giao diện Streamlit **không thay thế** các pipeline backend.
4. Chạy `RUN_STREAMLIT.cmd` và mở `http://127.0.0.1:8501`.
5. Trong sidebar, chọn FastAPI URL và endpoint đúng. Nếu FastAPI có `/openapi.json`, app tự liệt kê các POST endpoint liên quan.

Cách chạy thủ công (PowerShell, nếu đã activate venv):

```powershell
cd D:\Ki1_Nam4\Hoc_Sau\GraphRAG
python -m pip install -r .\RAG_LAB_Streamlit_Citation_Graph\RAG_LAB_Streamlit\requirements.txt
python -m streamlit run .\RAG_LAB_Streamlit_Citation_Graph\RAG_LAB_Streamlit\streamlit_app.py
```

## Cấu hình API thật — điểm bắt buộc để hỏi đáp chạy

App không có source FastAPI/Next.js thực tế từ máy của bạn nên không thể biết chính xác endpoint và request/response contract. Nếu tự dò không được, sửa `RAG_LAB_Streamlit\.env`:

```env
RAG_API_URL=http://127.0.0.1:8000
RAG_QUERY_PATH=/api/query
RAG_QUESTION_FIELD=question
RAG_METHOD_FIELD=method
RAG_GRAPH_METHOD=graph
RAG_UPLOAD_PATH=/api/upload
```

Trong Streamlit, mở mục `Phản hồi JSON (chẩn đoán)` khi câu trả lời thiếu trường, đối chiếu schema `/openapi.json` của API cũ. Mỗi câu hỏi gọi API thật, không có dữ liệu giả.

## Hợp đồng dữ liệu đề nghị (để citation + graph đẹp nhất)

Backend có thể trả `answer`, `latency_s`, `hypothetical_document` và `sources: [{chunk_id, source, text, score, quote}]`, `relations: [{source, relation, target}]`.

- Nếu thiếu `quote`, app chỉ tô từ khóa câu hỏi; **không tự khẳng định đó là dẫn chứng**.
- Nếu thiếu `sources.text`, không thể highlight đoạn nguồn.
- Nếu backend không trả `relations`, app chỉ truy vấn Neo4j khi có `chunk_id` và `.env` Neo4j; không hiển thị đồ thị toàn cục không liên quan.
- Streaming SSE hỗ trợ `event: token` kèm `data: {"token":"..."}` và sự kiện `final` kèm nguồn; backend dùng chuẩn khác cần chỉnh adapter. Gói mặc định dùng JSON API để tránh đoán định dạng SSE.

## Giao diện cũ

Bộ mã Next.js/CSS nguyên bản không được cung cấp ở lượt này. Bản Streamlit giữ cấu trúc/chức năng đã ghi nhận trong báo cáo, **không khẳng định giống từng pixel**. Tab "Giao diện web cũ" có thể nhúng trực tiếp Next.js khi vẫn mở `http://localhost:3000`. Muốn giống 100% giao diện cũ cần bổ sung source frontend hoặc screenshot gốc.

## An toàn

- Không commit `.env` chứa mật khẩu Neo4j.
- Mặc định dùng Neo4j chỉ đọc theo truy vấn cố định.
- Không tái sử dụng scores RAGAS cũ trong UI như dữ liệu đánh giá của phiên mới.
- Không tự mở hoặc sửa dự án Microsoft GraphRAG OneClick.
