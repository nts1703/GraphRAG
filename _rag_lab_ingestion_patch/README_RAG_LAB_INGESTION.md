# RAG LAB v2 — Nạp bổ sung Word/PDF/TXT vào FAISS + Neo4j

## Điều đã thực hiện

- Sidebar mới **Quản lý tài liệu** cho phép chọn đồng thời nhiều PDF, DOCX, TXT.
- FastAPI nhận nhiều file, tính SHA-256, tạo hàng đợi xử lý từng file; kết quả file thành công / lỗi được hiển thị riêng.
- Trích xuất text (PDF PyMuPDF, DOCX python-docx, TXT UTF-8/UTF-16); chia chunks 1.000 ký tự, chồng lấn 160.
- Embedding bằng **cùng BGE-M3** như kho gốc. Ghi vào **FAISS overlay riêng**, không ghi đè FAISS gốc 51.470 vectors.
- Tất cả chunks được MERGE vào Neo4j dưới dạng `KGChunk` + `KGDocument`, liên kết `FROM_DOCUMENT`.
- Cố gắng trích xuất thực thể + quan hệ qua **Qwen hiện tại**; ghi `KGEntity`, `MENTIONS`, `KG_RELATION` trong Neo4j. Nếu LLM không tạo được JSON, chunk vẫn được lưu vào cả FAISS và Neo4j và số cảnh báo được hiển thị. Không giả mạo số quan hệ.
- Cả Naive RAG, HyDE, Hybrid GraphRAG tìm kiếm FAISS gốc **và** FAISS bổ sung bằng một bộ máy top-k hợp nhất (cùng độ đo IP).
- GraphRAG tiếp tục bổ sung relations và chunk từ Neo4j sau khi FAISS truy xuất. Mã nguồn benchmark và 1.151 điểm RAGAS cũ không thay đổi.
- Lưu FAISS mở rộng theo phiên bản có manifest `active.json` được cập nhật nguyên tử. Chỉ giữ thế hệ hiện tại và một thế hệ dự phòng để hạn chế dung lượng ổ cứng. Trùng SHA-256 được bỏ qua.

## Cài đặt trên Windows

1. Dừng Backend bằng Ctrl+C; dừng `npm run dev` nếu cần.
2. Đặt `RAG_LAB_Ingestion_v2_patch.zip` trong `D:\Ki1_Nam4\Hoc_Sau\GraphRAG`.
3. Chạy PowerShell từ thư mục GraphRAG:

```powershell
cd 'D:\Ki1_Nam4\Hoc_Sau\GraphRAG'
Expand-Archive '.\RAG_LAB_Ingestion_v2_patch.zip' '.\_rag_lab_ingestion_patch' -Force
powershell -NoProfile -ExecutionPolicy Bypass -File '.\_rag_lab_ingestion_patch\APPLY_RAG_LAB_INGESTION.ps1'
```

4. Mở lại Backend bằng file launcher GPU **đã có**:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File '.\rag_lab\start_backend_gpu.ps1'
```

5. Mở PowerShell khác:

```powershell
cd 'D:\Ki1_Nam4\Hoc_Sau\GraphRAG\rag_lab\frontend'
npm run dev
```

6. Mở `http://127.0.0.1:3000`, chọn **Quản lý tài liệu**, chọn file, nhấn **Nạp vào FAISS + Neo4j**. Phải mở Neo4j Desktop / database và Ollama khi nạp.

## Nạp hàng loạt từ thư mục (không cần upload qua trình duyệt)

Nếu có rất nhiều tài liệu, copy vào `data\documents_new\` rồi chạy từ GraphRAG root trong một cửa sổ khác (không chạy song song với nạp qua web):

```powershell
& '.\venv\Scripts\python.exe' -m rag_lab.backend.ingest_cli --folder 'data\documents_new'
```

**Lưu ý:** CLI và web đều ghi vào một FAISS overlay. Do đó không chạy ingest CLI song song với uploader web, tránh xung đột giữa hai tiến trình độc lập. Cách an toàn nhất là chỉ dùng giao diện web khi backend đang chạy. Khi nạp hàng loạt qua CLI, hãy tắt backend web trước và bật lại sau khi hoàn tất.

## Kiểm tra

- `http://127.0.0.1:8000/api/documents`: tổng tài liệu/vectors bổ sung.
- `http://127.0.0.1:8000/api/health`: backend / FAISS gốc / Qwen.
- Neo4j Browser:

```cypher
MATCH (c:KGChunk) WHERE c.id STARTS WITH 'upload_' RETURN count(c) AS added_chunks;
MATCH (e:KGEntity)<-[:MENTIONS]-(c:KGChunk) WHERE c.id STARTS WITH 'upload_' RETURN count(DISTINCT e) AS added_entities;
MATCH ()-[r:KG_RELATION]->() WHERE r.chunk_id STARTS WITH 'upload_' RETURN count(r) AS added_relations;
```

- Thử một câu hỏi trong tài liệu mới; kiểm tra `file_name` của nguồn trong 3 kết quả.

## Giới hạn cần hiểu

- Không hỗ trợ `.doc` định dạng Word cũ; hãy Save As `.docx`.
- PDF scan / chỉ có ảnh cần OCR trước. PDF lỗi font cần kiểm tra lại văn bản được trích xuất.
- Số lượng tài liệu không có giới hạn cố định nhưng **tốc độ, RAM, ổ cứng, giới hạn upload mỗi file 80 MB** (đổi bằng biến `RAG_MAX_FILE_MB`) là hữu hạn.
- Neo4j luôn lưu toàn bộ chunk văn bản; **mức đầy đủ của các quan hệ phụ thuộc chất lượng trích xuất JSON của Qwen**. Nếu có `extraction_warnings`, graph facts chưa hoàn chỉnh. Tài liệu vẫn tìm được qua FAISS.
- Khi nạp file, mỗi chunk cần một hoặc hai lượt Qwen để trích xuất quan hệ. Nạp nhiều tài liệu có thể rất lâu.
- Chỉ chạy web cục bộ. Không triển khai API upload công khai ra Internet nếu chưa thêm xác thực, chống lạm dụng và giới hạn dung lượng.
- Dữ liệu mới làm thay đổi kết quả truy xuất **trên web**; không dùng kết quả mới để thay thế benchmark đã chốt, trừ khi đánh giá lại có kiểm soát.
