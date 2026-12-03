RAG LAB WEB DUAL MODEL V3 - SOURCE PATCH
=========================================

Muc dich:
- Giu giao dien Web Next.js theo source trong here.zip.
- Hai radio model Qwen2.5-3B va Qwen2.5-7B.
- HyDE su dung model duoc chon ca o buoc gia dinh va buoc tra loi.
- Naive/Hybrid GraphRAG su dung model duoc chon o buoc tra loi.
- Chi giu 2 muc sidebar co chuc nang: Thi nghiem RAG va Quan ly tai lieu.
- Thong tin xu ly va do thi tri thuc xep doc o ben phai ket qua tren man hinh rong.
- Khong chen script vao layout, khong thay doi DOM truc tiep.

Huong dan:
1) Dung FastAPI va Next.js dang chay (Ctrl+C o hai cua so cu).
2) Giai nen ZIP vao D:\Ki1_Nam4\Hoc_Sau\GraphRAG.
3) Trong PowerShell:
    powershell -NoProfile -ExecutionPolicy Bypass -File "D:\Ki1_Nam4\Hoc_Sau\GraphRAG\RAG_LAB_Web_DualModel_V3\INSTALL_AND_START.ps1"
4) Ve sau double click D:\Ki1_Nam4\Hoc_Sau\GraphRAG\START_Web.cmd.
5) De khoi phuc: DUNG FastAPI/Next.js, chay:
    powershell -NoProfile -ExecutionPolicy Bypass -File "D:\Ki1_Nam4\Hoc_Sau\GraphRAG\RAG_LAB_Web_DualModel_V3\RESTORE.ps1"

Website http://127.0.0.1:3000 | API http://127.0.0.1:8000

Cho phep hai mo hinh thay phien (KHONG can nap ca hai vao GPU cung luc).
Ollama can co hai tag qwen2.5:3b, qwen2.5:7b.
Khi su dung qwen2.5:7b tren laptop VRAM 4GB, model co the offload CPU va cham.

Ghi chu: Ban da kiem tra cu phap va tests gia lap, chua test truc tiep
voi GPU, Ollama va Neo4j tren may nguoi dung.
