MICROSOFT GRAPHRAG 2.7.2 - OLLAMA ONE CLICK
========================================
Bo nay danh cho DU AN DA CO:
  D:\Ki1_Nam4\Hoc_Sau\GraphRAG\venv
  D:\Ki1_Nam4\Hoc_Sau\GraphRAG\data\chunks\chunks.jsonl
  Ollama: qwen2.5:3b va bge-m3

CHAY (Windows PowerShell):
1. Giai nen thu muc GraphRAG_OneClick_2_7_2 vao:
   D:\Ki1_Nam4\Hoc_Sau\GraphRAG\microsoft_graphrag\
2. Dam bao khong co tien trinh 'graphrag index' CU dang chay.
3. Don gian nhat: NHAP DUP RUN.cmd trong thu muc vua giai nen.
   Hoac mo PowerShell va chay:
   cd D:\Ki1_Nam4\Hoc_Sau\GraphRAG\microsoft_graphrag\GraphRAG_OneClick_2_7_2
   powershell -NoProfile -ExecutionPolicy Bypass -File .\START.ps1
4. Sau khi index HOAN THANH: nhap dup CHECK.cmd hoac chay:
   powershell -NoProfile -ExecutionPolicy Bypass -File .\STATUS.ps1
   powershell -NoProfile -ExecutionPolicy Bypass -File .\ASK.ps1 -Method local -Question "What is Hugging Face?"
   powershell -NoProfile -ExecutionPolicy Bypass -File .\ASK.ps1 -Method global -Question "What themes appear in the documents?"

Bo nay TU DONG:
- Kiem tra cai dat graphrag==2.7.2, Ollama va do dai BGE-M3 (1024)
- Tao workspace rieng, graphrag init, va settings.yaml chuan 2.7.2
- Config models qwen2.5:3b va bge-m3 (khong dung qwen2.5:7b)
- Cac embedding schema: entity.description, text_unit.text, community.full_content
- Chia chunk 512 token / overlap 100
- Tao 1 file demo .txt tu 10 chunks trong dataset chinh
- Chay graphrag index --method standard, luu logs/index.log

LUU Y QUAN TRONG:
- KHONG tu dong index 51.470 chunk; Mac dinh chi 10 chunks de kiem tra.
- KHONG ghi de settings.yaml, output, index cua microsoft_graphrag cu.
- Workspace moi nam o trong folder ZIP: .\workspace\
- Neu indexing cu chua xong, KHONG chay dong thoi de tranh tranh chap Ollama.
- Neu Qwen2.5-3B phat sinh loi JSON, doc logs/index.log; zip khong dam bao chat luong
  trich xuat entity/relation cua model. Can phan tich log moi quyet dinh nang cap.
- Dang sau zip la Microsoft GraphRAG chinh thuc, khong phai Neo4j GraphRAG tuy chinh.
- Khi can danh gia cong bang, phai dung cung tai lieu goc + cau hoi va protocol.
- De nạp tai lieu cua ban, bo file .txt vao workspace/input TRUOC khi chay START.
- Neu thu muc input da co file, START se KHONG ghi de.
- Neu muon tao thu tu 50 chunks, lenh truoc index (chi neu workspace/input rong):
  python .\manager.py prepare --chunks 50

Kiem tra tien trinh va log:
  powershell -NoProfile -ExecutionPolicy Bypass -File .\STATUS.ps1
  Get-Content .\logs\index.log -Tail 60

Nguon doi chieu: Microsoft GraphRAG tag v2.7.2
https://github.com/microsoft/graphrag/tree/v2.7.2
