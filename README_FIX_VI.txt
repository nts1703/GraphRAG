RAG LAB STREAMLIT - SUA GIAO DIEN V2

Loi: giao dien nen sang nhung chu radio/tab bi mat do Streamlit dang o theme toi.
Ban va chi tiet fix:
- File .streamlit/config.toml co theme base = light, chu dam, accent tim.
- CSS su dung mau chu rieng tren tab/radio/input va sidebar.
- Cảnh báo rõ khi FastAPI localhost:8000 chưa chạy.
- GIU NGUYEN API bridge, Neo4j, FAISS, Ollama, citaton highlights va graph.

CACH DUNG (khong ghi de .env):
1. Neu Streamlit dang chay, bam Ctrl+C de dung.
2. Download file RAG_LAB_Streamlit_UI_FIX_V2.zip vao:
   D:\Ki1_Nam4\Hoc_Sau\GraphRAG
3. PowerShell:
   cd D:\Ki1_Nam4\Hoc_Sau\GraphRAG
   Expand-Archive -LiteralPath .\RAG_LAB_Streamlit_UI_FIX_V2.zip -DestinationPath . -Force
   cd .\RAG_LAB_Streamlit_Citation_Graph
   .\RUN_STREAMLIT.cmd
4. Trinh duyet: Ctrl+Shift+R tai http://127.0.0.1:8501

CHU Y:
- FastAPI phai chay rieng. Thong bao /openapi.json khong truy xuat duoc nghia la chua ket noi backend.
- Ban nay chi sua giao dien hien thi. Chua co ma nguon Next.js cu de sao chep 100% theo pixel.
