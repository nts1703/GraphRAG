"""RAG LAB Streamlit frontend; reuses the existing FastAPI + Ollama + FAISS/Neo4j backend.
No pre-populated fake results. Existing RAG algorithms/data are never modified.
"""
import html
import json
import os
import time
from pathlib import Path
from urllib.parse import urlparse

import streamlit as st
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
load_dotenv(HERE / ".env", override=False)

from api_bridge import base_url, inspect_api, find_routes, query, upload, normalize_result, stream_query
from citations import highlight_source
from graph_view import parse_graph, fetch_neo4j_for_chunks, plot_graph

st.set_page_config(page_title="RAG LAB | Streamlit", page_icon="🧠", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
/* RAG LAB: main content is LIGHT even if an old browser session cached DARK mode. */
:root { --rag-primary:#6358e8; --rag-ink:#18263b; --rag-muted:#6b7b93; }
[data-testid="stAppViewContainer"], [data-testid="stMain"], .stApp {
  background: #f7f9fe !important; color:var(--rag-ink) !important;
}
[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1390px; padding-top:1.5rem; padding-bottom:3.5rem; }
/* Fix missing tab titles and radio labels under Streamlit/browser dark theme. */
[data-testid="stMain"] [data-testid="stTabs"] [role="tab"] {
  color:#41526f !important; font-size:14px !important; font-weight:650 !important;
}
[data-testid="stMain"] [data-testid="stTabs"] [role="tab"] p,
[data-testid="stMain"] [data-testid="stTabs"] [role="tab"] span,
[data-testid="stMain"] [data-testid="stRadio"] label,
[data-testid="stMain"] [data-testid="stRadio"] label p,
[data-testid="stMain"] [data-testid="stRadio"] label span,
[data-testid="stMain"] [data-testid="stWidgetLabel"] p,
[data-testid="stMain"] [data-testid="stWidgetLabel"] label,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] li {
  color:#273651 !important;
}
[data-testid="stMain"] [data-testid="stTabs"] [role="tab"][aria-selected="true"],
[data-testid="stMain"] [data-testid="stTabs"] [role="tab"][aria-selected="true"] p,
[data-testid="stMain"] [data-testid="stTabs"] [role="tab"][aria-selected="true"] span {
  color:#6358e8 !important;
}
[data-testid="stMain"] [data-testid="stRadio"] > div { gap: 14px; }
[data-testid="stMain"] [data-testid="stRadio"] label {
  border:1px solid #d9e1f2 !important; padding:7px 12px !important;
  border-radius:11px !important; background:#fff !important;
}
[data-testid="stMain"] textarea,
[data-testid="stMain"] input {
  background:#ffffff !important; color:#18263b !important;
  border:1px solid #d4dced !important;
}
[data-testid="stMain"] textarea::placeholder {color:#718098 !important;}
[data-testid="stMain"] [data-testid="stForm"] {
  border: 1px solid #e1e7f3; background:#fff; border-radius:16px;
  padding:16px 18px 20px;
}
[data-testid="stMain"] [data-testid="stFormSubmitButton"] button[kind="primary"],
[data-testid="stMain"] button[kind="primary"] {
  background:#6358e8 !important; color:#fff !important;
  border:0 !important; border-radius:10px !important; font-weight:700 !important;
}
[data-testid="stMain"] [data-testid="stFormSubmitButton"] button[kind="primary"] p,
[data-testid="stMain"] button[kind="primary"] p {color:#fff !important;}
[data-testid="stSidebar"] { background: #11203a !important; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] h3 { color:#e9f0ff !important; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
[data-testid="stSidebar"] small { color:#a9b9d3 !important; }
[data-testid="stSidebar"] input,
[data-testid="stSidebar"] [data-baseweb="select"] > div {
  background:#182a49 !important; color:#f0f4ff !important;
  border-color:#2d4065 !important;
}
[data-testid="stSidebar"] [data-baseweb="select"] span { color:#f0f4ff !important; }
.rag-hero {background:linear-gradient(110deg,#1c2a52,#443b9d);
  padding:25px 28px;border-radius:17px;color:#fff;margin-bottom:17px;
  box-shadow:0 8px 22px rgba(39,48,110,.13)}
.rag-hero h1 { font-size:27px;margin:0 0 6px 0;color:#fff !important;
  font-weight:760;letter-spacing:-.4px;}
.rag-hero p {color:#d7dfff !important;margin:0;font-size:14px;}
.rag-card {background:#fff;border:1px solid #e5e9f4;border-radius:15px;
  padding:16px 20px;margin:9px 0;box-shadow:0 3px 14px rgba(30,46,86,.03);}
.rag-tag {display:inline-block;background:#f0eeff;color:#5549d0;border-radius:9px;
  padding:3px 9px;font-size:12px;font-weight:650;margin-right:7px;}
.rag-muted {color:#6a7b92;font-size:13px;}
.rag-source {background:#fff;border:1px solid #e6e8f4;border-radius:12px;
  padding:12px 15px;margin-bottom:10px;line-height:1.55;overflow-wrap:anywhere;}
.rag-highlight {background:#fff3a0;color:#1e2843;border-radius:3px;padding:1px 2px;
  box-shadow:inset 0 -1px 0 #ead46e;}
.rag-noresult {background:#fff;border:1px dashed #b9c2d8;padding:30px;
  text-align:center;border-radius:14px;color:#65748d;}
[data-testid="stMetric"] {border:1px solid #e5e9f4;background:#fff;border-radius:11px;
  padding:10px 14px;}
/* Support narrow screens without losing tab labels. */
@media(max-width:800px) {
  .rag-hero {padding:16px;}
  .rag-hero h1 {font-size:20px;}
  [data-testid="stMain"] [data-testid="stTabs"] [role="tab"] {font-size:12px !important;}
}
</style>
""", unsafe_allow_html=True)

LABELS = {"naive": "Naive RAG", "hyde": "HyDE", "graphrag": "Hybrid GraphRAG"}
CHOICES = ["Cả 3 phương pháp", "Naive RAG", "HyDE", "Hybrid GraphRAG"]

if "rag_results" not in st.session_state:
    st.session_state.rag_results = {}
if "rag_question" not in st.session_state:
    st.session_state.rag_question = ""
if "rag_history" not in st.session_state:
    st.session_state.rag_history = []

with st.sidebar:
    st.markdown("### 🧠 RAG LAB")
    st.caption("Retrieval-Augmented Generation")
    st.divider()
    url = st.text_input("Địa chỉ FastAPI", value=base_url(), key="api_url")
    endpoint_override = os.getenv("RAG_QUERY_PATH", "").strip()
    spec = inspect_api(url)
    available_query = find_routes(spec, "query")
    available_upload = find_routes(spec, "upload")
    routes = [endpoint_override] if endpoint_override else available_query
    if not routes:
        routes = ["/api/query", "/query", "/api/ask", "/ask"]
    selected = st.selectbox("Endpoint hỏi đáp", options=routes, index=0, key="rag_route")
    sse_path = st.text_input("Endpoint SSE (tùy chọn)", value=os.getenv("RAG_STREAM_PATH", ""), key="rag_sse_path", help="Chỉ bật nếu API cũ hỗ trợ POST trả text/event-stream")
    use_sse = st.checkbox("Streaming token qua SSE", disabled=not bool(sse_path))
    upload_routes = [os.getenv("RAG_UPLOAD_PATH", "")] if os.getenv("RAG_UPLOAD_PATH") else available_upload
    upload_route = st.selectbox("Endpoint nạp tài liệu", options=[""] + [x for x in upload_routes if x], key="rag_upload_route")
    st.caption("FastAPI: Đã đọc /openapi.json" if spec else "FastAPI: Chưa kết nối được /openapi.json. Hãy bật backend cũ trước khi hỏi đáp.")
    if spec:
        st.success("Đã đọc FastAPI OpenAPI", icon="✅")
    st.divider()
    st.markdown("**Đang sử dụng**")
    st.caption("LLM: Qwen2.5-3B / Ollama")
    st.caption("Embedding: BGE-M3 · FAISS")
    st.caption("Graph: Neo4j · Hybrid GraphRAG")
    st.caption("Mọi câu trả lời lấy từ backend thật; không sinh kết quả mẫu.")
    if st.button("Xóa kết quả phiên này", use_container_width=True):
        st.session_state.rag_results = {}
        st.session_state.rag_history = []
        st.rerun()

st.markdown('''<div class="rag-hero"><h1>RAG LAB · Thử nghiệm hệ thống RAG</h1><p>Naive RAG · HyDE · Hybrid GraphRAG &nbsp; | &nbsp; Qwen2.5-3B + BGE-M3 + FAISS + Neo4j</p></div>''', unsafe_allow_html=True)

panel_qa, panel_sources, panel_graph, panel_upload, panel_legacy = st.tabs(["💬 Hỏi đáp", "📚 Citation highlighting", "🕸️ Graph visualization", "📥 Nạp tài liệu", "🖥️ Giao diện web cũ"])

with panel_qa:
    if not spec:
        st.warning("Chưa kết nối FastAPI tại " + url + ". Giao diện vẫn hiển thị nhưng truy vấn RAG sẽ không chạy cho tới khi backend cũ được khởi động.", icon="⚠️")
    with st.form("rag_ask_form", clear_on_submit=False):
        question = st.text_area("Câu hỏi", value=st.session_state.rag_question, height=115, placeholder="Nhập câu hỏi về tài liệu doanh nghiệp hoặc kho tri thức…")
        pick = st.radio("Chọn phương pháp truy xuất", CHOICES, horizontal=True, index=0)
        submit = st.form_submit_button("🚀 Thử nghiệm", type="primary", use_container_width=True)
    if submit:
        st.session_state.rag_question = question.strip()
        methods = ["naive", "hyde", "graphrag"] if pick == CHOICES[0] else [key for key, label in LABELS.items() if label == pick]
        if not question.strip():
            st.warning("Hãy nhập câu hỏi trước khi thử nghiệm.")
        else:
            st.session_state.rag_results = {}
            with st.status("Đang truy vấn backend RAG LAB…", expanded=True) as status:
                for method in methods:
                    st.write(f"Đang chạy {LABELS[method]}…")
                    started = time.perf_counter()
                    try:
                        if use_sse and sse_path:
                            stream_holder = st.empty()
                            ret = stream_query(url, sse_path, question.strip(), method, spec, on_token=lambda txt: stream_holder.markdown(txt))
                        else:
                            ret = query(url, selected, question.strip(), method, spec)
                        ret["latency"] = ret.get("latency") or round(time.perf_counter()-started, 2)
                        st.session_state.rag_results[method] = ret
                        st.write(f"✓ {LABELS[method]}: {len(ret['sources'])} nguồn")
                    except Exception as exc:
                        st.session_state.rag_results[method] = {"method":method, "error":str(exc), "sources":[], "answer":"", "graph":{}, "relations":[]}
                        st.error(f"{LABELS[method]}: {exc}")
                status.update(label="Đã thực hiện xong các yêu cầu", state="complete")
            st.session_state.rag_history.append({"question":question.strip(), "results":list(methods)})

    results = st.session_state.rag_results
    if not results:
        st.markdown('<div class="rag-noresult">Nhập câu hỏi và chọn phương pháp để xem câu trả lời, nguồn truy xuất và đồ thị quan hệ.</div>', unsafe_allow_html=True)
    else:
        if len(results) > 1:
            cols = st.columns(len(results), gap="medium")
        else:
            cols = [st.container()]
        for (method, result), col in zip(results.items(), cols):
            with col:
                st.markdown(f'<div class="rag-card"><span class="rag-tag">{html.escape(LABELS[method])}</span><span class="rag-muted">{html.escape(str(result.get("latency") or "—"))} giây · {len(result.get("sources",[]))} nguồn</span></div>', unsafe_allow_html=True)
                if result.get("error"):
                    st.error(result["error"])
                else:
                    st.markdown("**Câu trả lời**")
                    st.markdown(result.get("answer") or "_Backend không trả trường `answer` (xem JSON ở mục chẩn đoán)._", unsafe_allow_html=False)
                    with st.expander(f"📑 Xem {len(result.get('sources',[]))} nguồn truy xuất", expanded=False):
                        for src in result.get("sources",[])[:12]:
                            score = src.get("score")
                            srcid = src.get("chunk_id")
                            st.caption(f"[{src['rank']}] {src['title']} · chunk: {srcid or 'N/A'} · score: {score if score is not None else 'N/A'}")
                    if result.get("hypothesis"):
                        with st.expander("🔍 Đoạn giả định HyDE"):
                            st.text(result["hypothesis"])
                    if result.get("relations"):
                        with st.expander("🕸️ Quan hệ GraphRAG"):
                            st.json(result["relations"][:15])
                    with st.expander("🛠 Phản hồi JSON (chẩn đoán)"):
                        st.json(result.get("raw", {}))

with panel_sources:
    results = st.session_state.rag_results
    good = [(key,val) for key,val in results.items() if val.get("sources")]
    if not good:
        st.info("Cần một lần truy vấn có dữ liệu nguồn. Backend phải trả `sources`/`retrieved_contexts` gồm nội dung chunk.")
    else:
        chosen = st.selectbox("Xem bằng chứng của phương pháp", [k for k,_ in good], format_func=lambda x: LABELS[x], key="src_method")
        r = results[chosen]
        st.caption("Chỉ trích dẫn backend trả về mới được coi là nguồn. Nếu thiếu quote, phần tô vàng chỉ là từ khóa hỗ trợ đọc, không xác nhận phát biểu đúng.")
        for source in r.get("sources", []):
            snippet, evidence_label = highlight_source(source.get("text", ""), source.get("quote", ""), st.session_state.rag_question)
            source_title = html.escape(source.get("title", "Nguồn"))
            sid = html.escape(source.get("chunk_id", ""))
            score = source.get("score")
            meta = f"{html.escape(str(score))}" if score is not None else "N/A"
            st.markdown(f'<div class="rag-source"><b>[{source["rank"]}] {source_title}</b><br><span class="rag-muted">chunk_id: {sid or "không có"} · similarity: {meta} · {html.escape(evidence_label)}</span><hr style="border:0;border-top:1px solid #eff1f7">{snippet if snippet else "<i>Backend chưa trả văn bản nguồn.</i>"}</div>', unsafe_allow_html=True)

with panel_graph:
    results = st.session_state.rag_results
    options = [k for k in results if not results[k].get("error")]
    if not options:
        st.info("Hãy thực hiện truy vấn Hybrid GraphRAG để xem đồ thị thực tế.")
    else:
        chosen = st.selectbox("Nguồn đồ thị", options, index=(options.index("graphrag") if "graphrag" in options else 0), format_func=lambda k: LABELS[k], key="graph_method")
        data = results[chosen]
        nodes, edges = parse_graph(data)
        origin = "Quan hệ backend trả về"
        if not edges:
            chunk_ids = [src.get("chunk_id", "") for src in data.get("sources", [])]
            nodes, edges, origin = fetch_neo4j_for_chunks(chunk_ids)
        st.caption(origin)
        if not edges:
            st.warning("Chưa có quan hệ liên kết với câu trả lời. Không tạo dữ liệu đồ thị giả.")
        else:
            a,b,c = st.columns(3)
            a.metric("Thực thể hiển thị",len(nodes))
            b.metric("Quan hệ hiển thị",len(edges))
            c.metric("Chunk nguồn",len([s for s in data.get("sources",[]) if s.get("chunk_id")]))
            fig = plot_graph(nodes, edges)
            if fig is not None:
                st.plotly_chart(fig, use_container_width=True, config={"displaylogo":False})
            st.dataframe(edges, use_container_width=True, hide_index=True)
            st.caption("Đồ thị do LLM trích xuất có thể chứa quan hệ sai; hãy đối chiếu các đoạn tài liệu trước khi dẫn chứng.")

with panel_upload:
    st.markdown("**Thêm PDF, DOCX hoặc TXT vào kho mở rộng của website**")
    st.caption("Giữ nguyên cơ chế upload/index của FastAPI hiện tại; không thêm file trực tiếp vào FAISS hay sửa 80 câu benchmark.")
    docs = st.file_uploader("Chọn tài liệu", type=["pdf", "docx", "txt"], accept_multiple_files=True)
    if st.button("Tải lên và xử lý", disabled=not docs or not upload_route):
        for file in docs or []:
            try:
                response = upload(url, upload_route, file.name, file.getvalue())
                st.success(f"Đã gửi {file.name} đến backend")
                st.json(response)
            except Exception as exc:
                st.error(f"{file.name}: {exc}")
    if not upload_route:
        st.warning("Backend chưa khai báo endpoint nạp tài liệu. Hãy đặt `RAG_UPLOAD_PATH` trong .env nếu đã có API upload.")

with panel_legacy:
    legacy = os.getenv("RAG_OLD_WEB_URL", "http://localhost:3000")
    st.markdown("**Xem chính xác giao diện Next.js cũ**")
    st.caption("Nếu website Next.js trước đây vẫn chạy, bạn có thể mở nguyên giao diện trong tab này trong khi chuyển sang Streamlit.")
    if st.checkbox("Nhúng website cũ", value=False):
        if legacy.startswith(("http://", "https://")):
            if hasattr(st, "iframe"):
                st.iframe(legacy, height=770, scrolling=True)
            else:
                import streamlit.components.v1 as components
                components.iframe(legacy, height=770, scrolling=True)
        else:
            st.warning("RAG_OLD_WEB_URL không hợp lệ")
    st.code(legacy)
