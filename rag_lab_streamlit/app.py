"""Streamlit RAG Lab: 3 legacy methods + isolated official Microsoft GraphRAG.

Start existing FastAPI GPU backend (port 8000) for classic methods.
Microsoft GraphRAG runs official CLI from separate Python 3.11+ virtualenv.
"""
import html
import json
import time
from pathlib import Path

import requests
import streamlit as st
import pandas as pd

import classic_api as api
import ms_official as ms
from styles import CSS

st.set_page_config(page_title='RAG LAB • Streamlit + Microsoft GraphRAG',
                   layout='wide', page_icon='🧠', initial_sidebar_state='expanded')
st.markdown(CSS, unsafe_allow_html=True)

COLORS = {'naive':'#2F69D5', 'hyde':'#6C48CE', 'graphrag':'#148357'}
LABELS = {'naive':'Naive RAG', 'hyde':'HyDE', 'graphrag':'Hybrid GraphRAG'}


def head(eyebrow, title, sub):
    st.markdown(f'<div class="rag-eyebrow">{html.escape(eyebrow)}</div><div class="rag-head">{html.escape(title)}</div><div class="rag-sub">{html.escape(sub)}</div>',unsafe_allow_html=True)


def get_backend_health():
    try: return api.get('/api/health',timeout=3), None
    except Exception as e: return None,str(e)


def language_from_question(q):
    # approximate language hint; the existing v3 classic backend has a fuller detector
    q2=q.lower()
    vi = any(c in q2 for c in 'ăâđêôơưáàảãạếềểễệíìỉĩịóòỏõọúùủũụýỳỷỹỵ')
    vi |= sum((' '+w+' ') in (' '+q2+' ') for w in
              ('là','gì','của','cần','thế','nào','tại','sao','những','bao','nhiêu','được','không','cho','về'))>=2
    return 'vi' if vi else 'en'


def render_sources(sources):
    if not sources:
        st.caption('Chưa có nguồn truy xuất được backend trả về.')
        return
    st.markdown(f'**Nguồn truy xuất ({len(sources)})** — giữ nguyên ngôn ngữ nguồn')
    for j,s in enumerate(sources,1):
        title=s.get('file_name','Nguồn')
        score=s.get('score')
        with st.expander(f"{j}. {title} · {s.get('origin','')}"+(f' · score {score:.3f}' if isinstance(score,(float,int)) else '')):
            st.caption('Chunk: '+str(s.get('chunk_id','')))
            st.text(s.get('text',''))


def show_classic_result(data):
    secs=data.get('elapsed_seconds',None)
    if secs is not None: st.caption(f'⏱ {secs:.2f} giây · Qwen / Ollama')
    st.markdown('**Câu trả lời**')
    st.markdown(data.get('answer') or 'Không có nội dung')
    if data.get('timings'):
        with st.expander('Thời gian từng công đoạn'):
            st.json(data['timings'])
    render_sources(data.get('sources',[]))
    if data.get('hypothetical_document'):
        with st.expander('Văn bản giả định HyDE'):
            st.text(data['hypothetical_document'])
    if data.get('relations'):
        with st.expander(f"Quan hệ Neo4j được sử dụng ({len(data['relations'])})"):
            st.dataframe(pd.DataFrame(data['relations']),use_container_width=True,hide_index=True)


def classic_page():
    health,err=get_backend_health()
    head('RAG LAB / TRANG THỬ NGHIỆM','Thử nghiệm và kiểm thử hệ thống RAG',
         'Đặt câu hỏi, chọn Naive RAG / HyDE / Hybrid GraphRAG hoặc cả ba. Streaming câu trả lời và giữ nguyên nguồn truy xuất.')
    if err: st.error('Backend RAG LAB chưa hoạt động ở http://127.0.0.1:8000. Hãy chạy launcher GPU trước. '+err)
    else:
        st.success('Backend kết nối · Ollama: '+('sẵn sàng' if health.get('ollama_ready') else 'chưa hoạt động')+' · model: '+str(health.get('model')))

    left,right=st.columns([4,2])
    with right:
        sample=[]
        if not err:
            try: sample=api.get('/api/questions',timeout=4).get('questions',[])
            except Exception: pass
        opts=['— Tự nhập câu hỏi —']+[f"{x['id']}: {x['question']}" for x in sample]
        selected=st.selectbox('Câu hỏi mẫu từ benchmark',opts,index=0)
        if selected!=opts[0]:
            st.session_state['classic_question']=next((x['question'] for x in sample if selected.startswith(x['id']+':')),selected)
    with left:
        question=st.text_area('Câu hỏi',height=105,key='classic_question',placeholder='Nhập câu hỏi tiếng Việt hoặc tiếng Anh...')
    methods=st.multiselect('Phương pháp',list(LABELS),default=list(LABELS),format_func=lambda m:LABELS[m])
    if st.button('▶ Thử nghiệm',type='primary',disabled=bool(err or not question.strip() or not methods),use_container_width=True):
        st.session_state['classic_results']={}
        st.session_state['classic_logs']=[]
        st.session_state['classic_question_last']=question
        cols=st.columns(len(methods))
        placeholders={}
        for col,method in zip(cols,methods):
            with col:
                st.markdown(f'<div class="rag-tile"><span class="rag-title rag-method-{method}">{LABELS[method]}</span></div>',unsafe_allow_html=True)
                placeholders[method]=st.empty()
                placeholders[method].info('Đang chờ...')
        accum={m:'' for m in methods}
        with st.status('Đang truy xuất nguồn và sinh câu trả lời...',expanded=False) as status:
            try:
                for event,item in api.stream_answers(question,methods):
                    method=item.get('method')
                    if event != 'token':
                        st.session_state['classic_logs'].append({'event':event,'method':method or '',
                            'message':item.get('message') or item.get('error') or event})
                    if event in ('phase','progress') and method in placeholders:
                        placeholders[method].info(item.get('message','Đang xử lý...'))
                    elif event=='token' and method in placeholders:
                        accum[method]+=item.get('delta','')
                        placeholders[method].markdown(accum[method]+'▌')
                    elif event=='result' and method in placeholders:
                        st.session_state['classic_results'][method]=item
                        placeholders[method].markdown(item.get('answer',''))
                    elif event=='method_error' and method in placeholders:
                        placeholders[method].error(item.get('error','Lỗi xử lý'))
                    elif event=='finished':
                        status.update(label='Đã xong',state='complete')
            except Exception as exc:
                status.update(label='Đã dừng do lỗi',state='error')
                st.error(str(exc))
        # After rerun, show source expanders on completed cards.
        st.rerun()

    results=st.session_state.get('classic_results',{})
    if results:
        st.subheader('Kết quả truy vấn')
        cols=st.columns(len(results))
        for col,(method,record) in zip(cols,results.items()):
            with col:
                st.markdown(f'<div class="rag-tile"><span class="rag-title rag-method-{method}">{LABELS[method]}</span></div>',unsafe_allow_html=True)
                show_classic_result(record)
    if st.session_state.get('classic_logs'):
        with st.expander(f"Nhật ký xử lý ({len(st.session_state['classic_logs'])})"):
            st.dataframe(pd.DataFrame(st.session_state['classic_logs']), use_container_width=True, hide_index=True)


def _upload_classic_docs(uploads, copy_to_ms):
    try:
        outcome=api.upload_documents(uploads)
        st.success(f"Backend nhận {outcome.get('queued_files',len(uploads))} file. Job: {outcome['job_id']}")
        if copy_to_ms:
            for f in uploads:
                try:
                    r=ms.add_document(f.name,f.getvalue())
                    st.caption(f"Microsoft: {r['status']} – {f.name}")
                except Exception as exc:
                    st.warning(f'Microsoft không sao chép được {f.name}: {exc}')
        st.session_state['classic_ingest_job']=outcome['job_id']
    except Exception as exc:
        st.error(f'Không nạp được tài liệu: {exc}')


def _job_panel(job_id):
    st.markdown('#### Tiến độ lập chỉ mục FAISS + Neo4j')
    progress=st.progress(0,text='Đang đọc trạng thái...')
    message=st.empty()
    items=st.empty()
    for _ in range(3600):
        try:
            j=api.get(f'/api/ingest/jobs/{job_id}',timeout=20)
        except Exception as exc:
            st.error('Không đọc được tiến độ: '+str(exc)); break
        percent=float(j.get('overall_percent') or (100*j.get('processed',0)/max(1,j.get('total',1))))
        progress.progress(max(0,min(100, int(percent))),text=f"Đang xử lý {j.get('processed',0)}/{j.get('total',0)} tài liệu — {percent:.1f}%")
        message.info(j.get('progress','')+' · '+str(j.get('phase','')))
        if j.get('files'):
            with items.container():
                for d in j['files']:
                    st.caption(f"{d.get('name','')} · {d.get('status','')} · {d.get('percent',0)}% · {d.get('chunks',0)} chunks")
        if j.get('state')=='finished':
            st.success(f"Hoàn thành: {j.get('success',0)} file; trùng: {j.get('skipped',0)}; lỗi: {j.get('failed',0)}")
            break
        time.sleep(1.5)



@st.fragment(run_every="2s")
def live_ingestion_status():
    """Nonblocking progress refresh: server remains free while adding many files."""
    job_id=st.session_state.get('classic_ingest_job')
    if not job_id: return
    try:
        j=api.get(f'/api/ingest/jobs/{job_id}',timeout=8)
    except Exception as exc:
        st.warning('Không đọc được trạng thái công việc: '+str(exc))
        return
    percent=float(j.get('overall_percent') or (100*j.get('processed',0)/max(1,j.get('total',1))))
    st.markdown('### Tiến độ nạp tài liệu vào FAISS + Neo4j')
    st.progress(max(0,min(100,int(percent))),text=f"{j.get('processed',0)}/{j.get('total',0)} tài liệu • {percent:.1f}%")
    st.caption(str(j.get('progress',''))+' • giai đoạn '+str(j.get('phase','')))
    if j.get('files'):
        st.dataframe(pd.DataFrame([{'Tài liệu':d.get('name',''),'Trạng thái':d.get('status',''),
                                   'Giai đoạn':d.get('phase',''),'Tiến độ %':d.get('percent',0),
                                   'Chunks':d.get('chunks',0)} for d in j['files']]),
                     use_container_width=True,hide_index=True)
    if j.get('state')=='finished':
        st.success(f"Hoàn tất: {j.get('success',0)} file thành công, {j.get('skipped',0)} trùng, {j.get('failed',0)} lỗi")

def docs_page():
    head('RAG LAB / KHO TRI THỨC','Quản lý tài liệu',
         'Nạp nhiều PDF/DOCX/TXT vào FAISS + Neo4j của ba phương pháp cũ. Có thể sao chép vào workspace Microsoft riêng.')
    old=st.container(border=True)
    with old:
        st.markdown('### Tải tài liệu vào Naive RAG, HyDE, Hybrid GraphRAG')
        files=st.file_uploader('Chọn nhiều PDF / DOCX / TXT',type=['pdf','docx','txt'],accept_multiple_files=True,key='classic_files')
        copy=st.checkbox('Đồng thời sao chép tài liệu vào workspace Microsoft GraphRAG (chưa tự chạy index)',value=True)
        if st.button('Nạp vào FAISS + Neo4j',type='primary',disabled=not files):
            _upload_classic_docs(files,copy)
        if st.button('Tải lại trạng thái / thống kê'):
            try: st.json(api.get('/api/documents'))
            except Exception as exc: st.error(str(exc))
        live_ingestion_status()
    st.info('Kho Microsoft GraphRAG là độc lập: tài liệu sao chép phải được nhấn “Lập chỉ mục” bên trang Microsoft mới xuất hiện trong Local/Global Search.')


def _stream_command(args, title):
    """Actual CLI live output; returns success only if CLI exited 0."""
    panel=st.empty()
    logbox=st.empty()
    lines=[]
    started=time.perf_counter()
    panel.info(title)
    proc=ms.command_run(args)
    code=None
    try:
        for line in proc.stdout:
            clean=line.rstrip('\r\n')
            if clean:
                lines.append(clean)
                logbox.code('\n'.join(lines[-16:]),language='text')
                panel.info(f'{title} · {time.perf_counter()-started:.0f}s · {clean[:110]}')
        code=proc.wait()
    finally:
        if proc.poll() is None:
            proc.terminate()
    if code==0:
        panel.success(f'Hoàn thành · {time.perf_counter()-started:.1f}s')
        return True, '\n'.join(lines)
    else:
        panel.error(f'Lệnh GraphRAG thất bại (exit code {code}). Xem log.')
        return False,'\n'.join(lines)


def _ms_setup():
    ms.ensure_workspace()
    st.markdown('#### Bước 1 · Khởi tạo Microsoft GraphRAG chính thức')
    st.caption('Thư viện microsoft/graphrag==3.3.0. Gọi trực tiếp CLI graphrag init/index/query; không sử dụng pipeline tự chế.')
    c1,c2=st.columns(2)
    with c1: model=st.text_input('Ollama LLM',value='qwen2.5:3b',help='Qwen 3B có thể lỗi JSON trong Microsoft GraphRAG. 7B đáng tin hơn nhưng nặng trên máy 4 GB VRAM.')
    with c2: embed=st.text_input('Ollama embedding',value='bge-m3')
    if not (ms.WORKSPACE/'settings.yaml').exists():
        if st.button('Tạo settings.yaml bằng graphrag init',type='primary'):
            try:
                ok,output=_stream_command(['init','--model',model,'--embedding',embed], 'Đang chạy graphrag init')
                if ok:
                    ms.configure_from_init(model,embed)
                    st.success('Đã cấu hình Ollama local, BGE-M3 1024 chiều và chunk 512/overlap 128.')
            except Exception as exc: st.error(f'Khởi tạo chưa thành công: {exc}')
    else:
        st.success('Đã có settings.yaml cho Microsoft GraphRAG.')
        if st.button('Cập nhật model Ollama trong cấu hình'):
            try:
                ms.configure_from_init(model,embed)
                st.success('Đã cập nhật.')
            except Exception as exc:st.error(str(exc))
        with st.expander('Xem cấu hình (không chứa key API)'):
            config=(ms.WORKSPACE/'settings.yaml').read_text(encoding='utf-8')
            st.code(config[:16000],language='yaml')
    st.caption('Cần Ollama đang chạy và hai model đã pull: `ollama pull qwen2.5:3b` và `ollama pull bge-m3`.')


def ms_page():
    head('RAG LAB / MICROSOFT GRAPHRAG','Microsoft GraphRAG – khu thử nghiệm riêng',
         'Local Search · Global Search · DRIFT Search. GraphRAG chính thức lưu index Parquet/LanceDB riêng, không ghi vào FAISS hay Neo4j cũ.')
    ms.ensure_workspace()
    try:
        h=ms.cli_help()
        st.success('Microsoft GraphRAG CLI đã cài đặt.' if h.returncode==0 else 'CLI có thể chưa sẵn sàng: '+h.stdout[:300])
    except Exception as exc: st.error('Chưa cài Microsoft GraphRAG: '+str(exc)); return
    tabs=st.tabs(['🔎 Hỏi đáp Microsoft','📚 Tài liệu riêng','⚙️ Khởi tạo & lập chỉ mục','📊 Kho tri thức & nguồn'])
    with tabs[0]:
        st.markdown('### Hỏi đáp bằng Microsoft GraphRAG')
        ready=ms.current_index_ready()
        if not ready: st.warning('Chưa có index Microsoft GraphRAG hợp lệ. Thêm tài liệu → Khởi tạo → Lập chỉ mục trước.')
        q=st.text_area('Nhập câu hỏi',placeholder='Các trách nhiệm chính của Board of Directors là gì?',key='ms_question',height=105)
        method=st.radio('Chế độ tìm kiếm', ['local','global','drift'],horizontal=True,
                         format_func=lambda m:{'local':'Local Search','global':'Global Search','drift':'DRIFT Search'}[m])
        st.caption('Local: tập trung thực thể/đoạn nguồn · Global: tổng hợp cộng đồng · DRIFT: truy vấn mở rộng. Kết quả từ GraphRAG chính thức, không dùng ba pipeline cũ.')
        if st.button('▶ Truy vấn Microsoft GraphRAG',type='primary',disabled=not(q.strip() and ready)):
            lang=language_from_question(q)
            response_type=('Trả lời hoàn toàn bằng tiếng Việt; nêu nguồn/citation khi có.'
                          if lang=='vi' else 'Answer entirely in English with citations when available.')
            ok,output=_stream_command(['query','--method',method,'--response-type',response_type,'--streaming',q],
                                      f'Đang chạy GraphRAG {method.upper()} ...')
            if ok:
                st.session_state['ms_last_answer']=output
                st.session_state['ms_last_method']=method
        if st.session_state.get('ms_last_answer'):
            st.markdown('**Kết quả gần nhất (nguyên văn CLI Microsoft GraphRAG)**')
            st.text_area('Kết quả và các citation do Microsoft GraphRAG sinh ra',
                         st.session_state['ms_last_answer'],height=320)
            st.caption('Nguồn bên dưới hiển thị bản gốc, không dịch. Trích dẫn do GraphRAG sinh ra cần được đối chiếu tài liệu.')
    with tabs[1]:
        st.markdown('### Nạp tài liệu vào kho Microsoft riêng')
        upl=st.file_uploader('Chọn Word/PDF/TXT (không ghi đè kho cũ)',type=['pdf','docx','txt'],
                             accept_multiple_files=True,key='ms_docs')
        if st.button('Lưu tài liệu cho Microsoft',disabled=not upl,type='primary'):
            for f in upl:
                try:
                    res=ms.add_document(f.name,f.getvalue())
                    if res['status']=='added':st.success(f"{f.name} → {res['characters']:,} ký tự")
                    else:st.info(f'{f.name}: đã tồn tại, không nạp trùng')
                except Exception as exc:st.error(f'{f.name}: {exc}')
        st.divider()
        st.markdown('#### Nhập từ dữ liệu dự án có sẵn')
        if st.button('Đồng bộ các tài liệu đã thêm trong RAG LAB cũ'):
            try:
                result,note=ms.import_classic_overlay(15)
                st.success(f'{note}. Thêm {sum(x["status"]=="added" for x in result)} tài liệu.')
            except Exception as exc:st.error(str(exc))
        with st.expander('Nhập từ thư mục PDF/DOCX/TXT trong dự án'):
            folder=st.text_input('Thư mục',value=str(ms.ROOT/'data'/'raw'))
            maxfiles=st.number_input('Số file tối đa trong lần nhập',min_value=1,max_value=100,value=5)
            if st.button('Đọc từ thư mục'):
                try:
                    r=ms.import_directory(folder,int(maxfiles))
                    st.success(f'Đã kiểm tra {len(r)} tài liệu, thêm mới {sum(x["status"]=="added" for x in r)}')
                except Exception as exc:st.error(str(exc))
        d=ms.load_manifest()['documents']
        st.caption(f'{len(d)} tài liệu đã chuẩn bị cho Microsoft GraphRAG. Mỗi lần bấm lập chỉ mục sẽ đọc lại toàn bộ kho riêng.')
        if d:
            st.dataframe(pd.DataFrame(d)[['name','characters','added_at']],use_container_width=True,hide_index=True)
    with tabs[2]:
        _ms_setup()
        st.divider()
        st.markdown('#### Bước 2 · Lập chỉ mục thực sự')
        n=len(ms.load_manifest()['documents'])
        st.info(f'{n} tài liệu đã chuẩn bị. Microsoft GraphRAG tạo entities, relationships, communities, community reports và embeddings.')
        if n>25:
            st.warning('Máy 8 GB RAM: không nên xử lý quá 25 file cùng lúc ở giai đoạn thử nghiệm.')
        strategy=st.selectbox('Phương pháp tạo graph', ['standard','fast'],
                               help='Standard dùng LLM trích xuất thực thể/quan hệ; fast dùng NLP và thường nhanh nhưng khác cách trích xuất.')
        acknowledge=st.checkbox('Tôi hiểu: indexing có thể rất lâu, cần Ollama và có thể lỗi JSON với Qwen2.5-3B. Không sửa FAISS/Neo4j cũ.')
        if st.button('▶ Bắt đầu graphrag index',type='primary',disabled=not(n and acknowledge and (ms.WORKSPACE/'settings.yaml').exists())):
            try:
                ok,output=_stream_command(['index','--method',strategy], f'Đang lập chỉ mục MS GraphRAG {strategy}...')
                if ok:
                    ms.mark_index_success(strategy)
                    if ms.current_index_ready():st.success('Đã tạo xong entities.parquet và community_reports.parquet. Có thể hỏi Microsoft GraphRAG.')
                    else:st.warning('CLI chạy xong nhưng thiếu Parquet kỳ vọng. Xem output và nhật ký; chưa thể xác nhận sẵn sàng.')
            except Exception as exc:st.error(str(exc))
        st.caption('Việc bổ sung tài liệu mới cần chạy index/update riêng. Workspace này tách biệt hoàn toàn benchmark cũ.')
    with tabs[3]:
        stats=ms.count_artifacts(); docs=ms.load_manifest()['documents']
        a,b,c=st.columns(3)
        a.metric('Tài liệu Microsoft',len(docs))
        b.metric('Bảng Parquet',len(stats))
        c.metric('Index', 'Sẵn sàng' if ms.current_index_ready() else 'Chưa có')
        state=ms.latest_index_state()
        if state and len(docs)>state['document_count']:
            st.warning('Có tài liệu mới sau lần index gần nhất. Hãy chạy lại lập chỉ mục.')
        if stats:
            st.dataframe(pd.DataFrame([{'table':k,'size_MB':round(v/1048576,3)} for k,v in stats.items()]),use_container_width=True,hide_index=True)
            names=['entities','relationships','communities','community_reports','text_units']
            kind=st.selectbox('Xem bảng dữ liệu thực tế',names)
            f=ms.WORKSPACE/'output'/(kind+'.parquet')
            if f.is_file():
                try:
                    frame=pd.read_parquet(f)
                    st.write('Số dòng:',len(frame))
                    st.dataframe(frame.head(30),use_container_width=True)
                except Exception as exc:st.error(str(exc))
        if docs:
            which=st.selectbox('Văn bản nguồn gốc được đưa vào Microsoft',list(range(len(docs))),format_func=lambda idx:docs[idx]['name'])
            entry=docs[which]
            filepath=ms.WORKSPACE/entry['input']
            if filepath.is_file():
                with st.expander('Xem văn bản nguyên gốc',expanded=False):
                    st.text(filepath.read_text(encoding='utf-8')[:18000])
        st.caption('Đây là văn bản đầu vào / bảng index, không có nghĩa mọi dòng đều được sử dụng để trả lời một câu hỏi cụ thể.')


def benchmark_page():
    head('RAG LAB / BÁO CÁO','Kết quả benchmark 80 câu',
         'Kết quả có sẵn là snapshot nghiên cứu; trang này chỉ đọc, không thay đổi dự đoán hay điểm RAGAS.')
    benchmark=ms.ROOT/'data'/'evaluation'/'benchmark_80q_qwen3b'
    found=list(benchmark.rglob('02_summary_matched.csv')) if benchmark.is_dir() else []
    if found:
        st.dataframe(pd.read_csv(found[0]),use_container_width=True)
        st.caption('Các giá trị chỉ so sánh cùng bộ câu hỏi chung trên từng tiêu chí. Không coi missing là 0.')
    else:
        st.info('Không thấy file 02_summary_matched.csv tại đường dẫn benchmark hiện tại.')
    st.markdown('**Cấu hình benchmark**: Qwen2.5-3B CPU, context 8192, 80 câu × 3 phương pháp. RAG LAB GPU hiện tại là phiên bản thử nghiệm khác.')


def health_page():
    head('RAG LAB / HỆ THỐNG','Trạng thái & cấu hình','Đối chiếu backend cũ, Ollama và Microsoft GraphRAG. Không thay đổi kho nghiên cứu.')
    health,err=get_backend_health()
    st.subheader('Ba phương pháp cũ')
    st.json(health if not err else {'error':err})
    st.subheader('Microsoft GraphRAG')
    try:
        r=ms.cli_help()
        st.success('graphrag CLI đã được cài, đường dẫn: '+ms.graphrag_exe() if r.returncode==0 else r.stdout[:250])
    except Exception as exc:st.error(str(exc))
    st.code(str(ms.WORKSPACE),language='text')
    st.subheader('Trạng thái Ollama')
    try:
        x=requests.get('http://127.0.0.1:11434/api/tags',timeout=5).json()
        names=[m.get('name','') for m in x.get('models',[])]
        st.write('Model local:', ', '.join(names))
        if not any(n.startswith('bge-m3') for n in names): st.warning('Chưa có Ollama BGE-M3: chạy ollama pull bge-m3')
        if not any(n.startswith('qwen2.5:3b') for n in names): st.warning('Chưa có Qwen2.5-3B: chạy ollama pull qwen2.5:3b')
    except Exception as exc:st.error('Ollama không trả lời: '+str(exc))
    st.info('Microsoft GraphRAG dùng môi trường Python riêng, còn 3 phương pháp gốc vẫn chạy bằng backend FastAPI cũ và launcher GPU.')


with st.sidebar:
    st.markdown('## 🧠 RAG LAB')
    st.caption('NGHIÊN CỨU RAG DOANH NGHIỆP')
    page=st.radio('Điều hướng',[
        '🧪 Thí nghiệm RAG (3 phương pháp)',
        '🪄 Microsoft GraphRAG (riêng biệt)',
        '📚 Quản lý tài liệu',
        '📈 Benchmark RAGAS',
        '⚙️ Trạng thái hệ thống',
    ],label_visibility='collapsed')
    st.divider()
    st.markdown('<span class="rag-chip">Naive RAG · HyDE · GraphRAG</span>',unsafe_allow_html=True)
    st.caption('Thêm Microsoft GraphRAG chính thức, giữ nguyên dữ liệu cũ.')

if page.startswith('🧪'):classic_page()
elif page.startswith('🪄'):ms_page()
elif page.startswith('📚'):docs_page()
elif page.startswith('📈'):benchmark_page()
else:health_page()
