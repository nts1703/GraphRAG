'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { CheckCircle2, CloudUpload, Database, FileText, LoaderCircle, RefreshCw, ShieldCheck, TriangleAlert } from 'lucide-react';

const API = process.env.NEXT_PUBLIC_RAG_API_URL || 'http://127.0.0.1:8000';

type Doc = { name: string; sha256: string; chunks: number; entities: number; relations: number; extraction_warnings: number };
type Summary = { total_documents: number; added_vectors: number; documents: Doc[]; error?: string };
type JobItem = { name: string; status: string; chunks: number; entities?: number; relations?: number; extraction_warnings?: number; message?: string };
type Job = { id: string; state: string; total: number; processed: number; success: number; skipped: number; failed: number; current_file: string|null; progress: string; files: JobItem[] };

export default function DocumentManager() {
  const [selected, setSelected] = useState<File[]>([]);
  const [summary, setSummary] = useState<Summary|null>(null);
  const [job, setJob] = useState<Job|null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const inputRef = useRef<HTMLInputElement>(null);

  const refresh = useCallback(async () => {
    try {
      const r = await fetch(`${API}/api/documents`, {cache:'no-store'});
      if (!r.ok) throw new Error('Không đọc được kho tài liệu');
      setSummary(await r.json());
    } catch (e) { setError(e instanceof Error ? e.message : String(e)); }
  }, []);

  useEffect(() => {
    void refresh();
    fetch(`${API}/api/ingest/latest`, {cache:'no-store'})
      .then(r => r.ok ? r.json() : null)
      .then((recent: Job|null) => {
        if (recent?.id) {
          setJob(recent);
          if (recent.state !== 'finished') setBusy(true);
        }
      }).catch(()=>{});
  }, [refresh]);
  useEffect(() => {
    if (!job || job.state === 'finished') return;
    let live = true;
    const poll = async () => {
      try {
        const r = await fetch(`${API}/api/ingest/jobs/${job.id}`, {cache:'no-store'});
        if (!r.ok) throw new Error('Mất kết nối với tiến trình nạp tài liệu');
        const fresh:Job = await r.json();
        if (live) {
          setJob(fresh);
          if (fresh.state === 'finished') {
            setBusy(false);
            void refresh();
          }
        }
      } catch (e) { if (live) setError(e instanceof Error ? e.message : String(e)); }
    };
    const timer = window.setInterval(() => { void poll(); }, 1600);
    void poll();
    return () => { live = false; window.clearInterval(timer); };
  }, [job?.id, job?.state, refresh]);

  async function upload() {
    if (!selected.length || busy) return;
    setBusy(true); setError(''); setJob(null);
    try {
      const form = new FormData();
      selected.forEach(file => form.append('files', file, file.name));
      const r = await fetch(`${API}/api/ingest/upload`, {method:'POST',body:form});
      const content = await r.json();
      if (!r.ok) throw new Error(content?.detail || `HTTP ${r.status}`);
      setJob({id:content.job_id,state:'queued',total:selected.length,processed:0,success:0,skipped:0,failed:0,current_file:null,progress:'Đã gửi tài liệu lên backend',files:selected.map(f=>({name:f.name,status:'queued',chunks:0}))});
      setSelected([]);
      if (inputRef.current) inputRef.current.value = '';
    } catch (e) { setBusy(false); setError(e instanceof Error ? e.message : String(e)); }
  }

  return <>
    <header className="page-top"><div><div className="eyebrow">RAG LAB / QUẢN LÝ TÀI LIỆU</div>
      <h1>Cập nhật kho tri thức RAG</h1>
      <p>Nhập nhiều PDF, Word hoặc TXT. Mọi tài liệu hợp lệ sẽ được đưa vào FAISS và Neo4j để cả ba phương pháp tìm kiếm.</p></div>
      <span className="status-badge online"><span className="status-dot"/>Lưu trên máy của bạn</span>
    </header>

    <section className="doc-panel">
      <div className="doc-section-title"><CloudUpload size={21}/><strong>Tải tài liệu mới</strong></div>
      <label className="doc-drop">
        <CloudUpload size={32} color="#7453df"/>
        <strong>Chọn nhiều tài liệu hoặc kéo thả vào đây</strong>
        <span>PDF · DOCX · TXT · Không giới hạn cố định số lượng file trong một lô</span>
        <input ref={inputRef} type="file" accept=".pdf,.docx,.txt" multiple disabled={busy} onChange={e=>setSelected(Array.from(e.target.files||[]))}/>
      </label>
      <div className="doc-toolbar"><div>{selected.length ? <b>{selected.length} file đã chọn</b> : <span>Chưa có file mới được chọn</span>}
        {selected.length>0 && <div className="doc-selection">{selected.slice(0,12).map((f,i)=><span key={i}>{f.name}</span>)}{selected.length>12 && <span>và {selected.length-12} file khác</span>}</div>}</div>
        <button type="button" className="run-button" disabled={busy||!selected.length} onClick={()=>void upload()}>
          {busy?<LoaderCircle className="spin" size={18}/>:<CloudUpload size={18}/>}{busy?'Đang xử lý':'Nạp vào FAISS + Neo4j'}
        </button>
      </div>
      {error && <div className="doc-error"><TriangleAlert size={17}/>{error}</div>}
      <p className="doc-note"><ShieldCheck size={16}/> Dữ liệu benchmark cũ được giữ nguyên. Hệ thống phát hiện trùng file bằng SHA-256; mỗi file được xử lý tuần tự để tiết kiệm RAM.</p>
    </section>

    {job && <section className="doc-panel">
      <div className="doc-section-title"><LoaderCircle size={20} className={job.state==='finished'?'':'spin'}/><strong>Tiến độ nạp tài liệu</strong><span>{job.processed}/{job.total}</span></div>
      <div className="doc-progress"><div style={{width:`${job.total ? job.processed/job.total*100 : 0}%`}}/></div>
      <p className="doc-progress-caption">{job.progress}</p>
      <div className="doc-summary-grid"><span>Thành công: <b>{job.success}</b></span><span>Trùng: <b>{job.skipped}</b></span><span>Lỗi: <b>{job.failed}</b></span></div>
      <div className="doc-results">{job.files.map((item,i)=><div className="doc-item" key={`${item.name}-${i}`}>
        <FileText size={16}/><strong>{item.name}</strong>
        <span>{item.status==='success' ? `Đã thêm ${item.chunks} chunks · ${item.entities||0} entities · ${item.relations||0} relations${item.extraction_warnings ? ` · ${item.extraction_warnings} cảnh báo` : ''}` : item.status==='duplicate'?'Tài liệu đã có':item.status==='error'?item.message: 'Đang chờ xử lý'}</span>
        {item.status==='success'?<CheckCircle2 size={17} color="#158953"/>:item.status==='error'?<TriangleAlert size={17} color="#c65145"/>:null}
      </div>)}</div>
    </section>}

    <section className="doc-panel">
      <div className="doc-section-title"><Database size={21}/><strong>Tài liệu đã thêm vào website</strong><button className="doc-refresh" onClick={()=>void refresh()}><RefreshCw size={15}/>Làm mới</button></div>
      <div className="doc-kpis"><div><span>Kho FAISS gốc (không thay đổi)</span><b>51.470 vector*</b></div><div><span>Vector thêm mới</span><b>{summary?.added_vectors ?? '—'}</b></div><div><span>File mới được nạp</span><b>{summary?.total_documents ?? '—'}</b></div></div>
      <p className="doc-note">*51.470 là số vector của benchmark bạn đã cung cấp. Kho mở rộng được tìm kiếm đồng thời và lưu riêng.</p>
      {summary?.error && <div className="doc-error">{summary.error}</div>}
      {!summary?.documents?.length ? <div className="doc-empty">Chưa có tài liệu bổ sung. Hãy chọn file để cập nhật kho tri thức.</div> : <div className="doc-results">
        {summary.documents.map(d=><div className="doc-item" key={d.sha256}><FileText size={17}/><strong>{d.name}</strong><span>{d.chunks} đoạn · {d.entities} thực thể · {d.relations} quan hệ</span><CheckCircle2 size={17} color="#158953"/></div>)}
      </div>}
    </section>
  </>;
}
