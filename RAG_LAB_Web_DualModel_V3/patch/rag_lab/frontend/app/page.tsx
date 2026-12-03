'use client';

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity, ArrowRight, BookOpen, BrainCircuit, Check, ChevronDown, ChevronRight,
  ChevronUp, CircleCheck, CircleHelp, CircleX, ClipboardCopy, Clock3, CodeXml,
  Database, FileSearch, FileText, FlaskConical, GitBranch, Info, Layers3,
  LayoutDashboard, ListChecks, LoaderCircle, Network, Play, Send, Server, ShieldCheck,
  Sparkles, TerminalSquare, Workflow, Zap
} from 'lucide-react';
import DocumentManager from './documents';

type Method = 'naive' | 'hyde' | 'graphrag';
type LLMModel = 'qwen2.5:3b' | 'qwen2.5:7b';
type Result = {
  model?: LLMModel; method: Method; question: string; answer: string; elapsed_seconds: number;
  timings: Record<string, number>;
  sources: { chunk_id: string; file_name: string; text: string; score: number | null; origin: string }[];
  hypothetical_document: string; entities: string[];
  relations: { source: string; target: string; predicate: string; chunk_id?: string }[];
  retrieval: Record<string, number>;
};
type Question = { id: string; question: string; type: string };
type Health = {
  api: string; index_ready: boolean; ollama_ready: boolean;
  model: string; model_ready: boolean; installed_models: string[]; engine_loaded: boolean;
};

type Log = { at: string; type: 'info' | 'success' | 'error'; text: string };

const API = process.env.NEXT_PUBLIC_RAG_API_URL || 'http://127.0.0.1:8000';
const METHODS: Method[] = ['naive', 'hyde', 'graphrag'];
const META: Record<Method, { label: string; small: string; detail: string; tone: string }> = {
  naive: { label: 'Naive RAG', small: 'Vector retrieval', detail: 'Câu hỏi → FAISS → Qwen', tone: 'blue' },
  hyde: { label: 'HyDE', small: 'Hypothetical retrieval', detail: 'Sinh tài liệu giả định → FAISS → Qwen', tone: 'violet' },
  graphrag: { label: 'Hybrid GraphRAG', small: 'Graph-augmented', detail: 'FAISS + Neo4j → Qwen', tone: 'green' }
};

function stamp() {
  return new Date().toLocaleTimeString('vi-VN', { hour12: false });
}
function methodIcon(method: Method, size = 22) {
  return method === 'naive' ? <Layers3 size={size} /> : method === 'hyde' ? <Sparkles size={size} /> : <Network size={size} />;
}
function formatSeconds(v: number | undefined) {
  return typeof v === 'number' && Number.isFinite(v) ? `${v.toFixed(2)} giây` : '—';
}
function useHealth() {
  const [health, setHealth] = useState<Health | null>(null);
  const [connected, setConnected] = useState(false);
  useEffect(() => {
    let alive = true;
    async function ping() {
      try {
        const res = await fetch(`${API}/api/health`, { cache: 'no-store' });
        if (!res.ok) throw new Error('API is unavailable');
        const data: Health = await res.json();
        if (alive) { setHealth(data); setConnected(true); }
      } catch {
        if (alive) { setHealth(null); setConnected(false); }
      }
    }
    void ping();
    const id = window.setInterval(ping, 20000);
    return () => { alive = false; window.clearInterval(id); };
  }, []);
  return { health, connected };
}

function StatusBadge({ health, connected }: { health: Health | null; connected: boolean }) {
  const ready = connected && !!health?.index_ready && !!health?.ollama_ready && !!health?.model_ready;
  return <div className={`status-badge ${ready ? 'online' : 'offline'}`} title={connected ? JSON.stringify(health, null, 2) : `Không kết nối được API ${API}`}>
    <span className="status-dot" />
    {ready ? 'Sẵn sàng thử nghiệm' : connected ? !health?.ollama_ready ? 'Ollama chưa chạy' : !health?.model_ready ? 'Chưa có mô hình Qwen' : 'Chưa tìm thấy FAISS' : 'Chưa kết nối backend'}
  </div>;
}

type PageId = 'experiment' | 'documents';
function Sidebar({ page, onSelect }: { page: PageId; onSelect: (page: PageId) => void }) {
  const menu = [
    { name: 'Thí nghiệm RAG', icon: FlaskConical, id: 'experiment' as const },
    { name: 'Quản lý tài liệu', icon: Database, id: 'documents' as const },
  ];
  return <aside className="sidebar">
    <div className="brand">
      <div className="brand-logo"><Layers3 size={28} strokeWidth={2.6}/></div>
      <div><div className="brand-name">RAG LAB</div><div className="brand-sub">GraphRAG Research</div></div>
    </div>
    <nav className="side-nav" aria-label="Điều hướng">
      {menu.map((item) => <button
        key={item.name}
        className={`side-link ${item.id === page ? 'active' : ''}`}
        type="button"
        title={item.name}
        onClick={() => { if (item.id) onSelect(item.id as PageId); }}
      ><item.icon size={20} strokeWidth={1.9}/><span>{item.name}</span></button>)}
    </nav>
    <div className="sidebar-foot">
      <div className="mini-system"><span className="mini-system-icon"><Server size={17}/></span><span>Chạy mô hình trên máy của bạn</span></div>
      <div className="sidebar-foot-sub">Research Demo · v1.0</div>
    </div>
  </aside>;
}

function MethodsPicker({ selected, onToggle, disabled }: {
  selected: Method[]; onToggle: (m: Method) => void; disabled: boolean
}) {
  return <div className="method-picker">
    {METHODS.map((m) => <button type="button" key={m} disabled={disabled}
      onClick={() => onToggle(m)} aria-pressed={selected.includes(m)}
      className={`method-choice method-${META[m].tone} ${selected.includes(m) ? 'checked' : ''}`}>
      <span className={`method-check ${selected.includes(m) ? 'is-checked' : ''}`}>
        {selected.includes(m) && <Check size={14} strokeWidth={3} />}
      </span>
      <span className="method-graphic">{methodIcon(m, 22)}</span>
      <span className="method-name">{META[m].label}</span>
    </button>)}
  </div>;
}

function ModelPicker({ value, onChange, disabled }: {
  value: LLMModel; onChange: (model: LLMModel) => void; disabled: boolean;
}) {
  const options: { value: LLMModel; label: string; note: string }[] = [
    { value: 'qwen2.5:3b', label: 'Qwen2.5-3B', note: 'Nhẹ hơn' },
    { value: 'qwen2.5:7b', label: 'Qwen2.5-7B', note: 'Mô hình lớn' },
  ];
  return <div className="model-controls">
    <span className="model-controls-label"><BrainCircuit size={17}/> Mô hình trả lời:</span>
    <div className="model-picker" role="radiogroup" aria-label="Chọn mô hình Qwen trả lời">
      {options.map(option => <label key={option.value}
        className={`model-choice ${value === option.value ? 'model-selected' : ''} ${disabled ? 'model-disabled' : ''}`}>
        <input type="radio" name="rag-llm-model" value={option.value} checked={value === option.value}
          onChange={() => onChange(option.value)} disabled={disabled} />
        <span className="model-choice-name">{option.label}</span>
        <span className="model-choice-note">{option.note}</span>
      </label>)}
    </div>
    <span className="model-controls-info">Chỉ đổi LLM sinh câu trả lời; FAISS, BGE-M3 và Neo4j giữ nguyên.</span>
  </div>;
}

function EmptyResult({ method, loading, active, failed }: {
  method: Method; loading: boolean; active: boolean; failed?: string;
}) {
  return <div className="result-empty">
    {failed ? <><CircleX size={29} className="error-icon"/><strong>Không thể chạy phương pháp này</strong><span className="error-detail">{failed}</span></> :
      loading && active ? <><LoaderCircle size={30} className="spin"/><strong>Đang truy xuất và sinh câu trả lời</strong><span>Dữ liệu được xử lý trực tiếp trên hệ thống RAG của bạn.</span></> :
      loading ? <><Clock3 size={29}/><strong>Đang chờ đến lượt xử lý</strong><span>Chạy tuần tự để tiết kiệm bộ nhớ RAM.</span></> :
      <><div className="empty-blob">{methodIcon(method, 28)}</div><strong>Chưa có câu trả lời</strong><span>Nhập câu hỏi và nhấn “Thử nghiệm” để chạy {META[method].label}.</span></>
    }
  </div>;
}

function SourceList({ sources }: { sources: Result['sources'] }) {
  const [expanded, setExpanded] = useState(false);
  const [opened, setOpened] = useState<Record<number, boolean>>({});
  const visible = expanded ? sources : sources.slice(0, 3);
  return <section className="sources">
    <div className="section-mini-head"><FileText size={17}/><strong>Nguồn truy xuất ({sources.length})</strong><span className="no-fake">Dữ liệu thật</span></div>
    {sources.length === 0 && <p className="muted">Không có đoạn nguồn được trả về.</p>}
    {visible.map((s, i) => <div className="source-item" key={`${s.chunk_id}-${i}`}>
      <button type="button" className="source-row" onClick={() => setOpened(p => ({ ...p, [i]: !p[i] }))} aria-expanded={!!opened[i]}>
        <span className="source-number">{i + 1}</span>
        <span className="source-main"><strong title={s.file_name}>{s.file_name || s.chunk_id || 'Unknown source'}</strong>
          <span className="source-meta">{s.chunk_id} · {s.origin || 'FAISS'}{s.score !== null ? ` · Giá trị truy xuất: ${s.score.toFixed(3)}` : ''}</span>
        </span>
        {opened[i] ? <ChevronUp size={16}/> : <ChevronDown size={16}/>}
      </button>
      {opened[i] && <div className="source-text">{s.text || 'Không có nội dung nguồn.'}</div>}
    </div>)}
    {sources.length > 3 && <button type="button" className="source-more" onClick={() => setExpanded(!expanded)}>
      {expanded ? 'Thu gọn nguồn' : `Xem thêm ${sources.length - 3} nguồn`} {expanded ? <ChevronUp size={14}/> : <ChevronDown size={14}/>}
    </button>}
  </section>;
}

function ResultCard({ method, data, partialAnswer, waiting, running, error }: {
  method: Method; data?: Result; partialAnswer?: string; waiting: boolean; running: boolean; error?: string
}) {
  const [showHypo, setShowHypo] = useState(false);
  const [showRelations, setShowRelations] = useState(false);
  const [copied, setCopied] = useState(false);
  const theme = META[method];
  async function copy() {
    if (!data) return;
    try { await navigator.clipboard.writeText(data.answer); setCopied(true); setTimeout(() => setCopied(false), 1600); }
    catch { setCopied(false); }
  }
  return <article className={`result-card theme-${theme.tone}`}>
    <header className="result-card-head"><div className="result-title">{methodIcon(method)}<strong>{theme.label}</strong>{data?.model && <span className="result-model">{data.model === 'qwen2.5:7b' ? '7B' : '3B'}</span>}</div>
      <span className={`result-timing ${data ? 'done' : ''}`} title={data?.model || ''}>{data ? formatSeconds(data.elapsed_seconds) : running ? 'Đang chạy...' : error ? 'Lỗi' : '—'}</span>
    </header>
    <div className="card-inside">
      <div className="answer-title"><div><BrainCircuit size={18}/><strong>Câu trả lời</strong></div>{data && <button className="copy-button" onClick={copy} type="button"><ClipboardCopy size={14}/>{copied ? 'Đã sao chép' : 'Sao chép'}</button>}</div>
      {data ? <div className="answer-content">{data.answer}</div> :
        running && !error && partialAnswer ? <div className="answer-content answer-streaming" aria-live="polite" aria-label="Câu trả lời đang được sinh">
          {partialAnswer}<span className="answer-stream-cursor" aria-hidden="true"/>
        </div> :
        <EmptyResult method={method} loading={waiting || running} active={running} failed={error}/>}
      <div className="trace-line"><span className="trace-dot" />{theme.detail}</div>
      {data ? <>
        <SourceList key={`${data.question}-${method}`} sources={data.sources}/>
        {method === 'hyde' && <div className="method-details">
          <button className="details-toggle" type="button" onClick={() => setShowHypo(!showHypo)}>
            <Sparkles size={16}/> Văn bản giả định (HyDE) {showHypo ? <ChevronUp size={15}/> : <ChevronDown size={15}/>}
          </button>
          {showHypo && <div className="detail-body">{data.hypothetical_document || 'Không có văn bản giả định.'}</div>}
        </div>}
        {method === 'graphrag' && <div className="method-details">
          <button className="details-toggle" type="button" onClick={() => setShowRelations(!showRelations)}>
            <Network size={16}/> Quan hệ Neo4j sử dụng ({data.relations.length}) {showRelations ? <ChevronUp size={15}/> : <ChevronDown size={15}/>}
          </button>
          {showRelations && <div className="detail-body relations-list">{data.relations.length ? data.relations.map((r, idx) => <div key={idx}>{r.source} <span>—{r.predicate}→</span> {r.target}</div>) : 'Không có quan hệ đồ thị nào được dùng trong câu trả lời này.'}</div>}
        </div>}
      </> : <div className="no-source-note"><FileSearch size={16}/> Nguồn sẽ hiện ra sau khi xử lý xong</div>}
    </div>
  </article>;
}

function GraphVisual({ relations }: { relations: Result['relations'] }) {
  const graph = useMemo(() => {
    const sample = relations.filter(r => r.source && r.target).slice(0, 9);
    const counts = new Map<string, number>();
    sample.forEach(r => { counts.set(r.source, (counts.get(r.source) || 0) + 1); counts.set(r.target, (counts.get(r.target) || 0) + 1); });
    const nodes = Array.from(counts).sort((a, b) => b[1] - a[1]).slice(0, 7).map(([name]) => name);
    const center = nodes[0];
    const coords: Record<string, {x: number; y: number}> = {};
    if (center) coords[center] = {x: 300, y: 152};
    nodes.slice(1).forEach((n,i) => {
      const angle = -Math.PI/2 + 2*Math.PI*i/Math.max(1,nodes.length-1);
      coords[n] = {x:300 + 210*Math.cos(angle), y:152 + 106*Math.sin(angle)};
    });
    return { nodes, coords, edges: sample.filter(r => coords[r.source] && coords[r.target]) };
  }, [relations]);
  if (!graph.nodes.length) return <div className="graph-placeholder"><Network size={30}/><strong>Chưa có quan hệ đồ thị</strong><span>Chạy Hybrid GraphRAG để hiển thị những quan hệ thực sự được truy xuất.</span></div>;
  return <div className="graph-viewport"><svg viewBox="0 0 600 305" role="img" aria-label="Sơ đồ quan hệ đồ thị lấy từ Neo4j">
    <defs><marker id="graph-arrow" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto"><path d="M0,0 L7,3 L0,6 Z" fill="#8f95b5"/></marker></defs>
    {graph.edges.map((r,idx) => {
      const a = graph.coords[r.source], b = graph.coords[r.target];
      const mx=(a.x+b.x)/2, my=(a.y+b.y)/2;
      return <g key={idx}><line x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke="#b9bcce" strokeWidth="1.5" markerEnd="url(#graph-arrow)"/>
        <rect x={mx-37} y={my-11} width={74} height={20} rx={9} fill="#fff" stroke="#e4e7f5"/>
        <text x={mx} y={my+3} textAnchor="middle" fontSize="9" fill="#666982">{r.predicate.slice(0,14)}</text></g>;
    })}
    {graph.nodes.map((n,i) => { const p=graph.coords[n]; const label=n.length>23?n.slice(0,22)+'…':n;
      return <g key={n}><rect x={p.x-(i===0?94:75)} y={p.y-21} width={i===0?188:150} height="42" rx="13" fill={i===0?'#efe9ff':'#f7f4ff'} stroke="#b7a0ff" strokeWidth="1.4"/><text x={p.x} y={p.y+4} textAnchor="middle" fontWeight={i===0?'700':'600'} fontSize={i===0?'13':'11'} fill="#39247f">{label}</text></g>;
    })}
  </svg></div>;
}

function Diagnostics({ results, selected }: { results: Partial<Record<Method, Result>>; selected: Method[] }) {
  const rows = selected.map(m => results[m]).filter((x): x is Result => !!x);
  const graph = results.graphrag;
  return <div className="diagnostic-grid">
    <section className="detail-card"><div className="detail-card-head"><div className="section-headline"><Activity size={21}/><strong>Thông tin xử lý thực tế</strong></div><span className="plain-pill">Không phải điểm RAGAS</span></div>
      {rows.length ? <div className="metrics-table-wrap"><table className="metrics-table"><thead><tr><th>Thông số</th>{rows.map(r => <th key={r.method}>{META[r.method].label}</th>)}</tr></thead><tbody>
        <tr><td>Tổng thời gian</td>{rows.map(r=><td key={r.method}>{formatSeconds(r.elapsed_seconds)}</td>)}</tr>
        <tr><td>Thời gian tìm FAISS</td>{rows.map(r=><td key={r.method}>{formatSeconds(r.timings.vector_s)}</td>)}</tr>
        <tr><td>Thời gian sinh câu trả lời</td>{rows.map(r=><td key={r.method}>{formatSeconds(r.timings.generation_s)}</td>)}</tr>
        <tr><td>Số đoạn nguồn sử dụng</td>{rows.map(r=><td key={r.method}>{r.sources.length}</td>)}</tr>
        <tr><td>Đoạn bổ sung từ Neo4j</td>{rows.map(r=><td key={r.method}>{r.retrieval.graph_used_count || 0}</td>)}</tr>
      </tbody></table></div> : <div className="diagnostic-empty"><Clock3 size={25}/><span>Chạy thử để xem thời gian và số đoạn nguồn của từng phương pháp.</span></div>}
      <p className="diagnostic-note"><Info size={15}/> Các số liệu phản ánh lần chạy hiện tại; không phải điểm RAGAS đã chấm từ benchmark.</p>
    </section>
    <section className="detail-card"><div className="detail-card-head"><div className="section-headline"><GitBranch size={21}/><strong>Đồ thị tri thức</strong></div><span className="plain-pill">Neo4j · GraphRAG</span></div>
      <GraphVisual relations={graph?.relations || []}/>
      <p className="diagnostic-note"><Info size={15}/> Chỉ hiển thị những quan hệ thực sự có trong kết quả GraphRAG; không tạo quan hệ giả.</p>
    </section>
  </div>;
}

export default function Home() {
  const [page, setPage] = useState<PageId>('experiment');
  const { health, connected } = useHealth();
  const [question, setQuestion] = useState('');
  const [llmModel, setLlmModel] = useState<LLMModel>('qwen2.5:3b');
  const [selected, setSelected] = useState<Method[]>([...METHODS]);
  const [results, setResults] = useState<Partial<Record<Method, Result>>>({});
  const [partialAnswers, setPartialAnswers] = useState<Partial<Record<Method, string>>>({});
  const [errors, setErrors] = useState<Partial<Record<Method, string>>>({});
  const [running, setRunning] = useState(false);
  const [current, setCurrent] = useState<Method | null>(null);
  const [tab, setTab] = useState<'result'|'log'>('result');
  const [logs, setLogs] = useState<Log[]>([]);
  const [examples, setExamples] = useState<Question[]>([]);
  const latestQuestion = useRef('');

  const appendLog = useCallback((type: Log['type'], text: string) => {
    setLogs(prev => [...prev, { at: stamp(), type, text }]);
  }, []);

  useEffect(() => {
    fetch(`${API}/api/questions`).then(r=>r.ok?r.json():null).then(data=>{
      if (data?.questions) setExamples(data.questions);
    }).catch(()=>{});
  }, []);

  function chooseModel(model: LLMModel) {
    if (running) return;
    setLlmModel(model);
    // Avoid displaying a prior model's output as the new selection.
    setResults({}); setPartialAnswers({}); setErrors({}); setLogs([]);
  }

  function toggleMethod(m: Method) {
    // One click selects exactly one engine; the separate All button selects all three.
    setSelected([m]);
  }

  async function submit() {
    const query = question.trim();
    const chosenModel = llmModel;
    if (!query || running || selected.length === 0) return;
    latestQuestion.current = query;
    setResults({}); setPartialAnswers({}); setErrors({}); setLogs([]); setTab('result');
    setCurrent(null); setRunning(true);
    appendLog('info', `Đã nhận câu hỏi; mô hình ${chosenModel}; phương pháp ${selected.map(m=>META[m].label).join(', ')}.`);
    try {
      const response = await fetch(`${API}/api/ask/stream`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: query, methods: selected, model: chosenModel }),
      });
      if (!response.ok) {
        const problem = await response.text();
        throw new Error(`API HTTP ${response.status}: ${problem.slice(0, 350)}`);
      }
      if (!response.body) throw new Error('Trình duyệt không nhận được luồng dữ liệu.');
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      while (true) {
        const { done, value } = await reader.read();
        buffer += decoder.decode(value || new Uint8Array(), {stream: !done});
        buffer = buffer.replace(/\r\n/g,'\n');
        let end: number;
        while ((end = buffer.indexOf('\n\n')) >= 0) {
          const chunk = buffer.slice(0, end); buffer = buffer.slice(end+2);
          let event = 'message'; let dataStr = '';
          for (const line of chunk.split('\n')) {
            if (line.startsWith('event: ')) event = line.slice(7);
            if (line.startsWith('data: ')) dataStr += line.slice(6);
          }
          if (!dataStr) continue;
          const item = JSON.parse(dataStr);
          if (event === 'progress' || event === 'phase') {
            setCurrent(item.method);
            appendLog('info', `${META[item.method as Method].label}: ${item.message}`);
          } else if (event === 'token') {
            const m = item.method as Method;
            if (METHODS.includes(m) && typeof item.delta === 'string') {
              setPartialAnswers(previous => ({ ...previous, [m]: (previous[m] || '') + item.delta }));
            }
          } else if (event === 'result') {
            const record = item as Result;
            setResults(previous => ({ ...previous, [record.method]: record }));
            setPartialAnswers(previous => ({ ...previous, [record.method]: '' }));
            appendLog('success', `${META[record.method].label}: hoàn tất ${formatSeconds(record.elapsed_seconds)}, ${record.sources.length} nguồn.`);
          } else if (event === 'method_error') {
            setErrors(previous => ({ ...previous, [item.method]: String(item.error) }));
            setPartialAnswers(previous => ({ ...previous, [item.method]: '' }));
            appendLog('error', `${META[item.method as Method].label}: ${item.error}`);
          } else if (event === 'finished') {
            setCurrent(null);
            appendLog('success', 'Đã hoàn thành yêu cầu thử nghiệm.');
          }
        }
        if (done) break;
      }
    } catch (e) {
      appendLog('error', e instanceof Error ? e.message : String(e));
      setErrors(prev=>{
        const next={...prev}; for (const m of selected) if (!results[m] && !next[m]) next[m]='Yêu cầu gián đoạn. Xem nhật ký để biết nguyên nhân.';
        return next;
      });
      setTab('log');
    } finally {
      setCurrent(null); setRunning(false);
    }
  }

  const resultCount = selected.filter(m=>!!results[m]).length;
  const runningMethods = selected;

  return <div className="app-shell">
    <Sidebar page={page} onSelect={setPage}/>
    <main className="main-content">
      {page === 'documents' ? <DocumentManager/> : <>
      <header className="page-top"><div><div className="eyebrow">RAG LAB / TRANG THỬ NGHIỆM</div><h1>Thử nghiệm và kiểm thử hệ thống RAG</h1>
        <p>Đặt câu hỏi, lựa chọn phương pháp và so sánh câu trả lời sinh trực tiếp cùng nguồn truy xuất.</p></div>
        <StatusBadge health={health} connected={connected}/>
      </header>

      <section className="ask-panel">
        <div className="question-input-row"><div className="input-icon"><Send size={22}/></div>
          <textarea aria-label="Nhập câu hỏi" value={question} onChange={(e)=>{setQuestion(e.target.value); setResults({}); setPartialAnswers({}); setErrors({});}} maxLength={4000}
            disabled={running} onKeyDown={e=>{if (e.key==='Enter' && (e.ctrlKey||e.metaKey)){e.preventDefault();void submit();}}}
            placeholder={'Nhập câu hỏi để thử nghiệm...\nVí dụ: What is Hugging Face and what are its main activities?'} />
        </div>
        <div className="question-helper"><div className="helper-left"><span><Info size={14}/> Trả lời theo tài liệu đã lập chỉ mục</span><span>Ctrl + Enter để chạy</span></div>
          {examples.length > 0 && <label className="examples-label"><BookOpen size={16}/><select value="" disabled={running} onChange={e=>{const x=examples.find(q=>q.id===e.target.value); if(x) { setQuestion(x.question); setResults({}); setPartialAnswers({}); setErrors({}); }}} aria-label="Chọn câu hỏi từ bộ benchmark"><option value="">Chọn câu hỏi mẫu từ 80 câu…</option>{examples.map(q=><option key={q.id} value={q.id}>{q.id} · {q.question.slice(0,95)}</option>)}</select><ChevronDown size={14}/></label>}
        </div>
        <ModelPicker value={llmModel} onChange={chooseModel} disabled={running}/>
        <div className="run-controls"><div className="methods-label">Phương pháp:</div>
          <MethodsPicker selected={selected} onToggle={toggleMethod} disabled={running}/>
          <div className="controls-right"><button type="button" className="all-toggle" disabled={running} onClick={()=>setSelected([...METHODS])}>{selected.length===3 ? 'Đã chọn cả 3' : 'Chọn cả 3'}</button>
            <button type="button" className="run-button" disabled={running||!question.trim()} onClick={()=>void submit()}>
              {running ? <LoaderCircle size={19} className="spin"/> : <Play size={19} fill="currentColor"/>}
              {running ? 'Đang thực thi...' : 'Thử nghiệm'}
            </button>
          </div>
        </div>
      </section>

      <div className="results-toolbar"><div className="tabs"><button className={`tab ${tab==='result'?'active':''}`} type="button" onClick={()=>setTab('result')}><ListChecks size={18}/> Kết quả</button><button className={`tab ${tab==='log'?'active':''}`} type="button" onClick={()=>setTab('log')}><Clock3 size={17}/> Nhật ký xử lý {logs.length>0&&<span className="log-number">{logs.length}</span>}</button></div>
        <div className="results-summary"><span><ShieldCheck size={16}/> {running?'Đang chạy mô hình thật':resultCount?`${resultCount} kết quả thực tế`:'Chờ thử nghiệm'}</span><i/><span>{selected.length} phương pháp đã chọn</span></div>
      </div>

      <div className="results-workspace">
      <div className="results-primary">
      {tab==='result' ? <div className={`result-grid count-${selected.length}`}>
        {runningMethods.map(m => <ResultCard key={`${m}-${latestQuestion.current}`} method={m} data={results[m]} partialAnswer={partialAnswers[m]} waiting={running && !results[m] && !errors[m]} running={running && current===m} error={errors[m]}/>)}
      </div> : <div className="log-panel"><div className="log-head"><TerminalSquare size={18}/><strong>Nhật ký quá trình thực thi</strong></div>
        {logs.length ? logs.map((l,i)=><div className={`log-row log-${l.type}`} key={i}><span className="log-time">{l.at}</span><span className="log-symbol">{l.type==='success'?<CircleCheck size={16}/>:l.type==='error'?<CircleX size={16}/>:<Info size={16}/>}</span><span>{l.text}</span></div>) : <div className="log-empty">Chưa có nhật ký. Hãy đặt câu hỏi để bắt đầu thử nghiệm.</div>}
      </div>}

      </div>
      <aside className="results-side" aria-label="Thông tin xử lý và đồ thị tri thức">
        <Diagnostics results={results} selected={selected}/>
      </aside>
      </div>
      <footer className="page-footer"><div><Zap size={14}/> Hệ thống sử dụng FAISS + BGE-M3 + Ollama và Neo4j khi chạy GraphRAG.</div><div>Chỉ chạy cục bộ · Không có dữ liệu kết quả giả</div></footer>
      </>}
    </main>
  </div>;
}
