"""Reports actual predictions and paired valid RAGAS scores only; no fake numbers."""
import argparse, csv, json, math, statistics
from collections import Counter
from pathlib import Path
from run_3systems import METHODS, read_questions, read_jsonl, digest
from evaluate_ragas_3systems import METRICS, verified, fingerprint

NAMES={'naive':'Naive RAG','hyde':'HyDE','graphrag':'Hybrid GraphRAG'}
def mean(vals): return round(statistics.mean(vals),6) if vals else None
def percentile(vals,p):
    if not vals:return None
    a=sorted(vals); k=(len(a)-1)*p; i=int(k); j=min(i+1,len(a)-1); return round(a[i]+(a[j]-a[i])*(k-i),6)
def number(v): return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)
def csv_out(path,rows,fields=None):
    fields=fields or list(dict.fromkeys(k for row in rows for k in row))
    if not fields: return
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader()
        w.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in rows)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--questions',type=Path,default=Path('data/evaluation/questions_to_review.csv')); ap.add_argument('--outdir',type=Path,default=Path('data/evaluation/benchmark')); ap.add_argument('--no-charts',action='store_true'); a=ap.parse_args()
    out=a.outdir; report=out/'report'; report.mkdir(parents=True,exist_ok=True); chart=report/'charts'; chart.mkdir(exist_ok=True)
    qs=read_questions(a.questions); records=read_jsonl(out/'predictions.jsonl'); preds={(r['question_id'],r['method']):r for r in records}
    if len(preds)!=len(records): raise ValueError('Duplicate predictions')
    if len({r.get('run_id') for r in records})>1: raise ValueError('Mixed runs')
    for (qid,m),r in preds.items():
        if qid not in qs or m not in METHODS or digest(qs[qid]['question'].strip())!=r.get('question_hash'): raise ValueError(f'Question changed or missing: {qid}')
    score_rows=read_jsonl(out/'ragas_scores.jsonl'); scores={}
    if len({r.get('evaluation_config_hash') for r in score_rows})>1: raise ValueError('Mixed judge configurations')
    for r in score_rows:
        key=(r['question_id'],r['method']); q=qs.get(key[0]); p=preds.get(key)
        if q and p and verified(q) and r.get('fingerprint')==fingerprint(q,p):
            if key in scores: raise ValueError('Duplicate scores')
            scores[key]=r
    csv_out(out/'ragas_scores.csv',list(scores.values()),['question_id','method','question_type',*METRICS,'errors','judge_model','embed_model'])
    fail=read_jsonl(out/'failures.jsonl'); detail=[]; lat=[]; retrieval=[]; comparisons=[]; bytype=[]; coverage=[]
    for key,p in preds.items():
        q=qs[key[0]]; gold={s.strip() for s in str(q.get('source_chunk_ids','')).split(';') if s.strip()}; used=set(p['retrieved_chunk_ids']); hits=len(gold&used)
        detail.append({**p,'question_type':q.get('question_type',''),'reference':q.get('reference',''),'reference_verified':verified(q),'source_hit':int(hits>0) if gold else None,'gold_chunk_recall':hits/len(gold) if gold else None,'gold_chunk_precision':hits/len(used) if gold and used else None,**{m:scores.get(key,{}).get(m) for m in METRICS}})
    csv_out(out/'predictions.csv',detail)
    paired=[qid for qid in qs if all((qid,m) in preds for m in METHODS)]
    paired_verified=[qid for qid in paired if verified(qs[qid])]
    bykey={(r['question_id'],r['method']):r for r in detail}
    types=sorted({r.get('question_type','') for r in qs.values()})
    for method in METHODS:
        arr=[bykey[qid,method] for qid in paired]; times=[r['latency_s'] for r in arr]; n=sum(k[1]==method for k in preds); f=sum(r.get('method')==method for r in fail)
        l=dict(method=method,expected=len(qs),completed=n,completion_rate=n/len(qs),failure_attempts=f,paired_n=len(arr),mean_latency_s=mean(times),median_latency_s=percentile(times,.5),p95_latency_s=percentile(times,.95),min_latency_s=min(times,default=None),max_latency_s=max(times,default=None))
        for field in ['hyde_s','vector_s','graph_s','generation_s']: l['mean_'+field]=mean([r[field] for r in arr if number(r.get(field))])
        lat.append(l)
        rr=dict(method=method,paired_n=len(arr),verified_paired_n=len(paired_verified))
        for field in ['retrieved_chunk_count','context_chars','graph_count','graph_used_count','entity_count','relation_count','relation_used_count']:
            rr['mean_'+field]=mean([r[field] for r in arr if number(r.get(field))])
        for field in ['source_hit','gold_chunk_recall','gold_chunk_precision']:
            rr['mean_'+field]=mean([bykey[qid,method][field] for qid in paired_verified if all(number(bykey[qid,m].get(field)) for m in METHODS)])
        retrieval.append(rr)
    for group in [None]+types:
        group_q=[qid for qid in paired_verified if group is None or qs[qid].get('question_type','')==group]
        for metric in METRICS:
            eligible=[qid for qid in group_q if all(number(scores.get((qid,m),{}).get(metric)) for m in METHODS)]
            for m in METHODS:
                r={'question_type':group or 'ALL','metric':metric,'method':m,'eligible_verified_questions':len(group_q),'paired_valid_n':len(eligible),'mean_score':mean([scores[qid,m][metric] for qid in eligible])}
                (comparisons if group is None else bytype).append(r)
                if group is None: coverage.append({'metric':metric,'method':m,'valid_n':sum(number(scores.get((qid,m),{}).get(metric)) for qid in group_q),'eligible_n':len(group_q),'paired_valid_n':len(eligible)})
    csv_out(report/'comparison_summary.csv',comparisons); csv_out(report/'comparison_by_question_type.csv',bytype); csv_out(report/'latency_statistics.csv',lat); csv_out(report/'retrieval_statistics.csv',retrieval); csv_out(report/'metric_coverage.csv',coverage)
    summary={'total_questions':len(qs),'question_distribution':dict(Counter(q.get('question_type','') for q in qs.values())),'verified_questions':sum(verified(q) for q in qs.values()),'expected_predictions':3*len(qs),'successful_predictions':len(preds),'paired_questions':len(paired),'verified_paired_questions':len(paired_verified),'valid_ragas_scores':sum(number(r.get(m)) for r in scores.values() for m in METRICS),'note':'Latency and retrieval statistics use paired predictions; gold/source scores only use verified references; RAGAS means use the same questions for all three methods per metric; missing scores are not zero.'}
    (report/'report_status.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    if (out/'experiment_config.json').exists(): (report/'experiment_config.json').write_bytes((out/'experiment_config.json').read_bytes())
    if (out/'evaluation_config.json').exists(): (report/'evaluation_config.json').write_bytes((out/'evaluation_config.json').read_bytes())
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    if a.no_charts:return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Remove prior versions of generated charts, so old numbers cannot be mistaken for current ones.
    for name in ('ragas_comparison.png','latency_comparison.png','retrieval_comparison.png','question_type_comparison.png'):
        (chart/name).unlink(missing_ok=True)
    def grouped(filename,title,labels,series,ylabel):
        if not any(v is not None for vs in series.values() for v in vs):return
        fig,ax=plt.subplots(figsize=(max(8,len(labels)*1.7),5.2)); width=.25
        for i,(method,vals) in enumerate(series.items()):
            x=[j+(i-1)*width for j,v in enumerate(vals) if v is not None]; y=[v for v in vals if v is not None]; bars=ax.bar(x,y,width,label=NAMES[method]); ax.bar_label(bars,fmt='%.3g',padding=2,fontsize=8)
        ax.set_xticks(range(len(labels)),labels,rotation=15,ha='right'); ax.set_ylabel(ylabel); ax.set_title(title); ax.legend(); ax.grid(axis='y',alpha=.2); fig.tight_layout(); fig.savefig(chart/filename,dpi=300,bbox_inches='tight'); plt.close(fig)
    lookup={(r['metric'],r['method']):r['mean_score'] for r in comparisons}
    grouped('ragas_comparison.png','RAGAS: paired valid scores (see metric coverage)',[m.replace('_',' ') for m in METRICS],{m:[lookup[k,m] for k in METRICS] for m in METHODS},'Score')
    grouped('latency_comparison.png',f'Latency ({len(paired)} paired questions)', ['Mean','Median','P95'],{r['method']:[r['mean_latency_s'],r['median_latency_s'],r['p95_latency_s']] for r in lat},'Seconds')
    grouped('retrieval_comparison.png','Retrieved source passages (paired questions)',['Mean chunks'],{r['method']:[r['mean_retrieved_chunk_count']] for r in retrieval},'Chunks')
    lookup={(r['question_type'],r['metric'],r['method']):r['mean_score'] for r in bytype}
    grouped('question_type_comparison.png','Factual correctness by question type',types,{m:[lookup.get((t,'factual_correctness',m)) for t in types] for m in METHODS},'Score')
    print('Report:',report)
if __name__=='__main__':main()
