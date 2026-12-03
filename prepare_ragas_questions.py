
#!/usr/bin/env python3
# Prepare evidence-grounded question candidates. No LLM calls; answers need human validation.
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

FIELDS = [
    'question_id', 'question_type', 'question', 'reference',
    'source_chunk_ids', 'source_document', 'evidence_excerpt', 'verified'
]


def main():
    ap = argparse.ArgumentParser(description='Build question-annotation sheet from chunks.jsonl')
    ap.add_argument('--chunks', type=Path, required=True)
    ap.add_argument('--output', type=Path, default=Path('questions_to_annotate.csv'))
    ap.add_argument('--number', type=int, default=80)
    args = ap.parse_args()
    if args.number <= 0:
        ap.error('--number must be positive')
    if not args.chunks.is_file():
        ap.error(f'Not found: {args.chunks}')

    groups = defaultdict(list)
    missing_doc_field = 0
    unique_ids = set()
    with args.chunks.open(encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            cid = str(row['chunk_id']).strip()
            text = str(row['text']).strip()
            if not cid or not text or cid in unique_ids:
                continue
            unique_ids.add(cid)
            doc = row.get('doc_id') or row.get('document_id') or row.get('source_file') or row.get('source')
            if not doc:
                # Heuristic only. Confirm against original document metadata.
                doc = re.sub(r'_\d{4,}$', '', cid)
                missing_doc_field += 1
            groups[str(doc)].append((cid, text))

    # Round-robin documents, avoiding selecting everything from a few documents.
    docs = sorted(groups)
    chosen = []
    next_idx = {doc: 0 for doc in docs}
    while len(chosen) < args.number:
        added = 0
        for doc in docs:
            idx = next_idx[doc]
            if idx >= len(groups[doc]):
                continue
            chosen.append((doc, *groups[doc][idx]))
            next_idx[doc] += 1
            added += 1
            if len(chosen) >= args.number:
                break
        if added == 0:
            break

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for i, (doc, cid, text) in enumerate(chosen, 1):
            writer.writerow({
                'question_id': f'Q{i:03d}',
                'question_type': '', 'question': '', 'reference': '',
                'source_chunk_ids': cid,
                'source_document': doc,
                'evidence_excerpt': text[:1200].replace('\n', ' '),
                'verified': 'no'
            })

    print('Unique chunk IDs:', len(unique_ids))
    print('Document groups:', len(groups), '(may be inferred from chunk IDs)')
    print('Chunks missing explicit document metadata:', missing_doc_field)
    print('Candidate rows:', len(chosen))
    print('Output:', args.output)
    print('IMPORTANT: This is an annotation sheet, NOT ready-made test questions.')
    print('Fill question, reference, question_type, and mark verified=yes only after reviewing evidence.')
    print('For multi-hop questions, combine supporting IDs using semicolons.')


if __name__ == '__main__':
    main()
