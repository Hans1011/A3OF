"""Load an original report and verifiable passages without querying either library."""
import re

from .common import digest, load, serialized


def source_bundle(folder, card):
    manifest = load(folder / 'manifest.json')
    answer = load(folder / 'answer.json')
    report = (folder / 'report.md').read_text(encoding='utf-8-sig')
    condition = '\n'.join(p['text'] for p in answer['paragraphs'] if p['kind'] == 'conditional')
    if not condition:
        raise ValueError('Original answer has no conditional paragraph.')
    task = manifest['task']
    evidence = {'OBS': {'id': 'OBS', 'text': serialized(task), 'scope': 'researcher_observation', 'title': 'Original experimental observation'}}
    for section, values in card.items():
        if section == 'study' and isinstance(values, dict):
            entries = [{k: v} for k, v in values.items() if v is not None]
        elif section == 'materials' and isinstance(values, list):
            entries = values
        else:
            continue
        for value in entries:
            identity = 'K' + digest([section, value])[:16]
            evidence[identity] = {'id': identity, 'text': serialized(value), 'title': 'Researcher knowledge card: ' + section,
                                  'scope': 'researcher_card_not_independent_measurement'}
    facts, rejected = [], []
    norm = lambda s: re.sub(r'\s+', ' ', s).strip()
    for qid in ('Q1', 'Q2', 'Q3'):
        path = folder / (qid + '.reading.json')
        if not path.exists():
            continue
        rows = load(folder / (qid + '.evidence.json'))['selected']
        rows = {r['id']: r for r in rows}
        for fact in load(path)['facts']:
            refs = []
            for quote in fact.get('quotes', []):
                row = rows.get(quote['id'])
                if not row or not quote.get('text', '').strip() or norm(quote['text']) not in norm(row['content']):
                    rejected.append({'qid': qid, 'source_id': quote.get('id'), 'reason': 'Quotation not in source.'})
                    continue
                text = quote['text']
                # Preserve all exact text in windows, with stable IDs and overlap.
                for start in range(0, len(text), 1550):
                    excerpt = text[start:start + 1800]
                    identity = 'R' + digest([quote['id'], excerpt])[:18]
                    evidence[identity] = {'id': identity, 'text': excerpt, 'source_id': quote['id'],
                                         'title': row.get('file_path', quote['id']), 'scope': 'local_rag_literal_passage',
                                         'library': row.get('library'), 'offset_in_quote': start}
                    refs.append(identity)
            if refs:
                facts.append({'id': 'F' + digest([qid, fact])[:16], 'claim': fact['claim'],
                              'conditions': fact.get('conditions', ''), 'evidence_ids': list(dict.fromkeys(refs))})
    return {'task': task, 'original_condition': condition, 'original_answer': answer,
            'original_report': report, 'card': card, 'evidence': evidence, 'facts': facts, 'rejected': rejected}
