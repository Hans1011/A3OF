"""Deterministic source selection; never silently truncate or rewrite a passage."""
import math
import re
from collections import Counter

PREMISES = {"researcher_card_not_independent_measurement", "researcher_observation"}
STOP = set('the a an and or of to in on at by for with from is are was were be been this that these those it its as can could may would should does do not than then which while their such also under'.split())

def terms(text):
    return [t for t in re.findall(r'[a-z0-9]+', text.lower()) if len(t)>1 and t not in STOP]

def select_sources(units, packet, cfg):
    pool = packet['permitted_evidence']
    query = Counter(terms(' '.join(u['text'] for u in units)))
    docs = {k: Counter(terms(v['text'])) for k,v in pool.items()}
    avg = sum(sum(d.values()) for d in docs.values()) / max(1,len(docs))
    df = Counter(t for d in docs.values() for t in d)
    scores = {}
    for k,d in docs.items():
        size=sum(d.values())
        scores[k]=sum(math.log(1+(len(docs)-df[t]+.5)/(df[t]+.5)) * d[t]*2.2/(d[t]+1.2*(.25+.75*size/max(avg,1))) for t in query if d[t])
    mandatory = [k for k,v in pool.items() if v.get('scope') in PREMISES]
    cited = {k for u in units for k in u.get('cited_ids',[]) if k in pool}
    cited_titles={pool[k].get('title') for k in cited if pool[k].get('scope') not in PREMISES and pool[k].get('title')}
    siblings={k for k,v in pool.items() if v.get('title') in cited_titles and k not in mandatory and k not in cited}
    mandatory += sorted(cited-set(mandatory))
    ranked=sorted((k for k in pool if k not in mandatory),key=lambda k:(k not in siblings,-scores[k],k))
    limit=cfg.get('evidence_top_k',10)
    budget=cfg.get('evidence_max_characters',22000)
    selected=list(mandatory)
    size=sum(len(pool[k]['text']) for k in selected)
    requested_budget=budget
    if size>budget:
        # Keep explicit citations intact; this is a visible soft-budget expansion.
        budget=size
    if budget>cfg.get('max_input_characters',180000)-35000:
        raise ValueError('Mandatory evidence exceeds safe request size; split the input instead of truncating it')
    extra=0
    for k in ranked:
        if k not in siblings and extra>=limit:
            continue
        length=len(pool[k]['text'])
        if size+length<=budget:
            selected.append(k); size+=length
            if k not in siblings:
                extra+=1
    return {k:pool[k] for k in selected}, {'policy':'bm25_whole_passages_v1','selected_ids':selected,
        'omitted_ids':[k for k in pool if k not in selected], 'pool_count':len(pool),
        'selected_characters':size, 'cited_source_context_ids':sorted(siblings & set(selected)), 'ranking_scores':{k:round(scores[k],6) for k in ranked},
        'soft_budget':requested_budget,'effective_budget':budget,
        'scope':'Judgment concerns selected evidence; NOT_ENOUGH_INFO does not establish absence in the full pool.'}
