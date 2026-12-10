"""Independent relevance and claim-level evidence assessment; no answer rewriting."""
from pathlib import Path
from . import engine,relevance_core,claim_assessment as core
from common.artifacts import read,save,digest,sha

def load_packet(folder):
    packet=engine.load_packet(folder)
    # Match the tested judge's conservative PDF-source scope; preserve all source text.
    normalized=[]
    for identity,row in packet['permitted_evidence'].items():
        if row.get('scope')=='local_pdf_literal_passage':
            packet['permitted_evidence'][identity]={**row,'scope':'pdf_text_not_verified_fulltext',
                'scope_original_before_packet_adapter':'local_pdf_literal_passage'}
            normalized.append(identity)
    packet['source_scope_normalization']={'ids':normalized,
        'rule':'Local PDF text is admitted as supplied text, without claiming independent PDF/fulltext verification; no evidence text changed.'}
    return packet

def assessment_statistics(rows):
    result=core.statistics(rows)
    labels=result['labels'];numerator=labels.get('supported',0)+labels.get('bounded_inference',0)
    denominator=len(rows)-labels.get('not_applicable',0)
    result['descriptive_acceptable_parts']={'numerator':numerator,'denominator':denominator,
        'fraction':numerator/denominator if denominator else None,
        'definition':'supported facts plus bounded inferences; excludes non-assertive limitations/proposals',
        'interpretation':'Descriptive part-level summary, not objective correctness or whole-report acceptance.'}
    return result

def run_packet(packet,cfg,folder,client):
    folder=Path(folder)
    contract={'source_hashes':packet['source_hashes'],'question':packet['question'],'answer':packet['answer'],
        'settings':cfg,'assessment_core':sha(Path(core.__file__)),
        'literal_span_core':sha(Path(core.__file__).with_name('literal_spans.py'))}
    if (folder/'run.contract.json').exists() and read(folder/'run.contract.json')!=contract:
        raise ValueError('Judging input or configuration changed; use a new assessment folder')
    save(folder/'run.contract.json',contract);save(folder/'input.json',packet)
    # Fresh questions/answers use the same relevance protocol, never historical scores.
    relcfg={**cfg,'model':cfg['relevance_model'],'temperature':0,'max_tokens':6000}
    caller=engine.Caller(client,relcfg,folder/'relevance_calls')
    relevance=relevance_core.judge_relevance(packet['question'],packet['answer'],caller,'agent')
    save(folder/'relevance.json',relevance)
    units=list(packet['units'])
    explanation=read(Path(packet['source'])/'result.json')
    units += [{'id':f'P{i+1:03}','kind':'proposal','text':g['suggested_experiment'],'cited_ids':[]}
              for i,g in enumerate(explanation.get('evidence_gaps',[]))]
    save(folder/'exact_units.json',units)
    core.plan_components(client,folder,units,packet['question'],packet['answer'],cfg['model'])
    final={}
    batch=int(cfg.get('claim_batch_size',3))
    if not 1<=batch<=3:raise ValueError('Claim batch size must be between1and3')
    for i in range(0,len(units),batch):
        final.update(core.evaluate(client,folder/f'batch_{i//batch+1:02}',units[i:i+batch],
            packet['permitted_evidence'],packet['question'],packet['factor'],model=cfg['model'],full_context=packet['answer'],settings=cfg))
    rows=[p for parts in final.values() for p in parts]
    result={'variable':packet['factor'],'status':'assessed','relevance':relevance,
        'relevance_reused':False,'relevance_model':cfg['relevance_model'],'evidence_model':cfg['model'],
        'units':final,'statistics':assessment_statistics(rows),'source_hashes':packet['source_hashes'],
        'frozen_report_sha256':packet['source_hashes']['report.md'],
        'note':'No whole-report acceptance gate and no rewriting based on reviewer labels.'}
    save(folder/'result.json',result)
    return result
