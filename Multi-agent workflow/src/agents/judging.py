"""Judging: relevance and scoped evidence assessments for every unchanged Writing report."""
from pathlib import Path
from common.artifacts import read,save,commit

def run_variable(ctx,v,path):
    from openai import OpenAI
    from components.judging import engine,assessment
    key=ctx.env.get('JUDGING_API_KEY') or ctx.env.get('AGICTO_API_KEY') or ctx.env.get('QUERY_LLM_BINDING_API_KEY')
    if not key:raise ValueError('Independent judging credential missing')
    cfg=ctx.judging_settings
    with OpenAI(api_key=key,base_url=cfg['base_url'],timeout=cfg['timeout_seconds'],max_retries=0) as client:
        packet=assessment.load_packet(Path(path))
        result=assessment.run_packet(packet,cfg,ctx.out/'06_judging'/v,client)
    return {'status':'assessed','relevance_score':result['relevance']['score'],
            'report':(Path(path)/'report.md').read_text(encoding='utf-8'),'assessment':result}

def summarize_assessments(completed,variables):
    from components.judging.assessment import assessment_statistics
    rows=[];parts=[]
    for v in variables:
        if v not in completed:continue
        a=completed[v]['assessment'];stat=a['statistics'];parts.extend(p for unit in a['units'].values() for p in unit)
        labels=stat['labels'];ratio=stat['descriptive_acceptable_parts']
        rows.append({'variable':v,'status':'assessed','relevance_score':a['relevance']['score'],
            'supported':labels.get('supported',0),'bounded_inference':labels.get('bounded_inference',0),
            'insufficient':labels.get('insufficient',0),'contradicted':labels.get('contradicted',0),
            'not_applicable':labels.get('not_applicable',0),'descriptive_numerator':ratio['numerator'],
            'descriptive_denominator':ratio['denominator'],'descriptive_fraction':ratio['fraction']})
    return {'reports_submitted':len(variables),'reports_assessed':len(completed),
        'reports_with_technical_error':len(variables)-len(completed),
        'overall':assessment_statistics(parts),'per_variable':rows,
        'scope':'Completed assessments only; incomplete runs are explicitly marked. No whole-report acceptance rate.'}

def run(ctx,writing):
    from concurrent.futures import ThreadPoolExecutor,as_completed
    from common.audit_log import emit,exception
    import csv
    folder=ctx.out/'06_judging';outputs=writing.data()['outputs'];completed={};errors=[]
    workers=int(ctx.config.get('judging_concurrency',2))
    if not 1<=workers<=2:raise ValueError('Judging concurrency must be1or2')
    def execute(v,path):
        emit(ctx.out,'judging.'+v,'start',{'writer':path},ctx.env)
        try:
            result=run_variable(ctx,v,path)
            emit(ctx.out,'judging.'+v,'completed',{'status':result['status']},ctx.env)
            return result
        except BaseException as exc:
            exception(ctx.out,'judging.'+v,exc,ctx.env,{'writer':path});raise
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending={pool.submit(execute,v,path):v for v,path in outputs.items()}
        for future in as_completed(pending):
            v=pending[future]
            try:completed[v]=future.result()
            except Exception as exc:errors.append({'variable':v,'exception_type':type(exc).__name__})
    statistics=summarize_assessments(completed,outputs)
    save(folder/'assessment_summary.json',statistics)
    with (folder/'assessment_by_variable.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        fields=['variable','status','relevance_score','supported','bounded_inference','insufficient','contradicted','not_applicable','descriptive_numerator','descriptive_denominator','descriptive_fraction']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(statistics['per_variable'])
    if errors:
        save(folder/'failed_variables.json',errors)
        if any(e['exception_type']=='ProviderQuotaError' for e in errors):
            from components.judging.engine import ProviderQuotaError
            raise ProviderQuotaError('Independent Judging is incomplete: configured GPT provider reports insufficient_quota. Add provider credit and resume; saved explanations are unchanged.')
        raise ValueError('Independent assessment failed for '+','.join(e['variable'] for e in errors))
    results={v:{k:completed[v][k] for k in ['status','relevance_score']} for v in outputs}
    combined=[]
    for v in outputs:
        a=completed[v]['assessment'];combined.append('## '+v+'\n\n'+completed[v]['report']+
            '\n\n### Independent assessment\n\nRelevance: '+str(a['relevance']['score'])+
            '\n\n'+__import__('json').dumps(a['statistics'],ensure_ascii=False,indent=2))
    (ctx.out/'explanations_with_assessments.md').write_text('\n\n'.join(combined),encoding='utf-8')
    reports=['## '+v+'\n\n'+completed[v]['report'] for v in outputs]
    (ctx.out/'final_explanations.md').write_text('# Explanations\n\n'+'\n\n'.join(reports),encoding='utf-8')
    save(ctx.out/'assessment.json',{'protocol':'full_context_fixed_components_literal_spans_v4','statuses':results,'statistics':statistics,
        'note':'All assessed reports retained; no whole-report acceptance gate.'})
    return commit('judging',folder,{'results':results,'statistics':str(folder/'assessment_summary.json')},
        {'writing':writing.payload,'settings':ctx.inputs['judging_settings']})
