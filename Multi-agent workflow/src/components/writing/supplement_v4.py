"""Historical search-controller kernel, bridged to the existing V3 author pipeline."""
import copy
from common.artifacts import read,save,digest
from . import runner,reference_facts
from .common import serialized
from .web import Web
from .synthesis import SCOPE
from .historical_controller_prompt import STEP as LEGACY_STEP

class HistoricalControllerModel:
    def __init__(self,model):self.model=model
    def llm(self,stage,system,data,limit):
        if not stage.startswith('controller-'):raise ValueError('Historical adapter is only for controller decisions')
        return self.model.llm(stage,LEGACY_STEP,data,limit)

def validate_plan(raw,facts,leads):
    """Keep a model's explicit synthesis disposition outside the literal-fact index."""
    from components.writing.evidence_branches import validate_branches
    value=copy.deepcopy(raw);known={r['id'] for r in leads};background=[];typed=[]
    for row in value.get('background',[]):
        if row.get('fact_id') in known:
            typed.append({'synthesis_id':row['fact_id'],'reason':row.get('reason',''),
                          'role':'Model-assigned hypothesis context; not a publication fact.'})
        else:background.append(row)
    value['background']=background
    value['hypothesis_dispositions']=typed
    return validate_branches(value,facts)

def run(ctx,variable,task,card,original_facts,original_sources,model):
    folder=ctx.out/'04_supplement'/variable/'v4_controller'
    folder.mkdir(parents=True,exist_ok=True)
    # Only current observation and supplied materials; never an old final explanation.
    evidence=copy.deepcopy(original_sources)
    evidence['OBS']={'id':'OBS','text':serialized(task),'title':'Supplied association','scope':'researcher_observation'}
    bundle={'task':task,'card':card,'facts':copy.deepcopy(original_facts),'evidence':evidence,
            'original_condition':serialized({'task':task,'card':card,'status':'Research context, not a proposed mechanistic answer.'})}
    settings=ctx.writing_settings
    usage_path=folder/'web_usage.json'
    usage=read(usage_path) if usage_path.exists() else []
    web=Web(folder/'web',settings,ctx.env,usage)
    controller=HistoricalControllerModel(model)
    try:
        initial_path=folder/'initial_research.state.json'
        if not initial_path.exists():
            state=runner.loop(controller,web,bundle,settings,folder)
            save(initial_path,state)
        initial=read(initial_path);state=initial
        completion=None;followed=False
        if settings.get('completion_review_enabled',True):
            from . import research_check
            completion=research_check.run(model,folder/'completion_review',task,card,original_facts,initial)
            questions=[q for q in completion['questions'] if q['searchable']]
            if questions:
                budget=settings.get('completion_followup_budget',{'searches':2,'pages':2,'steps':8})
                for key,upper in [('searches',4),('pages',6),('steps',16)]:
                    if type(budget.get(key)) is not int or not 0<=budget[key]<=upper:
                        raise ValueError('Invalid completion follow-up budget: '+key)
                follow=folder/'followup';follow.mkdir(exist_ok=True)
                follow_settings={**settings,'max_searches':initial['counts']['searches']+budget['searches'],
                                 'max_pages':initial['counts']['pages']+budget['pages'],
                                 'max_steps':initial['step']+budget['steps']}
                settings_path=follow/'settings.json'
                if settings_path.exists() and read(settings_path)!=follow_settings:
                    raise ValueError('Follow-up budget changed; use a new run directory')
                save(settings_path,follow_settings)
                if not (follow/'state.json').exists():
                    continued=copy.deepcopy(initial)
                    continued.update(phase='running',pending=None,stop_reason=None,stalled=0)
                    continued['gaps']=[{'id':'CHECK_'+q['id'],'question':q['question'],
                                       'changes_claim':q['changes_claim'],'status':'open'} for q in questions]
                    continued['history'].append({'action':'generic_source_scope_review',
                        'reason':'Reassess a completion decision against actual sources, not a preferred mechanism.',
                        'observation':{'status':'ok','issues':completion['issues'],'questions':questions,
                                      'scope':'Model-generated questions and objections, not new literature findings.'}})
                    save(follow/'state.json',continued)
                    save(follow/'start.json',{'initial_state_digest':digest(initial),
                         'questions_origin':'completion_review/result.json','additional_budget':budget,
                         'previous_search_counters_retained':True})
                state=runner.loop(controller,web,bundle,follow_settings,follow)
                followed=True
        save(folder/'final_research.state.json',state)
    finally:save(usage_path,usage)
    facts=copy.deepcopy(original_facts)
    sources={i:copy.deepcopy(s) for i,s in state['evidence'].items() if i!='OBS' and not i.startswith('K')}
    added=[]
    for cid,result in state['read_pages'].items():
        if result.get('status')!='ok':continue
        url=state['candidates'][cid]['url']
        extracted,byid=reference_facts.extract_page_records(model,folder,'read-source-'+cid,task,state['gaps'],{'url':url},result)
        reference_facts.register_records(extracted,byid,result,url,facts,sources,added,[],
                                    'v4_historical_controller_then_original_page_reader')
        for item in added:
            if item['url']==url:
                sources[item['evidence_id']]['original_page_scope']=result['page'].get('scope','original_page')
    # S records are not converted into literal fact entries or source quotations.
    leads=[{'id':i,'text':s['text'],'query':s['query'],'references':s['references'],'scope':SCOPE}
           for i,s in sources.items() if s.get('scope')==SCOPE]
    save(folder/'hypothesis_leads.json',leads)
    save(folder/'new_literal_reference_records.json',added)
    save(folder/'merged_sources.json',sources);save(folder/'merged_facts.json',facts)
    status={'version':'V4','counts':state['counts'],'stop_reason':state['stop_reason'],
            'initial_counts':initial['counts'],'completion_review_enabled':completion is not None,
            'completion_followup_executed':followed,
            'generated_synthesis_parts':len(leads),'new_literal_facts':len(added),
            'scope':'Generated syntheses remain hypothesis leads; source links are not verified entailment.'}
    save(folder/'status.json',status)
    return facts,sources,status
