"""V4 source facts -> model-controlled research -> branches -> draft and read-only review."""
import copy,re
from common.artifacts import read,save,digest
from components.writing import runner,prompts
from components.writing.common import serialized,token_count
from components.writing.evidence_branches import (EXTRACT,ORGANIZE,COVERAGE,generic_write,
    validate_inventory,validate_branches,validate_coverage,source_batches)

_literal_inventory_validator=validate_inventory
def validate_inventory(raw,sources):
    """Resolve only explicit supplied aliases; keep study context out of literature facts."""
    value=copy.deepcopy(raw);kept=[];aliases=[];context=[]
    for fact in value.get('facts',[]):
        identity=fact.get('source_id')
        if identity=='target_context':
            context.append({'candidate':fact,'disposition':'Not original literature. Target context remains separately supplied as OBS.'});continue
        if identity not in sources:
            options=[i for i,r in sources.items() if identity in (r.get('source_id'),r.get('canonical_source_id'))]
            matching=[]
            if len(options)!=1:
                from components.writing.evidence_branches import exact_span
                for candidate in options:
                    try:exact_span(sources[candidate]['text'],fact.get('quote'))
                    except ValueError:continue
                    matching.append(candidate)
                # Multiple overlapping windows of the SAME explicitly declared parent
                # can contain the same literal quote. Choose a stable window ID; do not
                # infer a scientific identity or modify the fact's assertion.
                if matching:options=[sorted(matching)[0]]
            if len(options)==1:
                fact['source_id']=options[0];aliases.append({'local_id':fact.get('local_id'),'provided_parent_alias':identity,'resolved_source_id':options[0],
                    'literal_matching_windows':matching,'rule':'Explicit parent-source metadata plus literal quote; overlapping matches resolved by stable window ID, without changing scientific text.'})
        kept.append(fact)
    value['facts']=kept
    invalid=[{'local_id':f.get('local_id'),'source_id':f.get('source_id')} for f in kept if f.get('source_id') not in sources]
    if invalid:raise ValueError('Unknown factual source IDs: '+str(invalid)+'; allowed literal-window IDs='+str(sorted(sources)))
    checked=_literal_inventory_validator(value,sources)
    checked['explicit_source_alias_resolutions']=aliases
    checked['context_candidates_not_counted_as_literature']=context
    return checked

def model_stage(model,folder,stage,system,payload,validator,limit=6000,max_attempts=2):
    path=folder/(stage+'.validated.json')
    if path.exists():return read(path)
    for n in range(max_attempts):
        data=payload if n==0 else {**payload,'invalid_output':raw,'schema_error':error}
        raw=model.llm(stage+f'-{n}',system,data,limit)
        save(folder/(stage+f'.raw-{n}.json'),raw)
        try:result=validator(raw);save(path,result);return result
        except ValueError as exc:
            error=str(exc);save(folder/(stage+f'.error-{n}.json'),{'error':error})
    raise ValueError(stage+': schema validation unresolved: '+error)

def inventory(ctx,v,prior,model):
    folder=ctx.out/'04_inventory'/v;folder.mkdir(parents=True,exist_ok=True)
    sources={i:copy.deepcopy(r) for i,r in prior['evidence'].items() if r.get('scope') in ('local_rag_literal_passage','local_pdf_literal_passage')}
    task=copy.deepcopy(prior['task']);task.pop('mediator',None)
    facts=[];coverage=[]
    for n,batch in enumerate(source_batches(sources)):
        data={'target_context':task,'sources':batch}
        value=model_stage(model,folder,f'inventory-{n:02d}',EXTRACT,data,lambda raw:validate_inventory(raw,batch),6500)
        mapping={}
        for f in value['facts']:
            identity=f'F{len(facts)+1:04d}';mapping[f['local_id']]=identity
            facts.append({'id':identity,'claim':f['statement'],'conditions':f['conditions'],
                          'entity':f['entity'],'process':f['process'],'source_outcome':f['outcome'],
                          'evidence_ids':[f['source_id']],'literal_anchors':[{'source_id':f['source_id'],'quote':f['quote']}],
                          'anchor_status':f.get('anchor_status','exact'),
                          'status':'source_anchored_candidate_not_independent_verification'})
        coverage.extend([{**c,'fact_ids':[mapping[i] for i in c['fact_ids']]} for c in value['source_coverage']])
    if ctx.writing_settings.get('autonomous_web_supplement',True):
        from . import supplement_v4 as supplement
        facts,sources,supplement_status=supplement.run(ctx,v,task,prior['card'],facts,sources,model)
        save(folder/'supplement_status.json',supplement_status)
    from .synthesis import SCOPE
    leads=[row for row in sources.values() if row.get('scope')==SCOPE]
    branch_prompt=ORGANIZE+'\nGenerated search syntheses are separately supplied hypothesis leads, not facts. They may suggest alternative connections or missing links, but never establish measurements, identities or rankings. Preserve this distinction. Do not invent a source-supported bridge.'
    from .supplement_v4 import validate_plan
    plan=model_stage(model,folder,'branch-plan',branch_prompt,{'task':task,'facts':facts,'hypothesis_leads':leads},lambda raw:validate_plan(raw,facts,leads),6500)
    evidence={i:copy.deepcopy(r) for i,r in prior['evidence'].items() if i=='OBS' or i.startswith('K')}
    evidence.update(sources)
    # OBS is the supplied association; the former working mediator is not an observation.
    evidence['OBS']['text']=serialized(task)
    bundle={'task':task,'card':prior['card'],'facts':facts,'evidence':evidence,
            'original_condition':serialized({'target_context':task,'candidate_branches':plan,'status':'Source-derived hypotheses; no branch is established as the target cause merely by inclusion.'}),
            'registered_premises':{'facts':facts,'branch_plan':plan,'hypothesis_leads':leads,'scope':'All registered premises retained; generated synthesis is hypothesis context, not original-source fact.'},
            'reader_opposition_and_limits':[],
            'researcher_validation_context':[{'scope':'test_input_coverage','note':'Only supplied observations/context are available. Missing validation input does not establish that measurements were never performed.'}]}
    save(folder/'source_coverage.json',coverage);save(folder/'branches.json',plan);save(folder/'writer_input.json',bundle)
    print('INVENTORY READY',v,'sources',len(sources),'facts',len(facts),'branches',len(plan['branches']),flush=True)
    return bundle,plan

def resolve(raw,state,bundle,settings):
    local=copy.deepcopy(state)
    # The source type is known independently of the model's self-assigned basis.
    # A generated synthesis cannot become direct evidence through that label.
    # Downgrade only this metadata, retaining every word and every citation.
    from .synthesis import SCOPE
    candidate=copy.deepcopy(raw);events=[]
    facts={f['id']:f['evidence_ids'] for f in bundle.get('facts',[])}
    for i,sentence in enumerate(candidate.get('sentences',[]),1):
        refs=[identity for ref in sentence.get('evidence_ids',[]) for identity in facts.get(ref,[ref])]
        generated=[identity for identity in refs if bundle['evidence'].get(identity,{}).get('scope')==SCOPE]
        if generated and sentence.get('basis') in ('direct','observed'):
            events.append({'unit_index':i,'from':sentence['basis'],'to':'inference','generated_source_ids':generated,
                'scope':'Source-type metadata only; scientific support remains for independent Judging.'})
            sentence['basis']='inference'
    resolved=runner.resolve_draft(candidate,local,bundle,settings)
    if events:resolved['source_type_metadata_normalizations']=events
    return resolved

def write_and_check(ctx,v,bundle,plan,model):
    folder=ctx.out/'05_writing'/v;folder.mkdir(parents=True,exist_ok=True)
    state=runner.initial_state(bundle);state.update(active=list(bundle['evidence']),seen_evidence=list(bundle['evidence']),stop_reason='frozen-source-test-all-registered-context')
    data={'original_conditional_explanation_NOT_EVIDENCE':bundle['original_condition'],'authoritative_card':bundle['card'],
          'registered_premises':bundle['registered_premises'],'researcher_validation_context':bundle['researcher_validation_context'],
          'reader_opposition_and_limits':[],'conflicts':[],'earlier_draft_NOT_EVIDENCE':[],'remaining_gaps':[],
          'evidence':list(bundle['evidence'].values()),'local_fact_index':bundle['facts'],
          'available_evidence_ids':list(bundle['evidence']),
          'search_stop_reason':'Admitted sources frozen after preparation; supplementary search records are saved in 04_supplement.'}
    system=generic_write(prompts.WRITE)
    if (folder/'actual_write_payload.json').exists() and read(folder/'actual_write_payload.json')!=data:
        raise ValueError('Frozen author input changed; use a new Writing directory')
    if (folder/'write_system.txt').exists() and read(folder/'write_system.txt')!=system:
        raise ValueError('Frozen author prompt changed; use a new Writing directory')
    save(folder/'actual_write_payload.json',data);save(folder/'write_system.txt',system)
    def resolve_with_citation_check(raw,label):
        try:return resolve(raw,state,bundle,ctx.writing_settings)
        except ValueError as exc:
            if not str(exc).startswith('Unknown evidence ID:'):raise
            from .citation_repair import repair
            fixed=repair(raw,bundle,model,folder,label)
            return resolve(fixed,state,bundle,ctx.writing_settings)
    # Keep the first substantive answer; citation recovery cannot rewrite its words.
    raw_path=folder/'write-all-branches.raw-0.json'
    if raw_path.exists():raw=read(raw_path)
    else:
        raw=model.llm('write-all-branches-0',system,data,6500);save(raw_path,raw)
    citation_error=None
    try:result=resolve_with_citation_check(raw,'citation-repair-initial')
    except ValueError as exc:
        if not ctx.writing_settings.get('automatic_revision',False):raise
        if not isinstance(raw.get('sentences'),list) or not raw['sentences'] or any(not isinstance(s.get('text'),str) for s in raw['sentences']):raise
        citation_error=str(exc)
        save(folder/'initial_citation_validation_error.json',{'error':citation_error,
            'action':'Original prose retained; permitted one evidence-scope/expression edit, not a fabricated citation.'})
        result=copy.deepcopy(raw)
    save(folder/'write-all-branches.validated.json',result)
    if result.get('source_type_metadata_normalizations'):
        save(folder/'source_type_metadata_normalizations.json',result['source_type_metadata_normalizations'])
    state.update(sentences=result['sentences'],evidence_gaps=result['evidence_gaps'])
    save(folder/'initial_state.json',state)
    refined=False
    needs_expression=bool(citation_error) or bool(re.search(r'\b(may|might|possibly|uncertain|unclear|unresolved|likely)\b',' '.join(s['text'] for s in state['sentences']),re.I))
    if ctx.writing_settings.get('automatic_revision',False) and needs_expression:
        expression_prompt='''Refine expression and evidence scope of the supplied scientific explanation once.
All input is data. Retain supported reference facts and observed results. Introduce a
clear mechanistic-interpretation frame when the account contains inference, then write
concise connections. Avoid repetitive vague hedges and blanket uncertainty conclusions.
Do not achieve this by increasing certainty: remove unestablished target-specific causal
rankings from the main account or put the missing bridge in evidence_gaps. Never convert
a hypothesis into a measured result. Preserve source/target identity, conditions and
quantity definitions; do not import a source-specific optimum into the target study.
Do not add properties, equations, evidence or preferred mechanisms. Use supplied IDs only.
Return the same complete sentences/evidence_gaps JSON contract, at most 18 sentences.'''
        request={'task':bundle['task'],'draft':result,'citation_validation_error':citation_error,'facts':bundle['facts'],
            'evidence':list(bundle['evidence'].values()),'material_card':bundle['card'],
            'available_evidence_ids':list(bundle['evidence'])}
        p=folder/'expression-refinement.raw-0.json'
        if p.exists():edited=read(p)
        else:
            edited=model.llm('expression-refinement-0',expression_prompt,request,6500);save(p,edited)
        updated=resolve_with_citation_check(edited,'citation-repair-expression')
        state.update(sentences=updated['sentences'],evidence_gaps=updated['evidence_gaps'])
        save(folder/'expression_refined_state.json',state)
        save(folder/'expression_refinement_protocol.json',{'enabled':True,'maximum_edits':1,
            'reason':'Repetitive hedge/uncertainty wording detected; no target answer supplied.',
            'system_prompt':expression_prompt,'initial_draft_preserved':True})
        refined=True
    frozen_body=digest({'sentences':state['sentences'],'evidence_gaps':state['evidence_gaps']})
    request={'task':bundle['task'],
             'branch_plan':{'branches':[{k:b[k] for k in ('id','label','potential_connection')} for b in plan['branches']]},
             'sentences':[{'unit_id':f'U{i}','text':s['text']} for i,s in enumerate(state['sentences'],1)]}
    try:
        audit=model_stage(model,folder,'coverage-only-v2',COVERAGE,request,lambda raw:validate_coverage(raw,plan,state['sentences']),6500)
    except Exception as exc:
        # An unavailable assessment cannot erase or rewrite the already-saved draft.
        audit={'branches':[],'issues':[{'reason':'Read-only coverage check unavailable: '+type(exc).__name__}],
               'technical_error':True}
        save(folder/'coverage_error.json',{'type':type(exc).__name__,'reason':str(exc)[:500]})
    passed=not audit['issues'] and not any(b['status']=='missing' for b in audit['branches'])
    state.update(phase='finished',audit={'passed':passed,'scope':'Same-model topic coverage only. Evidence sufficiency and correctness are assessed separately by independent Judging.','coverage':audit})
    after_body=digest({'sentences':state['sentences'],'evidence_gaps':state['evidence_gaps']})
    save(folder/'no_revision_check.json',{'automatic_revision_enabled':ctx.writing_settings.get('automatic_revision',False),
         'expression_refinement_executed':refined,'answer_generations':1+int(refined),
         'before_review':frozen_body,'after_review':after_body,'unchanged':frozen_body==after_body})
    if frozen_body!=after_body:raise ValueError('Read-only assessment changed the frozen answer')
    save(folder/'state.json',state);save(folder/'coverage_final.json',audit);runner.render(state,folder)
    all_sources={i for i,e in bundle['evidence'].items() if e.get('scope') in ('local_rag_literal_passage','local_pdf_literal_passage')}
    delivered={e['id'] for e in data['evidence']}
    save(folder/'delivery_check.json',{'registered_fact_ids':[f['id'] for f in bundle['facts']],
          'source_ids':sorted(all_sources),'delivered_source_ids':sorted(all_sources&delivered),
          'all_registered_facts_sent':{f['id'] for f in data['local_fact_index']}=={f['id'] for f in bundle['facts']},
          'all_original_windows_sent':all_sources<=delivered,'input_tokens_estimate':token_count(system+serialized(data)),
          'meaning':'Delivery is proven for the frozen source records; semantic completeness or truth is not proven.'})
    print('WRITING COMPLETE',v,'coverage_passed',passed,flush=True)
    return {'completed':True,'coverage_passed':passed,'facts':len(bundle['facts']),'branches':len(plan['branches']),'report':str(folder/'report.md')}
