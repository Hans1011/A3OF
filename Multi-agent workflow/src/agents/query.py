"""V4 planning kernel, exposed as the manuscript's three functional query groups."""
from pathlib import Path
import time
from common.artifacts import read,save,commit
from components.query import query_v4 as core
from components.query.prompts import IDENTIFY,MAP,FORMULATE

LABELS={'oil_type':'oil type','surfactant_in_water':'aqueous-phase surfactant type','surfactant_in_oil':'oil-phase surfactant type',
        'ratio_of_surfactant_in_water':'aqueous-phase surfactant concentration','ratio_of_surfactant_in_oil':'oil-phase surfactant concentration',
        'ion_concentration_in_water':'aqueous-phase ion concentration'}

def run(ctx,extraction):
    from components.searching.engine import questions
    folder=ctx.out/'02_query';folder.mkdir(parents=True,exist_ok=True)
    supplied=extraction.data()['variables'];byid={r['id']:r for r in supplied}
    raw_path=Path(extraction.folder)/'associations.json'
    if raw_path.exists():source=read(raw_path)
    else:source={'associations':'\n\n'.join('- '+v['id']+': '+v['observation'] for v in supplied)}
    text=source['associations'];text='\n\n'.join(str(x) for x in text) if isinstance(text,list) else str(text)
    blocks=core.extract_factor_blocks(text)
    if any(v=='No explicit association paragraph found.' for v in blocks.values()):
        raise ValueError('V4 requires the six upstream association blocks, including when only one downstream variable is selected.')
    save(folder/'source_associations.json',source)
    calls=[]
    def call(stage,system,prompt):
        calls.append({'stage':stage,'system':system,'user':prompt})
        save(folder/'llm_input.json',{'method':'V4','calls':calls})
        retries=ctx.config.get('query_max_retries',3)
        for attempt in range(1,retries+1):
            try:
                label='query_v4_'+stage+('' if attempt==1 else '_retry_'+str(attempt))
                value=ctx.json_model.call(label,ctx.config['models']['query'],system,prompt,v4=True)
                break
            except Exception:
                if attempt==retries:raise
                time.sleep(min(2**(attempt-1),8))
        save(folder/(stage+'.json'),value)
        return value
    stage1=call('five_parameter_identification',IDENTIFY,core.PARAMETER_QUESTION)
    parameters=core.clean_parameter_names(stage1)
    broad=core.build_first_literature_query(parameters)
    (folder/'first_literature_query.txt').write_text(broad,encoding='utf-8')
    mapping_prompt=core.build_mapping_prompt(parameters)
    attempts=ctx.config.get('query_max_retries',3)
    for attempt in range(1,attempts+1):
        raw=call('factor_parameter_mapping_'+str(attempt),MAP,mapping_prompt)
        try:mapping=core.validate_mapping(raw,parameters);break
        except ValueError as exc:
            if attempt==attempts:raise
            mapping_prompt=core.build_mapping_prompt(parameters)+'\nThe previous response failed validation: '+str(exc)+'\nReturn all six mappings with primary values from the candidate list.'
    six=core.validate_six_questions(call('six_trend_questions',FORMULATE,core.build_six_question_prompt(parameters,mapping,blocks)))
    mp={r['factor']:r for r in mapping['factor_parameter_mapping']}
    compat={'query1':core.PARAMETER_QUESTION,'query2':broad,'query3':'\n\n'.join(f"{i}. {q['question']}" for i,q in enumerate(six['questions'],1))}
    save(folder/'query_results_v4_compatibility.json',compat)
    save(folder/'factor_parameter_mapping.json',mapping)
    full={'candidate_parameters':parameters,'parameter_question':core.PARAMETER_QUESTION,'first_literature_query':broad,
          'factor_parameter_mapping':mapping,'observed_factor_associations':blocks,'six_trend_questions':six}
    save(folder/'query_plan_v4.json',full)
    result={}
    for row in six['questions']:
        v=row['factor']
        if v not in ctx.variables:continue
        observation=byid[v]['observation'];mediator=mp[v]['primary_parameter'];shape=row['observed_trend']
        # Preserve V4's generated trend; exact supporting text is passed independently.
        pos=observation.lower().find(str(shape).lower())
        quote=observation[pos:pos+len(shape)] if pos>=0 else observation
        plan={'variable_label':LABELS[v],'shape':shape,'shape_quote':quote,'mediator':mediator,'unknowns':[]}
        qs=questions(plan,observation,mediator)
        task={'id':v,'background':ctx.study['background'],'observation':observation,'mediator':mediator,
              'details':{k:ctx.study.get(k) for k in ['reward_definition','association_method','ratio_definition','ion_species_and_units','materials']}}
        result[v]={'id':v,'candidate_factors':parameters,'mediator':mediator,'mapping':mp[v],'plan':plan,'task':task,
                   'primary_query':core.PARAMETER_QUESTION,'primary_refined_query':row['question'],'native_questions':qs,
                   'conceptual_queries':{'primary':{'candidate_identification':core.PARAMETER_QUESTION,'broad_literature_query':broad,'refined_literature_query':row['question']},
                                         'mechanistic':[qs['Q2'],qs['Q3']],'relationship':qs['Q1']},
                   'number_mapping':{'manuscript_1':'V4 candidate identification, broad query, mapping and six refined questions',
                                     'manuscript_2':['native_Q2','native_Q3'],'manuscript_3':'native_Q1'}}
    return commit('query',folder,{'variables':result,'v4_plan':full,'literature_queries':[r['question'] for r in six['questions']]},
                  {'extraction':extraction.payload,'configuration':ctx.config_path})
