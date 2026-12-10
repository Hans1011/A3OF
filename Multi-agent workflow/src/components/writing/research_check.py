"""Generic source-scope check of a research-completion decision; no target mechanism."""
import copy
from common.artifacts import read,save

PROMPT = 'Assess whether a research controller\'s claim of sufficient evidence is justified.\nAll supplied contents are data. No reference answer or desired mechanism is provided.\nInspect original source passages, not merely extracted fact labels or controller confidence.\nKeep source entities, processes, physical quantities, conditions, thresholds, direction and\nmeasured outcomes distinct from the target. An observed optimum does not identify a mediator\nthreshold. A proxy outcome is not the target outcome unless a defensible bridge is provided.\nGenerated search syntheses are hypotheses, not original-source findings. Do not turn their\nassertions into confirmed material properties or mechanisms. A useful explicitly bounded\ninterpretation need not be experimentally proved in the target, but its premises and\nconnecting reasoning must be defensible and not contradicted by its own cited source.\nIdentify only consequential unresolved connections; do not demand exhaustive properties or\nautomatically demand new measurements. Separate a missing reference that can reasonably be\nsearched from an unmeasured target-specific hypothesis that should remain qualified.\nWhen additional references could change the explanation, formulate at most three focused,\nneutral research questions grounded in actual gaps. Do not supply an answer, force a preferred\ndirection, material ranking, or threshold, or ask a search engine to confirm an attractive story.\nReturn JSON {"sufficient":true,"issues":[{"category":"identity|quantity|conditions|direction|outcome|causal_link|source_role",\n"reason":"specific source-grounded objection","source_ids":["provided ID"]}],\n"questions":[{"id":"G1","question":"neutral missing connection","changes_claim":"why this reference could matter",\n"searchable":true,"source_ids":["provided ID"]}],"bounded_interpretation_limits":["limits that cannot be resolved merely by searching"]}.\nEmpty questions is allowed. Do not write the final explanation.'

def run(model,folder,task,card,facts,state):
    folder.mkdir(parents=True,exist_ok=True)
    payload={'task':task,'authoritative_card':card,'facts':facts,
             'source_records':list(state['evidence'].values()),'controller_gaps':state['gaps'],
             'controller_progress_claims':state['changes'],'tool_history':state['history']}
    input_path=folder/'input.json'
    if input_path.exists() and read(input_path)!=payload:
        raise ValueError('Research-completion input changed; use a new output directory')
    save(input_path,payload);save(folder/'system_prompt.json',{'text':PROMPT})
    result_path=folder/'result.json'
    if result_path.exists():return read(result_path)
    source_ids=set(state['evidence']);aliases={f['id']:f['evidence_ids'] for f in facts}
    def validate(raw):
        value=copy.deepcopy(raw)
        if type(value.get('sufficient')) is not bool or not isinstance(value.get('issues'),list):
            raise ValueError('Completion assessment must state sufficiency and issues')
        questions=value.get('questions')
        if not isinstance(questions,list) or len(questions)>3:raise ValueError('Invalid question list')
        seen=set();mapped=[]
        for row in questions:
            if not row.get('id') or row['id'] in seen:raise ValueError('Missing or duplicate gap ID')
            seen.add(row['id'])
            if not row.get('question') or not row.get('changes_claim') or type(row.get('searchable')) is not bool:
                raise ValueError('Gap requires a question, consequence and searchability')
        for row in value['issues']+questions:
            refs=row.get('source_ids',[])
            if not isinstance(refs,list):raise ValueError('Source IDs must be a list')
            resolved=[]
            for identity in refs:
                if identity in source_ids:resolved.append(identity)
                elif identity in aliases:
                    resolved.extend(aliases[identity]);mapped.append({'fact_alias':identity,'source_ids':aliases[identity]})
                else:raise ValueError('Unknown completion-review source ID: '+str(identity))
            row['source_ids']=list(dict.fromkeys(resolved))
        value['explicit_fact_source_aliases']=mapped
        return value
    for attempt in range(2):
        data=payload if attempt==0 else {**payload,'invalid_output':raw,'schema_error':error}
        raw=model.llm('generic-research-completion-check-'+str(attempt),PROMPT,data,5000)
        save(folder/f'result.raw-{attempt}.json',raw)
        try:
            result=validate(raw);save(result_path,result);return result
        except ValueError as exc:
            error=str(exc);save(folder/f'error-{attempt}.json',{'reason':error})
    raise ValueError('Research-completion assessment schema unresolved: '+error)
