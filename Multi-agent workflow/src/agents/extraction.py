from pathlib import Path
import subprocess,sys,os,re
from common.artifacts import read,save,commit
from components.extraction.prompts import TEMPLATE,TREND_ANALYSIS_PROMPT,_OIL_DESCRIPTOR_PROMPT

FEATURES=['surfactant_in_water','oil_type','surfactant_in_oil',
          'ratio_of_surfactant_in_water','ratio_of_surfactant_in_oil','ion_concentration_in_water']

def split_associations(text):
    """Adapt the six observations without rewriting generated content."""
    starts=list(re.finditer(r'(?m)^\s*(?:#{1,6}\s*)?(?:\*\*)?([1-6])[.)]\s+',text))
    if len(starts)==6 and [int(m.group(1)) for m in starts]==list(range(1,7)):
        return {f:text[m.start():starts[i+1].start() if i<5 else len(text)].strip()
                for i,(f,m) in enumerate(zip(FEATURES,starts))}
    starts=[]
    for f in FEATURES:
        m=re.search(r'(?m)^\s*(?:#{1,6}\s*)?(?:[-*]\s+)?(?:\*\*)?(?:[1-6][.)]\s*)?`?'+re.escape(f)+r'\b',text)
        if not m:raise ValueError('Six association headings could not be parsed; inspect experiment_pattern.txt')
        starts.append((m.start(),f))
    starts.sort()
    return {f:text[pos:starts[i+1][0] if i<5 else len(text)].strip() for i,(pos,f) in enumerate(starts)}

def run(ctx):
    folder=ctx.out/'01_extraction';science=folder/'science';science.mkdir(parents=True,exist_ok=True)
    cmd=[ctx.config['scientific_python'],'-B','-X','utf8',str((ctx.root.parent/ctx.config.get('shap_pipeline_root','../SHAP analysis pipeline')).resolve()/'shap_analysis/pipeline.py'),
         '--data',str(ctx.inputs['data']),'--output',str(science),'--expected-rows',str(ctx.config['expected_rows'])]
    if ctx.inputs.get('oil'):cmd+=['--oil',str(ctx.inputs['oil'])]
    if ctx.inputs.get('images'):cmd+=['--images',str(ctx.inputs['images'])]
    if ctx.inputs.get('analysis_settings'):cmd+=['--analysis-settings',str(ctx.inputs['analysis_settings'])]
    else:cmd+=['--mode','refit']
    if ctx.inputs.get('refit_settings'):cmd+=['--refit-settings',str(ctx.inputs['refit_settings'])]
    result=subprocess.run(cmd,cwd=ctx.root,text=True,encoding='utf-8',capture_output=True)
    (folder/'scientific_worker.log').write_text(result.stdout+'\n'+result.stderr,encoding='utf-8')
    if result.returncode:raise RuntimeError('SHAP worker failed; see '+str(folder/'scientific_worker.log'))
    summary=read(science/'summary.json')
    trend=(science/'multimodal_shap_explanation.txt').read_text(encoding='utf-8')
    question=TREND_ANALYSIS_PROMPT.replace('{shap_trend_text}',trend)
    oil_context=(science/'oil_descriptor_context.txt').read_text(encoding='utf-8') if ctx.inputs.get('oil') else ''
    oil_evidence=(science/'oil_property_computed.txt').read_text(encoding='utf-8') if ctx.inputs.get('oil') else ''
    bridge=_OIL_DESCRIPTOR_PROMPT.replace('{_oil_descriptor_context}',oil_context).replace('{_oil_property_evidence}',oil_evidence).strip()
    question+='\n\n'+bridge
    question_path=folder/'association_question.txt';question_path.write_text(question,encoding='utf-8')
    key=ctx.env.get('AGICTO_API_KEY') or ctx.env.get('JUDGING_API_KEY') or ctx.env.get('OPENAI_API_KEY')
    env=dict(os.environ);env['EXTRACTION_EMBEDDING_API_KEY']=ctx.env.get('EXTRACTION_EMBEDDING_API_KEY') or key or ''
    host=ctx.config.get('extraction_embedding_base_url',ctx.config['gpt_base_url'])
    result=subprocess.run([ctx.config['scientific_python'],'-X','utf8',str(ctx.root/'components/extraction/association_retrieval.py'),
                           '--science',str(science),'--question',str(question_path),'--host',host],
                          env=env,cwd=ctx.root,text=True,encoding='utf-8',capture_output=True)
    (folder/'retrieval_worker.log').write_text(result.stdout+'\n'+result.stderr,encoding='utf-8')
    if result.returncode:raise RuntimeError('Extraction retrieval failed; see '+str(folder/'retrieval_worker.log'))
    retrieval=read(science/'retrieval_context.json')
    prompt=TEMPLATE.replace('{context}',retrieval['context']).replace('{question}',question)
    save(folder/'llm_input.json',{'prompt':prompt,'retrieval':retrieval,'variables':FEATURES})
    text=ctx.json_model.call('extract',ctx.config['models']['extraction'],'',prompt,7000,text=True)
    (folder/'experiment_pattern.txt').write_text(text,encoding='utf-8')
    save(folder/'associations.json',{'associations':text})
    by_feature=split_associations(text)
    values=[{'id':f,'observation':by_feature[f],'evidence_ids':['STAT_'+f]+(['OIL_PROPERTIES'] if f=='oil_type' else [])} for f in ctx.variables]
    return commit('extraction',folder,{'variables':values,'science_summary':str(science/'summary.json'),
                  'source_data':str(ctx.inputs['data']),'analysis_workflow':summary.get('analysis_workflow')},
                  {**ctx.inputs,'science':science/'summary.json','llm_input':folder/'llm_input.json'})
