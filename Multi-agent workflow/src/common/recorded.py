"""Verified historical handoffs for the same LangGraph; cached stages are explicit.
No old result is relabelled as a new LLM call, literature search, download or index build.
"""
from pathlib import Path
import copy,csv,shutil,subprocess,sys
from .artifacts import read,save,sha,digest,commit

STAGE_FOLDERS={'extraction':'01_extraction','query':'02_query','mining':'03_mining',
               'searching':'04_searching','writing':'05_writing','judging':'06_judging'}

def bundle(ctx):
    spec=ctx.config['recorded_workflow'];root=Path(spec['bundle_root']).resolve()
    manifest=read(root/'manifest.json')
    for name,row in manifest['inputs'].items():
        if name in ctx.inputs and sha(ctx.inputs[name])!=row['sha256']:
            raise ValueError('Recorded '+name+' does not match current input')
    return root,manifest

def validate_bundle(root,manifest):
    for name,expected in manifest['files'].items():
        p=(root/name).resolve()
        if not p.is_relative_to(root):raise ValueError('Recorded path outside bundle')
        if not p.is_file() or sha(p)!=expected:raise ValueError('Recorded asset changed: '+name)
    with (root/manifest['inputs']['data']['path']).open(encoding='utf-8-sig',newline='') as f:
        records=list(csv.DictReader(f))
    if len(records)!=manifest['expected_rows']:raise ValueError('Recorded input row count changed')
    return {'files_verified':len(manifest['files']),'measurement_rows':len(records)}

def copy_stage(source,target):
    target.mkdir(parents=True,exist_ok=True)
    for p in source.rglob('*'):
        if not p.is_file() or '__pycache__' in p.parts:continue
        if p.parent==source and p.name in {'artifact.json','files.json','contract.json','output.json'}:continue
        q=target/p.relative_to(source);q.parent.mkdir(parents=True,exist_ok=True)
        if not q.exists():shutil.copy2(p,q)
        elif sha(q)!=sha(p):raise ValueError('Recorded stage would overwrite a different asset: '+str(q))

def scientific_recheck(ctx,source):
    if not ctx.config['recorded_workflow'].get('scientific_recheck',True):
        return {'mode':'cached_scientific_outputs_only','recomputed':False}
    import numpy as np
    out=ctx.out/'runtime/scientific_recheck';out.mkdir(parents=True,exist_ok=True)
    cmd=[ctx.config['scientific_python'],'-B','-X','utf8',str((ctx.root.parent/ctx.config.get('shap_pipeline_root','../SHAP analysis pipeline')).resolve()/'shap_analysis/pipeline.py'),
         '--mode','refit','--data',str(ctx.inputs['data']),'--expected-rows',str(ctx.config['expected_rows']),
         '--output',str(out),'--oil',str(ctx.inputs['oil']),'--refit-settings',str(ctx.inputs['refit_settings'])]
    # Deliberately reuse the archived grouped model-selection experiment, while recomputing
    # the all-data association model/SHAP. No new cross-validation is claimed here.
    p=subprocess.run(cmd,capture_output=True,text=True,encoding='utf-8',cwd=ctx.root)
    (out/'worker.log').write_text(p.stdout+'\n'+p.stderr,encoding='utf-8')
    if p.returncode:raise ValueError('192-data scientific recheck failed; see runtime/scientific_recheck/worker.log')
    a=np.load(source/'science/shap_arrays.npz');b=np.load(out/'shap_arrays.npz')
    diffs={k:float(np.max(np.abs(a[k]-b[k]))) for k in a.files}
    if any(v>1e-8 for v in diffs.values()):raise ValueError('Recomputed SHAP does not match the cached extraction science')
    check={'mode':'raw192_refit_SHAP_recomputed_grouped_selection_cached','recomputed':True,
           'max_differences':diffs,'data_sha256':sha(ctx.inputs['data']),
           'model_selection_role':'Historical five-model nested grouped selection retained as cached evidence, not rerun.'}
    save(out/'verification.json',check);return check

def execute(ctx,name,state):
    root,manifest=bundle(ctx);entry=manifest['stages'][name];source=root/entry['path']
    folder=ctx.out/STAGE_FOLDERS[name];value=copy.deepcopy(read(source/'output.json'))
    receipt={'mode':'verified_recorded_handoff','stage':name,'original_source':entry['source'],
             'recorded_kind':entry['kind'],'source_manifest_sha256':sha(root/'manifest.json'),
             'new_external_requests':False}
    if name=='extraction':
        receipt['bundle_validation']=validate_bundle(root,manifest)
        receipt['scientific_recheck']=scientific_recheck(ctx,source)
        value['variables']=[r for r in value['variables'] if r['id'] in ctx.variables]
    elif name=='query':
        upstream={r['id']:r for r in state['extraction'].data()['variables']}
        value['variables']={v:r for v,r in value['variables'].items() if v in ctx.variables}
        if set(value['variables'])!=set(ctx.variables):raise ValueError('Missing recorded query variable')
        for v,r in value['variables'].items():
            if r['task']['observation']!=upstream[v]['observation']:raise ValueError('Query association differs from Extraction')
            if r['task']['background']!=ctx.study['background']:raise ValueError('Query background differs from study')
    elif name=='mining':
        plans=state['query'].data()['variables']
        matched=[r for r in value['queries'] if r['variable'] in ctx.variables]
        if set(r['variable'] for r in matched)!=set(ctx.variables):raise ValueError('Missing recorded corpus/query identity')
        for r in matched:
            if r['query']!=plans[r['variable']]['primary_refined_query']:raise ValueError('Mining query differs from Query1')
        value['queries']=matched;value['source_manifest']=str(ctx.inputs['corpus'])
        value['corpus_mode']='recorded_prepared_corpus';value['indexing_required']=False
        receipt['library_note']='Prepared corpus metadata and literal windows reused; full PDFs/index are not required for this replay.'
    elif name=='searching':
        plans=state['query'].data()['variables'];paths={}
        for v in ctx.variables:
            cached=read(source/v/'input.snapshot.json');frame=read(source/v/'manifest.json')
            if frame['task']!=plans[v]['task']:raise ValueError('RAG task differs from Query output')
            if frame['query_plan_digest']!=digest(plans[v]['plan']):raise ValueError('RAG questions differ from Query plan')
            if digest(cached['card'])!=digest(ctx.card):raise ValueError('Recorded RAG used a different materials card')
            if cached['task']!=plans[v]['task']:raise ValueError('RAG bundle task mismatch')
            paths[v]=str(folder/v/'input.snapshot.json')
        value['bundles']=paths;value['library_manifest']=str(folder/'library_manifest.json')
    else:raise ValueError('Recorded stage unsupported: '+name)
    copy_stage(source,folder)
    if name=='extraction':value['science_summary']=str(folder/'science/summary.json');value['source_data']=str(ctx.inputs['data'])
    save(folder/'recorded_receipt.json',receipt)
    parents={k:v.payload for k,v in state.items() if hasattr(v,'payload')}
    parents.update(recorded_manifest=ctx.inputs['recorded_manifest'])
    if name=='extraction':parents.update(data=ctx.inputs['data'],refit_settings=ctx.inputs['refit_settings'])
    if name=='searching':parents['card']=ctx.inputs['card']
    return commit(name,folder,value,parents)
