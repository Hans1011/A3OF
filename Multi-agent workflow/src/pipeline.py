"""192 observations -> typed six-agent LangGraph pipeline; every hand-off is produced in this run."""
from pathlib import Path
from dataclasses import dataclass
from typing import TypedDict
import sys,os,json,argparse,shutil,hashlib
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
from common.artifacts import read,save,sha,digest,Artifact,verify_tree
from common.llm_client import JsonModel
from common.audit_log import emit,exception
from common.settings import load_config

@dataclass
class Context:
    root:Path
    out:Path
    config:dict
    config_path:Path
    inputs:dict
    env:dict
    study:dict
    card:dict
    variables:list
    retrieval_settings:dict
    writing_settings:dict
    judging_settings:dict
    json_model:object=None

class State(TypedDict,total=False):
    extraction:Artifact
    query:Artifact
    mining:Artifact
    searching:Artifact
    writing:Artifact
    judging:Artifact

def prepare_context(config_path,output,only=None,resume=False,model_mode='live'):
    from dotenv import dotenv_values
    cfg=load_config(config_path);out=Path(output).resolve()
    if cfg.get('dependency_dir'):sys.path.insert(0,cfg['dependency_dir'])
    if out.is_relative_to(PROJECT) and not out.is_relative_to(PROJECT/'runs'):raise ValueError('Output must be separate or under runs/')
    out.mkdir(parents=True,exist_ok=True)
    env={}
    for f in cfg.get('private_env_files',[]):
        if Path(f).is_file():env.update({k:v for k,v in dotenv_values(f).items() if v})
    env.update({k:v for k,v in dotenv_values(PROJECT/'.env').items() if v})
    env.update(os.environ)
    # Resolve the user's existing GPT-provider credential without copying secrets into the package.
    if not (env.get('AGICTO_API_KEY') or env.get('JUDGING_API_KEY')) and cfg.get('local_credential_root'):
        from components.judging import engine as judge_engine
        previous_root=judge_engine.ROOT
        try:
            judge_engine.ROOT=Path(cfg['local_credential_root'])/'judging_agent_combined'
            env['AGICTO_API_KEY']=judge_engine.load_key()
        finally:judge_engine.ROOT=previous_root
    if env.get('OPENAI_API_KEY') and not (env.get('JUDGING_API_KEY') or env.get('AGICTO_API_KEY')):
        env['JUDGING_API_KEY']=env['OPENAI_API_KEY']
    # Explicit writer configuration; no accidental use of an indexing model.
    env['QUERY_LLM_MODEL']=cfg['models']['writing']
    env['QUERY_LLM_BINDING_HOST']=cfg['qwen_base_url']
    key=env.get('AGICTO_API_KEY') if 'agicto' in cfg['qwen_base_url'] else (env.get('QUERY_LLM_BINDING_API_KEY') or env.get('LLM_BINDING_API_KEY'))
    if key:env['QUERY_LLM_BINDING_API_KEY']=key
    paths={k:(Path(v) if Path(v).is_absolute() else PROJECT/v).resolve() for k,v in cfg['inputs'].items() if v}
    variables=only or cfg['variables']
    if not variables or len(set(variables))!=len(variables) or not set(variables)<=set(cfg['variables']):raise ValueError('Invalid variable selection')
    effective={};generated={}
    for section in ['retrieval','writing','judging']:
        key=section+'_settings'
        effective[section]=read(paths[key]) if key in paths else cfg[section]
        if key not in paths:generated[key]=json.dumps(effective[section],ensure_ascii=False,indent=2,allow_nan=False)
    hashes={k:sha(v) for k,v in paths.items()}
    hashes.update({k:hashlib.sha256(v.encode('utf8')).hexdigest() for k,v in generated.items()})
    code_hashes={str(p.relative_to(ROOT)):sha(p) for base in ['common','agents','components'] for p in (ROOT/base).rglob('*.py')}
    code_hashes['pipeline.py']=sha(ROOT/'pipeline.py')
    code_hashes['runtime.py']=sha(ROOT/'runtime.py')
    analysis_root=(PROJECT/cfg.get('shap_pipeline_root','../SHAP analysis pipeline')).resolve()
    for module in (analysis_root/'shap_analysis').glob('*.py'):
        code_hashes['shap_analysis/'+module.name]=sha(module)
    contract={'config':cfg,'input_hashes':hashes,'variables':variables,'code_hashes':code_hashes}
    old=out/'run.contract.json'
    if old.exists():
        if not resume:raise ValueError('Existing run requires --resume')
        if read(old)!=contract:raise ValueError('Code, configuration or source inputs changed; use a new run directory')
    elif any(x.name not in {'.pipeline.lock','process.log'} for x in out.iterdir()):raise ValueError('Nonempty output without run contract')
    save(old,contract)
    # Snapshot inputs so audit/replay does not rely on mutable external paths.
    copies={}
    for k,path in paths.items():
        target=out/'00_inputs'/(k+path.suffix)
        if target.exists() and sha(target)!=hashes[k]:raise ValueError('Saved input snapshot changed')
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():shutil.copy2(path,target)
        copies[k]=target
    for key,text in generated.items():
        target=out/'00_inputs'/(key+'.json')
        if target.exists() and sha(target)!=hashes[key]:raise ValueError('Saved effective settings changed')
        if not target.exists():target.write_bytes(text.encode('utf8'))
        copies[key]=target
    save(out/'00_inputs/config.json',cfg)
    ctx=Context(ROOT,out,cfg,out/'00_inputs/config.json',copies,env,read(copies['study']),read(copies['card']),variables,
                read(copies['retrieval_settings']),read(copies['writing_settings']),read(copies['judging_settings']))
    ctx.json_model=JsonModel(env,cfg,out/'model_calls',model_mode)
    emit(out,'pipeline','resume' if resume else 'start',{'input_hashes':hashes,'variables':variables,'code_hash':digest(code_hashes)},env)
    return ctx

def build_graph(ctx,stop_after=None):
    from langgraph.graph import StateGraph,END
    from agents import extraction
    from agents import query
    from agents import mining
    from agents import searching
    from agents import writing
    from agents import judging
    graph=StateGraph(State)
    functions=[('extraction',lambda s:extraction.run(ctx)),('query',lambda s:query.run(ctx,s['extraction'])),
               ('mining',lambda s:mining.run(ctx,s['query'])),('searching',lambda s:searching.run(ctx,s['query'],s['mining'])),
               ('writing',lambda s:writing.run(ctx,s['searching'])),('judging',lambda s:judging.run(ctx,s['writing']))]
    names=[name for name,_ in functions]
    if stop_after:functions=functions[:names.index(stop_after)+1]
    def node(name,fn):
        def execute(state):
            print('START '+name,flush=True)
            parents={k:{'path':v.payload,'sha256':v.sha256} for k,v in state.items() if isinstance(v,Artifact)}
            emit(ctx.out,name,'start',{'upstream':parents},ctx.env)
            try:
                if name in ctx.config.get('recorded_workflow',{}).get('stages',[]):
                    from common.recorded import execute
                    artifact=execute(ctx,name,state)
                else:artifact=fn(state)
            except BaseException as exc:
                exception(ctx.out,name,exc,ctx.env,parents)
                raise
            save(ctx.out/'last_completed.json',{'stage':name,'artifact':artifact.payload})
            emit(ctx.out,name,'completed',{'artifact':artifact.payload,'sha256':artifact.sha256},ctx.env)
            print('DONE '+name,flush=True)
            return {name:artifact}
        return execute
    for name,fn in functions:graph.add_node(name,node(name,fn))
    graph.set_entry_point(functions[0][0])
    for (a,_),(b,_) in zip(functions,functions[1:]):graph.add_edge(a,b)
    graph.add_edge(functions[-1][0],END)
    return graph.compile()

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,default=PROJECT/'config.json')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--only',action='append');p.add_argument('--resume',action='store_true')
    p.add_argument('--dependency-dir',type=Path);p.add_argument('--stop-after',choices=['extraction','query','mining','searching','writing','judging'])
    p.add_argument('--gpt-mode','--model-mode',dest='model_mode',choices=['live','recorded'],default='live',
                   help='Controls GPT extraction/query requests only; does not restore old Writing answers.')
    p.add_argument('--verify-only',action='store_true')
    args=p.parse_args(argv)
    if args.dependency_dir:sys.path.insert(0,str(args.dependency_dir))
    if args.verify_only:
        result=verify_tree(args.output);print(json.dumps(result,indent=2));return 0 if result['passed'] else 1
    from runtime import output_lock
    with output_lock(args.output):
        ctx=prepare_context(args.config,args.output,args.only,args.resume,args.model_mode)
        try:
            result=build_graph(ctx,args.stop_after).invoke({})
            audit=verify_tree(ctx.out);save(ctx.out/'artifact_audit.json',audit)
            # Full run snapshot includes exact API outputs, selected sources, scientific arrays and code/config hashes.
            from dataclasses import asdict
            save(ctx.out/'pipeline_result.json',{k:asdict(v) for k,v in result.items()})
            print(json.dumps({'completed_stages':list(result),'artifact_integrity':audit,'output':str(ctx.out)},ensure_ascii=False,indent=2))
            if not audit['passed']:return 1
            if 'judging' in result and any(v['status']=='error' for v in result['judging'].data()['results'].values()):return 2
            return 0
        except Exception as exc:
            save(ctx.out/'failure.json',{'type':type(exc).__name__,'message':str(exc) if isinstance(exc,(ValueError,FileNotFoundError)) else 'Inspect stage logs; provider secrets not echoed'})
            exception(ctx.out,'pipeline',exc,ctx.env)
            raise

if __name__=='__main__':raise SystemExit(main())
