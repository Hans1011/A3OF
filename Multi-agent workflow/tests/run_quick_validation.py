"""Run the four-variable checkpoint demo with current Writing and Judging."""
from pathlib import Path
import argparse,csv,datetime,hashlib,html,json,os,subprocess,sys
from concurrent.futures import ThreadPoolExecutor,as_completed
PROJECT=Path(__file__).resolve().parents[1]
DATA=PROJECT/'tests/data'
VARIABLES=['ion_concentration_in_water','ratio_of_surfactant_in_water','oil_type','surfactant_in_water']

def bootstrap():
    machine=Path.home()/'.config/a3of/runtime.json'
    runtime=json.loads(machine.read_text('utf-8-sig')) if machine.is_file() else {}
    interpreter=os.environ.get('A3OF_PYTHON') or runtime.get('python')
    if interpreter and Path(interpreter).is_file() and Path(interpreter).resolve()!=Path(sys.executable).resolve() and not os.environ.get('A3OF_DEMO_REEXEC'):
        env=dict(os.environ,A3OF_DEMO_REEXEC='1',PYTHONDONTWRITEBYTECODE='1')
        raise SystemExit(subprocess.call([interpreter,'-B','-X','utf8',str(Path(__file__).resolve()),*sys.argv[1:]],env=env))
    dependency=os.environ.get('A3OF_DEPENDENCY_DIR') or runtime.get('dependency_dir')
    if dependency:sys.path.insert(0,dependency)
    sys.path.insert(0,str(PROJECT/'src'))

def writing_bundle(prior,prepared,card):
    """Rebuild the original source preparation without duplicating the shared card or facts."""
    evidence=prior['evidence'];facts=prepared['facts'];plan=prepared['branches']
    condition={**prepared['condition_context'],prepared['condition_task_key']:prior['task'],'candidate_branches':plan}
    return {'task':prior['task'],'card':card,'facts':facts,'evidence':evidence,
        'original_condition':json.dumps(condition,ensure_ascii=False,sort_keys=True),
        'registered_premises':{'facts':facts,'branch_plan':plan,
            'hypothesis_leads':[evidence[i] for i in prepared['hypothesis_lead_ids']],
            'scope':prepared['premise_scope']},
        'reader_opposition_and_limits':prepared['reader_opposition_and_limits'],
        'researcher_validation_context':prepared['researcher_validation_context']}

def publish_explanations(output,variables,open_result=False):
    reports=[];sections=[]
    labels={'ion_concentration_in_water':'Ion concentration','ratio_of_surfactant_in_water':'Aqueous surfactant concentration','oil_type':'Oil type','surfactant_in_water':'Aqueous surfactant type'}
    for v in variables:
        report=(output/'05_writing'/v/'report.md').read_text('utf-8')
        reports.append('## '+v+'\n\n'+report)
        sections.append('<section><h2>'+labels[v]+'</h2><pre>'+html.escape(report)+'</pre></section>')
    (output/'final_explanations.md').write_text('# Explanations\n\n'+'\n\n'.join(reports),'utf-8')
    page='<!doctype html><meta charset="utf-8"><title>Four-variable explanations</title><style>body{max-width:1100px;margin:40px auto;padding:0 20px;font:17px/1.65 Arial}pre{white-space:pre-wrap;font:16px/1.65 Arial}section{border-top:1px solid #ddd;margin-top:25px}</style><h1>Explanations and references</h1>'+''.join(sections)
    result=output/'explanations.html';result.write_text(page,'utf-8')
    if open_result:
        import webbrowser
        webbrowser.open(result.as_uri())

def main(argv=None):
    bootstrap()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=PROJECT/'runs'/('quick_demo_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')))
    p.add_argument('--only',action='append',choices=VARIABLES)
    p.add_argument('--prepare-only',action='store_true',help='Refit SHAP and load the four historical checkpoints without model calls.')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--open-result',action='store_true')
    a=p.parse_args(argv)
    from common.artifacts import read,save,sha,commit,verify_tree
    from common.settings import load_config
    from pipeline import prepare_context,State
    from runtime import output_lock
    from agents import judging
    from components.writing import runner,workflow
    from langgraph.graph import StateGraph,END
    variables=a.only or VARIABLES
    cfg=load_config(PROJECT/'config.json');cfg['variables']=variables
    config=a.output.parent/(a.output.name+'_config.json');save(config,cfg)
    associations=read(DATA/'associations.json');queries=read(DATA/'query_plan.json');literature=read(DATA/'literature.json')
    with output_lock(a.output):
        ctx=prepare_context(config,a.output,variables,a.resume)
        # These cached associations describe this particular experiment, not new data.
        for name,expected in associations['source_inputs'].items():
            if sha(ctx.inputs[name])!=expected:raise ValueError('Demo inputs changed: '+name+'. Use the normal live pipeline for new data.')
        save(ctx.out/'demo_scope.json',{'shared_inputs':'config.json and inputs/; no second experiment-data copy',
            'historical':['Extraction associations and model selection','Query plan','prepared literature and RAG passages','source-derived facts and branches'],
            'new':['full-data model/SHAP refit','Writing','coverage-only review','independent Judging'],
            'note':'Historical checkpoint demonstration, not fresh search/download/indexing. No saved final answer or old judging verdict is an input.'})

        def extraction(state):
            science=ctx.out/'01_extraction/science';science.mkdir(parents=True,exist_ok=True)
            analysis=(PROJECT/cfg['shap_pipeline_root']).resolve()
            command=[cfg.get('scientific_python') or sys.executable,'-B','-X','utf8',str(analysis/'shap_analysis/pipeline.py'),
                '--mode','refit','--data',str(ctx.inputs['data']),'--expected-rows','192','--output',str(science),
                '--oil',str(ctx.inputs['oil']),'--refit-settings',str(ctx.inputs['refit_settings'])]
            completed=subprocess.run(command,capture_output=True,text=True,encoding='utf-8')
            (science/'worker.log').write_text(completed.stdout+'\n'+completed.stderr,'utf-8')
            if completed.returncode:raise ValueError('SHAP refit failed; inspect 01_extraction/science/worker.log')
            value={'variables':[r for r in associations['variables'] if r['id'] in variables],
                'science_summary':str(science/'summary.json'),'source_data':str(ctx.inputs['data']),
                'mode':'new full-data refit; archived association text and model selection'}
            return commit('extraction',ctx.out/'01_extraction',value,{'data':ctx.inputs['data'],'associations':DATA/'associations.json','settings':ctx.inputs['refit_settings']})

        def query(state):
            observations={r['id']:r['observation'] for r in state['extraction'].data()['variables']}
            plans={v:queries['variables'][v] for v in variables}
            for v,row in plans.items():
                if row['task']['observation']!=observations[v] or row['task']['background']!=ctx.study['background']:raise ValueError('Archived query does not match the experiment: '+v)
            return commit('query',ctx.out/'02_query',{'variables':plans,'mode':'archived V4 query planning'},
                {'extraction':state['extraction'].payload,'query_plan':DATA/'query_plan.json'})

        def mining(state):
            corpus=read(ctx.inputs['corpus']);asset_root=(PROJECT/literature['assets_root']).resolve()
            value={'corpus_mode':'historical prepared corpus; no new search or download',
                'file_count':corpus['file_count'],'libraries':corpus['libraries'],'papers':corpus['papers'],
                'queries':[{'variable':v,'query':row['primary_refined_query']} for v,row in state['query'].data()['variables'].items()],
                'indexing_required':False,'source_manifest':str(ctx.inputs['corpus']),
                'assets_root':str(asset_root),'doi_list':str(asset_root/literature['doi_list']),
                'doi_count':literature['doi_count'],'graph_viewer':str(asset_root/literature['graph_viewer']),
                'historical_graph_documents':literature['historical_graph_documents']}
            return commit('mining',ctx.out/'03_mining',value,{'query':state['query'].payload,'corpus':ctx.inputs['corpus'],'literature':DATA/'literature.json'})

        def searching(state):
            bundles={}
            for v in variables:
                prior=read(DATA/'rag'/f'{v}.json');task=state['query'].data()['variables'][v]['task']
                if any(prior['task'][k]!=task[k] for k in ['id','background','observation']):raise ValueError('Archived RAG task mismatch: '+v)
                # Source windows are exactly the passages admitted in the historical Writing preparation.
                # Historical research enrichment of task details is retained; no new search is claimed.
                prior['card']=ctx.card;path=ctx.out/'04_searching'/v/'input.snapshot.json';save(path,prior);bundles[v]=str(path)
            return commit('searching',ctx.out/'04_searching',{'bundles':bundles,'mode':'frozen source windows including archived supplementary research'},
                {'query':state['query'].payload,'mining':state['mining'].payload,'card':ctx.inputs['card'],**{v:DATA/'rag'/f'{v}.json' for v in variables}})

        def writing(state):
            def execute(v,path):
                prior=read(path);prepared=read(DATA/'writing'/f'{v}.json');bundle=writing_bundle(prior,prepared,ctx.card);plan=prepared['branches']
                from components.writing.supplement_v4 import validate_plan
                validate_plan(plan,bundle['facts'],bundle['registered_premises']['hypothesis_leads'])
                folder=ctx.out/'05_writing'/v
                save(folder/'input.snapshot.json',bundle);save(folder/'mechanisms.json',plan);save(folder/'settings.snapshot.json',ctx.writing_settings)
                model=runner.Model(folder/'model_cache',ctx.writing_settings,ctx.env)
                try:return workflow.write_and_check(ctx,v,bundle,plan,model)
                finally:save(folder/'usage.latest.json',model.usage)
            errors=[]
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures={pool.submit(execute,v,path):v for v,path in state['searching'].data()['bundles'].items()}
                for future in as_completed(futures):
                    try:future.result()
                    except Exception as exc:errors.append({'variable':futures[future],'type':type(exc).__name__,'reason':str(exc)[:500]})
            if errors:save(ctx.out/'writing_failures.json',errors);raise ValueError('Writing failed; completed peer drafts retained.')
            return commit('writing',ctx.out/'05_writing',{'outputs':{v:str(ctx.out/'05_writing'/v) for v in variables},'mechanisms':{v:str(ctx.out/'05_writing'/v/'mechanisms.json') for v in variables}},
                {'searching':state['searching'].payload,'settings':ctx.inputs['writing_settings'],**{v:DATA/'writing'/f'{v}.json' for v in variables}})


        graph=StateGraph(State)
        nodes=[('extraction',extraction),('query',query),('mining',mining),('searching',searching)]
        if not a.prepare_only:nodes += [('writing',writing),('judging',lambda s:judging.run(ctx,s['writing']))]
        def node(name,fn):
            def call(state):
                print('START '+name,flush=True);value=fn(state)
                if name=='writing':publish_explanations(ctx.out,variables,a.open_result)
                save(ctx.out/'last_completed.json',{'stage':name})
                print('DONE '+name,flush=True);return {name:value}
            return call
        for name,fn in nodes:graph.add_node(name,node(name,fn))
        graph.set_entry_point(nodes[0][0])
        for (left,_),(right,_) in zip(nodes,nodes[1:]):graph.add_edge(left,right)
        graph.add_edge(nodes[-1][0],END)
        try:state=graph.compile().invoke({})
        except Exception as exc:
            save(ctx.out/'demo_status.json',{'completed':False,'last_completed':read(ctx.out/'last_completed.json') if (ctx.out/'last_completed.json').exists() else None,
                'error_type':type(exc).__name__,'reason':str(exc)[:1000],
                'explanations_available':(ctx.out/'final_explanations.md').exists(),
                'independent_assessments_complete':False})
            if (ctx.out/'final_explanations.md').exists():print('Explanations retained at '+str(ctx.out/'explanations.html')+'; independent assessment is incomplete.',flush=True)
            raise
        from dataclasses import asdict
        save(ctx.out/'pipeline_result.json',{k:asdict(v) for k,v in state.items()})
        audit=verify_tree(ctx.out);save(ctx.out/'artifact_audit.json',audit)
        if not audit['passed']:raise ValueError('Run artifact integrity failed; inspect artifact_audit.json')
        save(ctx.out/'demo_status.json',{'completed':True,'independent_assessments_complete':not a.prepare_only,'preparation_only':a.prepare_only})
        print('OUTPUT '+str(ctx.out),flush=True)
        print('Historical checkpoints reused; current Writing/Judging called.' if not a.prepare_only else 'Preparation complete; no model calls.',flush=True)
        return 0

if __name__=='__main__':raise SystemExit(main())
