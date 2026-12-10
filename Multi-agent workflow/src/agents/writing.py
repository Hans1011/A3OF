"""Writing V4: Searching evidence -> autonomous research and synthesis -> explanation and coverage assessment."""
from common.artifacts import read,save,commit,digest

def run_variable(ctx,v,path):
    from components.writing import runner,workflow
    folder=ctx.out/'05_writing'/v
    prior=read(path)
    if (folder/'searching_input.snapshot.json').exists() and digest(read(folder/'searching_input.snapshot.json'))!=digest(prior):
        raise ValueError('Writing input changed; use a new output directory')
    save(folder/'searching_input.snapshot.json',prior)
    save(folder/'settings.snapshot.json',ctx.writing_settings)
    model=runner.Model(folder/'model_cache',ctx.writing_settings,ctx.env)
    try:
        bundle,plan=workflow.inventory(ctx,v,prior,model)
        save(folder/'input.snapshot.json',bundle)
        save(folder/'mechanisms.json',plan)
        result=workflow.write_and_check(ctx,v,bundle,plan,model)
        return {'folder':str(folder),'mechanisms':str(folder/'mechanisms.json'),
                'coverage_passed':result['coverage_passed'],'protocol':'v4_model_controlled_research_readonly_review'}
    finally:
        save(folder/'usage.latest.json',model.usage)

def run(ctx,searching):
    from concurrent.futures import ThreadPoolExecutor,as_completed
    from common.audit_log import emit,exception
    folder=ctx.out/'05_writing';bundles=searching.data()['bundles'];results={};errors=[]
    workers=int(ctx.config.get('writing_concurrency',2))
    if not 1<=workers<=2:raise ValueError('Writing concurrency must be1or2')
    save(folder/'schedule.json',{'maximum_parallel_variables':workers,'variables':list(bundles)})
    def execute(v,path):
        emit(ctx.out,'writing.'+v,'start',{'bundle':path},ctx.env)
        try:
            result=run_variable(ctx,v,path)
            emit(ctx.out,'writing.'+v,'completed',result,ctx.env)
            return result
        except BaseException as exc:
            exception(ctx.out,'writing.'+v,exc,ctx.env,{'bundle':path});raise
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending={pool.submit(execute,v,path):v for v,path in bundles.items()}
        for future in as_completed(pending):
            v=pending[future]
            try:results[v]=future.result()
            except Exception as exc:errors.append({'variable':v,'exception_type':type(exc).__name__})
    if errors:
        save(folder/'failed_variables.json',errors)
        raise ValueError('Writing failed for '+','.join(e['variable'] for e in errors)+'; all other completed drafts remain saved')
    outputs={v:results[v]['folder'] for v in bundles};mechanisms={v:results[v]['mechanisms'] for v in bundles}
    return commit('writing',folder,{'outputs':outputs,'mechanisms':mechanisms},{'searching':searching.payload,'settings':ctx.inputs['writing_settings']})
