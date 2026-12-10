from pathlib import Path
from common.artifacts import save,commit,read,digest

def prepare_libraries(ctx,corpus,folder):
    """Parse/index acquired full texts, or resolve the declared prepared indexes."""
    from components.searching.runner import snapshot
    folder=Path(folder);papers=corpus['papers']
    if corpus['indexing_required']:
        from components.searching.indexing import isolated_library,import_papers
        # Server logs and mutable storage must not change committed agent files.
        runtime=ctx.out/'runtime'/'searching_index_A'
        library=isolated_library(runtime,ctx)
        a_papers=[p for p in papers if p['library']=='A']
        library['papers_dir']=str(Path(a_papers[0]['source_path']).parent)
        a_snapshot=import_papers(library,a_papers,folder/'index_A'/'import',
                                 ctx.config['literature'].get('index_timeout_seconds',1200))
        b=corpus['libraries']['B'];b_snapshot=snapshot(b)
        if not b_snapshot or any(p['status']!='processed' for p in b_snapshot):
            raise ValueError('Prepared physical-crossing library B is incomplete')
        if {Path(p['file_path']).name for p in b_snapshot}!={p['name'] for p in papers if p['library']=='B'}:
            raise ValueError('Physical-crossing B identity changed')
        result={**corpus,'libraries':{'A':library,'B':b},'snapshots':{'A':a_snapshot,'B':b_snapshot},
                'new_index_constructed':True,'index_prepared_by':'searching'}
    else:
        libraries=corpus['libraries'];snaps={k:snapshot(lib) for k,lib in libraries.items()}
        for k,rows in snaps.items():
            if not rows or any(r['status']!='processed' for r in rows):raise ValueError(f'Library {k} incomplete')
            if {Path(x['file_path']).name for x in rows}!={p['name'] for p in papers if p['library']==k}:
                raise ValueError(f'Indexed corpus identity changed in library {k}')
        result={**corpus,'snapshots':snaps,'new_index_constructed':False,'index_prepared_by':'searching'}
    save(folder/'library_manifest.json',result)
    return result

def validate_frame(folder,frame):
    path=Path(folder)/'manifest.json'
    if path.exists():
        previous=read(path)
        fields=['task','libraries','snapshots','settings','query_plan_digest']
        if any(previous.get(k)!=frame.get(k) for k in fields):
            raise ValueError('Searching task/query/library/settings changed. Use a fresh stage directory; refusing to overwrite a different RAG draft: '+str(folder))

def run(ctx,queries,corpus):
    from components.searching.engine import Engine
    from components.writing.sources import source_bundle
    plans=queries.data()['variables'];fulltexts=corpus.data();folder=ctx.out/'04_searching';bundles={}
    library=prepare_libraries(ctx,fulltexts,folder)
    for v,plan in plans.items():
        sub=folder/v;sub.mkdir(parents=True,exist_ok=True)
        # All task/query/library parameters come from THIS run's upstream results.
        frame={'task':plan['task'],'libraries':library['libraries'],'snapshots':library['snapshots'],
               'settings':ctx.retrieval_settings,'query_plan_digest':digest(plan['plan']),
               'upstream_queries':queries.sha256,'upstream_corpus':corpus.sha256}
        validate_frame(sub,frame);save(sub/'manifest.json',frame)
        engine=Engine(sub,ctx.env,ctx.retrieval_settings,library['libraries'],library['snapshots'])
        try:engine.execute(plan['task'],sub,prepared_plan=plan['plan'])
        finally:save(sub/'usage.json',engine.usage)
        bundle=source_bundle(sub,ctx.card);save(sub/'input.snapshot.json',bundle)
        bundles[v]=str(sub/'input.snapshot.json')
    return commit('searching',folder,{'bundles':bundles,'library_manifest':str(folder/'library_manifest.json')},
                  {'queries':queries.payload,'corpus':corpus.payload,'card':ctx.inputs['card']})
