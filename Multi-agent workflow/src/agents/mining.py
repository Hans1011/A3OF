"""Discover papers and acquire verified full texts for the searching agent."""
from pathlib import Path
import re
from common.artifacts import read,save,commit,sha

def consensus_search(query,key,size=100):
    import httpx
    with httpx.Client(timeout=100,trust_env=False) as client:
        r=client.get('https://api.consensus.app/v1/search',headers={'x-api-key':key,'Accept':'application/json'},
                     params={'query':query,'include_full_text_chunks':'true','page_size':size})
        if r.is_error:raise RuntimeError(f'Consensus HTTP {r.status_code}')
        value=r.json()
    if not isinstance(value.get('results'),list):raise ValueError('Invalid Consensus results')
    return value

def resolve_corpus(ctx):
    """Use relative English paths while accepting legacy PDF score suffixes."""
    import os
    manifest = Path(ctx.inputs['corpus'])
    source = read(manifest)
    root = Path(os.environ.get('A3OF_CORPUS_ROOT') or manifest.parent).resolve()
    for lib in source['libraries'].values():
        for key in ('papers_dir','input_dir'):
            lib[key] = str(root / lib[key])
    for paper in source['papers']:
        path = root / paper['source_path']
        if not path.exists() and 'pts_' in path.name:
            legacy = path.with_name(path.name.replace('pts_', '\u5206_'))
            if legacy.is_file():
                path = legacy
                paper['name'] = path.name
        paper['source_path'] = str(path)
    return source

def run(ctx,queries):
    if ctx.config['mining_mode']=='consensus':return discover_and_acquire(ctx,queries)
    folder=ctx.out/'03_mining';plans=queries.data()['variables'];source=resolve_corpus(ctx)
    libraries=source['libraries']
    papers=source['papers']
    for p in papers:
        path=Path(p['source_path'])
        if not path.is_file() or sha(path)!=p['sha256']:raise ValueError('Corpus source PDF changed: '+str(path))
    audit=[{'variable':v,'query':plan['primary_refined_query'],'mode':'prepared',
            'note':'Prepared indexed corpus reused; no new discovery or download.'} for v,plan in plans.items()]
    value={'libraries':libraries,'papers':papers,'queries':audit,
           'corpus_mode':ctx.config['mining_mode'],'file_count':len(papers),'indexing_required':False,
           'source_manifest':str(ctx.inputs['corpus'])}
    return commit('mining',folder,value,{'queries':queries.payload,'corpus':ctx.inputs['corpus']})


def discover_and_acquire(ctx,queries):
    from components.mining.acquisition import deduplicate,acquire
    folder=ctx.out/'03_mining';plans=queries.data()['variables'];source=resolve_corpus(ctx)
    key=ctx.env.get('CONSENSUS_API_KEY')
    if not key:raise ValueError('CONSENSUS_API_KEY required for discovery; configure a private .env')
    responses=[];audit=[]
    for variable,plan in plans.items():
        sub=folder/variable;sub.mkdir(parents=True,exist_ok=True)
        request={'query':plan['primary_refined_query'],'page_size':ctx.config['consensus_page_size'],'include_full_text_chunks':True}
        req=sub/'consensus.request.json';resp=sub/'consensus.response.json'
        if resp.exists():
            if read(req)!=request:raise ValueError('Consensus query differs from saved request')
            raw=read(resp)
        else:
            save(req,request);raw=consensus_search(request['query'],key,request['page_size']);save(resp,raw)
        responses.append((variable,raw));audit.append({'variable':variable,'query':request['query'],'returned':len(raw['results'])})
        print('Consensus '+variable+': '+str(len(raw['results']))+' records',flush=True)
    candidates=deduplicate(responses);save(folder/'candidates.json',candidates)
    settings=ctx.config['literature']
    cache_roots=[str(Path(v['input_dir'])/v['workspace']/'__parsed__') for v in source['libraries'].values()]
    acquired=acquire(candidates,source['papers'],folder,{**settings,'parser_cache_roots':cache_roots})
    verified=[{**p,'library':'A'} for p in acquired if p.get('source_path') and p['acquisition_status'] in {'reused_verified_pdf','downloaded_verified'}]
    if not verified:raise RuntimeError('No verified full texts acquired; inspect acquisition.json')
    b=source['libraries']['B']
    b_papers=[p for p in source['papers'] if p['library']=='B']
    value={'libraries':{'B':b},'papers':verified+b_papers,
           'queries':audit,'corpus_mode':'consensus','file_count':len(verified)+len(b_papers),'indexing_required':True,
           'retrieved_rows':sum(len(r['results']) for _,r in responses),'unique_candidate_count':len(candidates),
           'full_text_count_A':len(verified),'acquisition_manifest':str(folder/'acquisition.json')}
    return commit('mining',folder,value,{'queries':queries.payload,'prepared_reference_corpus':ctx.inputs['corpus']})
