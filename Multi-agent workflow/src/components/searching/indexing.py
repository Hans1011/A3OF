"""Create a run-specific LightRAG workspace; leave the historical libraries intact."""
from pathlib import Path
import os,subprocess,time,socket,shutil
import httpx
from common.artifacts import save,read,digest

def isolated_library(folder,ctx):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    identity='a3of_'+digest(str(folder.resolve()))[:12]
    cfg=ctx.config['literature'];marker=folder/'server.json'
    if marker.exists():
        lib=read(marker)
        try:
            r=httpx.get(lib['api_url']+'/health',timeout=3,trust_env=False)
            if r.status_code==200 and r.json().get('configuration',{}).get('workspace')==identity:return lib
        except httpx.RequestError:pass
    port=None
    for candidate in range(cfg.get('index_port',9631),cfg.get('index_port',9631)+30):
        with socket.socket() as sock:
            try:sock.bind(('127.0.0.1',candidate));port=candidate;break
            except OSError:continue
    if port is None:raise RuntimeError('No free configured LightRAG port')
    server=Path(cfg['lightrag_server']);cwd=Path(cfg['lightrag_root'])
    inputs=folder/'inputs';storage=folder/'storage'
    inputs.mkdir(exist_ok=True);storage.mkdir(exist_ok=True)
    env=dict(os.environ);env.update({k:str(v) for k,v in ctx.env.items() if v is not None})
    env.update(PYTHONUTF8='1',WORKSPACE=identity,INPUT_DIR=str(inputs.resolve()),WORKING_DIR=str(storage.resolve()),
               LLM_MODEL=cfg.get('indexing_model','qwen3.8-flash'))
    command=[str(server),'--host','127.0.0.1','--port',str(port),'--workspace',identity,
             '--input-dir',str(inputs.resolve()),'--working-dir',str(storage.resolve())]
    with (folder/'server.out.log').open('ab') as stdout,(folder/'server.err.log').open('ab') as stderr:
        process=subprocess.Popen(command,cwd=cwd,env=env,stdout=stdout,stderr=stderr,
                                 creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    lib={'api_url':f'http://127.0.0.1:{port}','workspace':identity,'input_dir':str(inputs.resolve()),'pid':process.pid}
    save(marker,lib)
    for _ in range(60):
        if process.poll() is not None:raise RuntimeError('Isolated LightRAG server exited; inspect server logs.')
        try:
            r=httpx.get(lib['api_url']+'/health',timeout=2,trust_env=False)
            if r.status_code==200 and r.json().get('configuration',{}).get('workspace')==identity:return lib
        except httpx.RequestError:pass
        time.sleep(1)
    raise RuntimeError('Isolated LightRAG startup timed out; PID and logs retained.')

def import_papers(library,papers,folder,timeout=1200):
    from components.searching.runner import snapshot
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    headers={'LIGHTRAG-WORKSPACE':library['workspace']}
    with httpx.Client(base_url=library['api_url'],headers=headers,timeout=180,trust_env=False) as client:
        current={Path(r['file_path']).name:r for r in snapshot(library)}
        for i,p in enumerate(papers,1):
            path=Path(p['source_path']);existing=current.get(path.name)
            print(f'Indexing {i}/{len(papers)}: {path.name}',flush=True)
            if p.get('mineru_cache_source'):
                src=Path(p['mineru_cache_source'])
                dest=Path(library['input_dir'])/library['workspace']/'__parsed__'/(path.name+'.mineru_raw')
                if not dest.exists():shutil.copytree(src,dest)
                save(folder/(path.stem+'.parser_cache.json'),{'copied_from':str(src),'copied_to':str(dest),
                    'source_pdf_sha256':p['sha256'],'validation':'MinerU native source-hash/options/bundle validation on import'})
            if not existing:
                with path.open('rb') as handle:r=client.post('/documents/upload',files={'file':(path.name,handle,'application/pdf')})
                if r.is_error:raise RuntimeError('PDF upload HTTP '+str(r.status_code))
                save(folder/(path.stem+'.upload.json'),r.json())
            elif existing['status']=='failed':
                r=client.post('/documents/reprocess_failed')
                if r.is_error:raise RuntimeError('Failed-document retry HTTP '+str(r.status_code))
            deadline=time.monotonic()+timeout
            while True:
                rows=snapshot(library);row=next((x for x in rows if Path(x['file_path']).name==path.name),None)
                save(folder/'latest_status.json',rows)
                if row and row['status']=='processed':break
                if row and row['status']=='failed':raise RuntimeError('LightRAG parsing/indexing failed for '+path.name)
                if time.monotonic()>deadline:raise RuntimeError('LightRAG indexing timed out; original uploaded document retained.')
                time.sleep(3)
    result=snapshot(library);save(folder/'completed_snapshot.json',result);return result
