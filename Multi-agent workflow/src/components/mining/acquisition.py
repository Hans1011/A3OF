from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess,re,shutil,collections
from common.artifacts import read,save,sha,digest

def normalize_doi(value):
    return re.sub(r'^https?://(?:dx\.)?doi\.org/','',str(value or '').strip().lower()).removeprefix('doi:').strip().rstrip('.,;')

def deduplicate(responses):
    result={}
    for variable,raw in responses:
        for rank,paper in enumerate(raw['results'],1):
            doi=normalize_doi(paper.get('doi'));title=str(paper.get('title') or '').strip()
            key='doi:'+doi if doi else 'title:'+re.sub(r'[^a-z0-9]+',' ',title.lower()).strip()
            if key=='title:':key='unidentified:'+digest([variable,rank,paper])
            if key not in result:result[key]={**paper,'doi':doi,'title':title,'record_id':digest(key)[:20],'found_by':[]}
            result[key]['found_by'].append({'variable':variable,'rank':rank})
    return list(result.values())

def acquire(candidates,source_papers,folder,config):
    folder=Path(folder);pdfs=folder/'papers';pdfs.mkdir(parents=True,exist_ok=True)
    limit=config.get('acquisition_limit');selected=candidates if limit is None else candidates[:int(limit)]
    def worker(paper):
        dest=folder/'downloads'/paper['record_id'];dest.mkdir(parents=True,exist_ok=True)
        save(dest/'candidate.json',paper)
        existing=dest/'acquisition.json'
        if existing.exists():
            row=read(existing)
            if row.get('source_path') and Path(row['source_path']).is_file() and sha(row['source_path'])==row.get('sha256'):return row
        token=re.sub(r'[^a-z0-9]+','_',paper['doi']).strip('_')
        matches=[p for p in source_papers if token and token in re.sub(r'[^a-z0-9]+','_',p['name'].lower())]
        if len(matches)>1 and len({p['sha256'] for p in matches})>1:
            # Multiple editions are retained for review, never chosen by a fuzzy score.
            row={**paper,'acquisition_status':'ambiguous_local_match'};save(existing,row);return row
        result={}
        if matches:
            src=Path(matches[0]['source_path'])
            if not src.is_file() or sha(src)!=matches[0]['sha256']:raise ValueError('Prepared source PDF changed: '+str(src))
            result={'status':'reused_verified_pdf','file':str(src),'identity_basis':'exact DOI filename and frozen PDF hash'}
        elif config.get('download_new',True):
            command=[config['download_python'],'-B','-X','utf8',str(Path(__file__).with_name('download_worker.py')),
                     '--paper',str(dest/'candidate.json'),'--output',str(dest)]
            try:
                with (dest/'worker.log').open('w',encoding='utf-8') as log:
                    completed=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=config.get('download_timeout_seconds',180))
                result=read(dest/'result.json') if (dest/'result.json').exists() else {'status':'download_error','exit_code':completed.returncode}
            except subprocess.TimeoutExpired:result={'status':'download_timeout'}
        else:result={'status':'not_downloaded'}
        row={**paper,'acquisition_status':result['status'],'identity_basis':result.get('identity_basis')}
        if result['status'] in {'reused_verified_pdf','downloaded_verified'}:
            src=Path(result['file']);target=pdfs/(paper['record_id']+'.pdf')
            if not target.exists():shutil.copy2(src,target)
            row.update(source_path=str(target.resolve()),name=target.name,sha256=sha(target),original_source=str(src))
            if matches:
                for cache_root in config.get('parser_cache_roots',[]):
                    cached=Path(cache_root)/(src.name+'.mineru_raw')
                    if cached.is_dir() and (cached/'_manifest.json').is_file():
                        row['mineru_cache_source']=str(cached.resolve());break
        save(existing,row);return row
    with ThreadPoolExecutor(max_workers=config.get('download_workers',4)) as pool:rows=list(pool.map(worker,selected))
    for paper in candidates[len(selected):]:rows.append({**paper,'acquisition_status':'outside_configured_acquisition_limit'})
    save(folder/'acquisition.json',rows)
    save(folder/'acquisition_summary.json',dict(collections.Counter(r['acquisition_status'] for r in rows)))
    return rows
