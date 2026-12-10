"""Download one identifier using the configured ScanSci installation."""
from pathlib import Path
import argparse,json,re,os,sys

def public_locations(doi,paper,output):
    """Resolve publisher/repository PDF locations using the historical OA fallback."""
    import requests
    from scansci_pdf.pdf_utils import download_pdf
    urls=[]
    for key in ['pdf_url','open_access_pdf','full_text_url']:
        value=paper.get(key)
        if isinstance(value,str) and value.startswith('https://'):urls.append(value)
    with requests.Session() as client:
        client.trust_env=False
        for api in ['https://api.openalex.org/works/https://doi.org/'+doi,'https://api.crossref.org/works/'+doi]:
            try:
                r=client.get(api,timeout=25)
                if r.status_code!=200:continue
                meta=r.json();(output/('openalex.json' if 'openalex' in api else 'crossref.json')).write_text(json.dumps(meta,ensure_ascii=False),encoding='utf-8')
                if 'openalex' in api:
                    for loc in [meta.get('best_oa_location'),meta.get('primary_location')]+meta.get('locations',[]):
                        if loc and loc.get('is_oa') and loc.get('pdf_url'):urls.append(loc['pdf_url'])
                else:
                    urls.extend(x['URL'] for x in meta.get('message',{}).get('link',[]) if x.get('content-type')=='application/pdf')
            except (requests.RequestException,ValueError):continue
    if doi.startswith('10.3390/'):
        from scansci_pdf.pipeline import _mdpi_variants
        urls=list(_mdpi_variants(doi))+urls
    attempts=[]
    for i,url in enumerate(dict.fromkeys(urls)):
        if i>=6:break
        cfg={'connect_timeout':10,'read_timeout':20,'download_deadline_seconds':35,'min_pdf_size_bytes':10000}
        result=download_pdf(url,output/'files'/f'public_{i}.pdf',cfg,'publisher_or_OA_location',require_pdf_like_url=False)
        attempts.append({'url':url,'downloaded':bool(result)})
        (output/'public_location_attempts.json').write_text(json.dumps(attempts,ensure_ascii=False,indent=2),encoding='utf-8')
        if result:return {**result,'success':True,'url':url}
    return None

def download(paper,output):
    from scansci_pdf.sources import download as fetch
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    doi=paper.get('doi','')
    if not doi:return {'status':'unresolved_identifier','reason':'No DOI supplied; retained in candidate manifest.'}
    result=fetch(doi,output/'files',scihub_enabled=False,use_tor=False,use_vpnsci=False,
                 bibtex=False,rename=False,_institutional=False,strategy='legal_only')
    (output/'provider_result.json').write_text(json.dumps(result,ensure_ascii=False,default=str),encoding='utf-8')
    if not result.get('success') or not result.get('file'):
        result=public_locations(doi,paper,output)
        if not result:return {'status':'unavailable'}
    path=Path(result['file'])
    if not path.is_file() or not path.read_bytes().startswith(b'%PDF-'):return {'status':'invalid_pdf'}
    import fitz
    with fitz.open(path) as reader:text=' '.join(reader[i].get_text() for i in range(min(2,len(reader))))
    norm=lambda s:re.sub(r'[^a-z0-9]+','',s.lower())
    basis='doi_in_first_two_pages' if norm(doi) in norm(text) else None
    title=norm(paper.get('title',''))
    if not basis and len(title)>25 and title in norm(text):basis='title_in_first_two_pages'
    if not basis:return {'status':'identity_unverified','file':str(path)}
    return {'status':'downloaded_verified','file':str(path.resolve()),'identity_basis':basis,'doi':doi}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--paper',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    folder=Path(a.output);folder.mkdir(parents=True,exist_ok=True)
    try:result=download(json.loads(Path(a.paper).read_text(encoding='utf-8')),folder)
    except Exception as exc:
        result={'status':'download_error','error_type':type(exc).__name__}
        if isinstance(exc,ModuleNotFoundError):result['missing_module']=exc.name
    (folder/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))
    # ScanSci may waive source threads after a race completes. This isolated
    # worker has already closed its result files; do not wait for waived threads.
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
