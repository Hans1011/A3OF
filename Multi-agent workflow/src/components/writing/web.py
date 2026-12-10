"""Read bounded public HTML/PDF sources and retain explicit failure reasons."""
import io
import json
import ipaddress
import re
import socket
import time
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit, urlunsplit, unquote, quote

import httpx
from pypdf import PdfReader

from .common import digest, load, save
from .serpapi_ai_mode import SerpApiAIMode


def canonical(url):
    part = urlsplit(url)
    return urlunsplit((part.scheme.lower(), part.netloc.lower(), part.path.rstrip('/'), part.query, ''))


def public_url(url):
    p = urlsplit(url)
    if p.scheme not in ('http', 'https') or not p.hostname or p.username or p.password or p.port not in (None, 80, 443):
        raise ValueError('URL must be public HTTP(S), with no credentials or custom port.')
    try:
        addresses = socket.getaddrinfo(p.hostname, p.port or (443 if p.scheme == 'https' else 80))
    except OSError:
        raise ValueError('DNS resolution failed for source hostname.') from None
    if not addresses or any(not ipaddress.ip_address(a[4][0]).is_global for a in addresses):
        raise ValueError('Source hostname resolves to a non-public address.')


class TextReader(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.skip = 0
        self.title = False
        self.titles, self.parts = [], []

    def handle_starttag(self, tag, attrs):
        if tag in ('script', 'style', 'nav', 'footer', 'form'):
            self.skip += 1
        if tag == 'title':
            self.title = True
        if tag in ('p', 'br', 'div', 'tr', 'h1', 'h2', 'h3', 'li'):
            self.parts.append('\n')

    def handle_endtag(self, tag):
        if tag in ('script', 'style', 'nav', 'footer', 'form'):
            self.skip = max(0, self.skip - 1)
        if tag == 'title':
            self.title = False

    def handle_data(self, text):
        if self.title:
            self.titles.append(text)
        if not self.skip:
            self.parts.append(text)


def decode_source(body, content_type, url):
    if body.startswith(b'%PDF') or 'application/pdf' in content_type:
        reader = PdfReader(io.BytesIO(body))
        pieces = []
        for index, page in enumerate(reader.pages[:80], 1):
            pieces.append(f'\n[PDF page {index}]\n' + (page.extract_text() or ''))
        text = ''.join(pieces)
        if len(text.strip()) < 100:
            raise ValueError('PDF has no readable text; OCR is required, not performed here.')
        title = str((reader.metadata or {}).get('/Title') or url)
        scope = 'pdf_text_only_no_image_interpretation'
        truncated = len(reader.pages) > 80
    elif 'html' in content_type or body.lstrip().lower().startswith((b'<!doctype html', b'<html')):
        charset = re.search(r'charset=["\']?([\w-]+)', content_type, re.I)
        encoding = charset[1] if charset else 'utf-8'
        parser = TextReader()
        parser.feed(body.decode(encoding, errors='replace'))
        title = ''.join(parser.titles).strip() or url
        text = re.sub(r'[ \t]+', ' ', ''.join(parser.parts))
        text = re.sub(r'\n\s*\n+', '\n\n', text).strip()
        if len(text) < 250 or any(s in title.lower() for s in ('access denied', 'just a moment', 'captcha', 'robot check')):
            raise ValueError('Blocked/empty HTML page; no usable source text.')
        scope, truncated = 'html_text_not_verified_fulltext', False
    else:
        raise ValueError('Unsupported content type: expected HTML or PDF.')
    return {'url': url, 'title': title[:500], 'content': text[:180000],
            'scope': scope, 'truncated': truncated or len(text) > 180000}


def fetch(url, client):
    for _ in range(6):
        public_url(url)
        for attempt in range(2):
            with client.stream('GET', url) as response:
                if response.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                    time.sleep(1)
                    continue
                if response.is_redirect:
                    url = urljoin(url, response.headers['location'])
                    break
                response.raise_for_status()
                body = bytearray()
                for part in response.iter_bytes():
                    body.extend(part)
                    if len(body) > 15_000_000:
                        raise ValueError('Source exceeds 15 MB reading limit.')
                return decode_source(bytes(body), response.headers.get('content-type', ''), url)
        else:
            raise ValueError('Temporary source failure after bounded retry.')
    raise ValueError('Source redirect limit exceeded.')


def windows(page):
    return [{'id': 'W' + digest([page['url'], start, page['content'][start:start + 1800]])[:18],
             'text': page['content'][start:start + 1800], 'url': page['url'],
             'title': page['title'], 'scope': page['scope'], 'offset': start,
             'truncated': page.get('truncated', False)}
            for start in range(0, len(page['content']), 1550)]


def registry_fallback(url, client):
    """Read structured properties for an already-discovered public registry record.
    The URL provides the name/CID. No material-specific values are supplied.
    """
    p=urlsplit(url)
    if p.hostname!='pubchem.ncbi.nlm.nih.gov' or '/compound/' not in p.path:
        raise ValueError('No supported public registry record')
    identity=unquote(p.path.split('/compound/',1)[1]).strip('/')
    namespace='cid' if identity.isdigit() else 'name'
    endpoint='https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/'+namespace+'/'+quote(identity,safe='')+'/property/IUPACName,MolecularFormula,ConnectivitySMILES/JSON'
    public_url(endpoint)
    response=client.get(endpoint);response.raise_for_status();data=response.json()
    records=data.get('PropertyTable',{}).get('Properties',[])
    if not records:raise ValueError('Registry returned no identity records')
    return {'url':str(response.url),'requested_url':url,'title':'PubChem structured reference properties: '+identity,
            'content':json.dumps(data,ensure_ascii=False,indent=2),
            'scope':'registry_api_reference_identity_not_product_batch_validation','truncated':False}


def abstract_fallback(url, client):
    """Retrieve a clearly labelled public abstract, never imply full-text access."""
    pmid = re.search(r'pubmed\.ncbi\.nlm\.nih\.gov/(\d+)', url)
    doi = re.search(r'10\.\d{4,9}/[^?#]+', url)
    if pmid:
        query = f'EXT_ID:{pmid[1]} AND SRC:MED'
    elif doi:
        query = 'DOI:' + doi[0].removesuffix('/pdf').rstrip('/')
    else:
        raise ValueError('No DOI or PubMed identifier for public-abstract fallback.')
    endpoint = 'https://www.ebi.ac.uk/europepmc/webservices/rest/search'
    public_url(endpoint)
    response = client.get(endpoint, params={'query': query, 'format': 'json', 'resultType': 'core', 'pageSize': 2})
    response.raise_for_status()
    rows = response.json().get('resultList', {}).get('result', [])
    for row in rows:
        matches = (pmid and str(row.get('id')) == pmid[1] and row.get('source') == 'MED') or (
            doi and str(row.get('doi', '')).casefold() == doi[0].removesuffix('/pdf').rstrip('/').casefold())
        if matches and row.get('abstractText'):
            parser = TextReader()
            parser.feed(row['abstractText'])
            return {'url': str(response.url), 'requested_url': url, 'title': row['title'],
                    'content': ''.join(parser.parts), 'scope': 'Europe_PMC_abstract_only_not_fulltext',
                    'doi': row.get('doi'), 'truncated': False}
    raise ValueError('No matching public abstract found.')


def ranked(rows, question, field='text'):
    terms = set(re.findall(r'[a-z][a-z0-9-]{2,}', question.lower()))
    return sorted(rows, key=lambda row: -sum(t in str(row.get(field, '')).lower() for t in terms))


class Web:
    def __init__(self, root, settings, env, usage):
        self.root = root
        if settings.get('search_backend') != 'serpapi_ai_mode':
            raise ValueError('This configuration requires search_backend=serpapi_ai_mode; no automatic provider fallback.')
        self.searcher = SerpApiAIMode(root / 'search', settings, env, usage)

    def search(self, query):
        return self.searcher(query)

    def reference_identity(self, name):
        """Query a reference registry using an explicit input material name.

        A successful name match supplies a reference entity, not product-batch
        equivalence. No material-specific identifiers or property values are coded.
        """
        path=self.root/'identities'/(digest(['pubchem-name-reference-v1',name])[:24]+'.json')
        if path.exists() and load(path).get('status')=='ok':return load(path)
        url='https://pubchem.ncbi.nlm.nih.gov/compound/'+quote(name,safe='')
        try:
            with httpx.Client(timeout=httpx.Timeout(30,connect=15),trust_env=False) as client:
                page=registry_fallback(url,client)
                properties=json.loads(page['content']).get('PropertyTable',{}).get('Properties',[])
                descriptions=[]
                for row in properties[:3]:
                    endpoint='https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/'+str(row['CID'])+'/JSON'
                    try:
                        response=client.get(endpoint,params={'heading':'Record Description'})
                        descriptions.append({'url':str(response.url),'status':response.status_code,
                            'data':response.json() if response.status_code==200 else None})
                    except (httpx.HTTPError,ValueError) as exc:
                        descriptions.append({'status':'unavailable','reason':type(exc).__name__})
                page['content']+='\n\nREFERENCE DESCRIPTIONS (not product-batch validation):\n'+json.dumps(descriptions,ensure_ascii=False,indent=2)[:30000]
                result={'status':'ok','requested_material_name':name,'page':page,'windows':windows(page),
                    'scope':'reference_entity_candidate_not_product_identity_proof'}
        except httpx.HTTPStatusError as exc:
            result={'status':'error','requested_material_name':name,'reason':'Registry HTTP '+str(exc.response.status_code)}
        except (httpx.HTTPError,ValueError,OSError) as exc:
            result={'status':'error','requested_material_name':name,'reason':type(exc).__name__}
        save(path,result)
        return result

    def read(self, url):
        path = self.root / 'pages' / (digest(['reader-v1', url])[:24] + '.json')
        if path.exists() and load(path).get('status') == 'ok':
            return load(path)
        try:
            with httpx.Client(timeout=httpx.Timeout(30, connect=15), trust_env=False,
                              headers={'User-Agent': 'Mozilla/5.0 (compatible; ResearchEvidenceReader/2.0)'}) as client:
                try:
                    page = fetch(url, client)
                except (ValueError, httpx.HTTPError) as original:
                    if urlsplit(url).hostname=='pubchem.ncbi.nlm.nih.gov' and '/compound/' in urlsplit(url).path:
                        try:page=registry_fallback(url,client)
                        except (ValueError,httpx.HTTPError):raise original
                    else:
                        if not re.search(r'pubmed\.ncbi\.nlm\.nih\.gov/\d+|10\.\d{4,9}/', url):
                            raise
                        try:page = abstract_fallback(url, client)
                        except (ValueError, httpx.HTTPError):raise original
            result = {'status': 'ok', 'page': page, 'windows': windows(page)}
        except httpx.HTTPStatusError as exc:
            result = {'status': 'error', 'reason': f'Source HTTP {exc.response.status_code}; try another public source.'}
        except (ValueError, httpx.HTTPError, OSError) as exc:
            # Only controlled ValueError messages are exposed; never persist request headers.
            reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            result = {'status': 'error', 'reason': reason[:250]}
        except Exception as exc:
            result = {'status': 'error', 'reason': f'PDF/HTML parser failure: {type(exc).__name__}'}
        save(path, result)
        return result
