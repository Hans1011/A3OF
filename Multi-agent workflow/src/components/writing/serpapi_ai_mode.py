"""Fetch Google AI Mode via SerpApi; only source references become reading candidates."""
import os
import re
import time
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from dotenv import dotenv_values

from .common import digest, load, save


ENDPOINT = 'https://serpapi.com/search.json'


def public_link(value):
    if not isinstance(value, str):
        return False
    try:
        url = urlsplit(value)
        return bool(url.scheme in ('http', 'https') and url.hostname and not url.username
                    and not url.password and url.port in (None, 80, 443))
    except ValueError:
        return False


def sanitized(value, key):
    """Redact echoed request credentials before any provider data is persisted."""
    if isinstance(value, dict):
        return {k: sanitized(v, key) for k, v in value.items()
                if k.lower() not in ('api_key', 'serpapi_api_key', 'authorization')}
    if isinstance(value, list):
        return [sanitized(v, key) for v in value]
    if isinstance(value, str):
        return value.replace(key, '[REDACTED]') if key else value
    return value


def answer_markdown(data):
    if isinstance(data.get('reconstructed_markdown'), str) and data['reconstructed_markdown'].strip():
        return data['reconstructed_markdown']
    # Retain readable text for provider versions without reconstructed_markdown.
    lines = []
    def walk(rows):
        for row in rows if isinstance(rows, list) else []:
            if not isinstance(row, dict):
                continue
            if isinstance(row.get('snippet'), str):
                lines.append(row['snippet'])
            for cells in row.get('table', []) if isinstance(row.get('table'), list) else []:
                if isinstance(cells, list):
                    lines.append(' | '.join(str(c) for c in cells))
            walk(row.get('list'))
            walk(row.get('text_blocks'))
    walk(data.get('text_blocks'))
    return '\n\n'.join(lines)


def parse_response(data, topk):
    metadata = data.get('search_metadata') or {}
    if data.get('error') or metadata.get('status') == 'Error':
        return {'status': 'error', 'fatal': True, 'results': [],
                'reason': 'SerpApi: ' + str(data.get('error') or 'Search failed.')[:500]}
    rows, seen = [], set()
    references = data.get('references') or []
    for row in references if isinstance(references, list) else []:
        if not isinstance(row, dict):
            continue
        link = row.get('link')
        if public_link(link) and link not in seen:
            seen.add(link)
            rows.append({'url': link, 'title': str(row.get('title') or link)[:500],
                         'reference_index': row.get('index'),
                         'scope': 'ai_mode_reference_not_verified_source_text'})
    answer = answer_markdown(data)
    ok = metadata.get('status') == 'Success' and bool(answer.strip()) and bool(rows)
    return {'status': 'ok' if ok else 'error', 'results': rows[:topk] if ok else [],
            'reason': None if ok else 'AI Mode returned no complete answer with usable references; this does not prove an absence of literature.',
            'provider': 'serpapi', 'engine': 'google_ai_mode',
            'scope': 'search_leads_only_not_source_evidence', 'search_id': metadata.get('id'),
            'ai_mode_answer': answer, 'answer_scope': 'generated_search_synthesis_not_original_evidence',
            'text_blocks': data.get('text_blocks') or [], 'references': references,
            'subsequent_request_token': data.get('subsequent_request_token')}


class SerpApiAIMode:
    def __init__(self, root, settings, env, usage=None):
        self.root = Path(root)
        self.usage = usage if usage is not None else []
        key_file = Path(__file__).with_name('.env')
        local = dotenv_values(key_file)
        self.key = local.get('SERPAPI_API_KEY') or env.get('SERPAPI_API_KEY') or os.environ.get('SERPAPI_API_KEY')
        if not self.key or self.key.strip().lower() in ('paste_here', 'your_api_key'):
            raise ValueError('Fill SERPAPI_API_KEY in ' + str(key_file) + '; Serper and Gemini keys are not substitutes.')
        self.key = self.key.strip()
        self.topk = settings.get('google_topk', 10)
        self.timeout = settings.get('serpapi_timeout_seconds', 120)
        self.attempts = settings.get('serpapi_max_attempts', 2)
        for name, value, low, high in [('google_topk', self.topk, 1, 20),
                                     ('serpapi_timeout_seconds', self.timeout, 10, 240),
                                     ('serpapi_max_attempts', self.attempts, 1, 3)]:
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f'{name} must be an integer in {low}..{high}.')
        self.language = settings.get('serpapi_hl', 'en')
        self.country = settings.get('serpapi_gl', 'us')
        if not all(isinstance(v, str) and re.fullmatch(r'[a-z]{2}', v) for v in (self.language, self.country)):
            raise ValueError('serpapi_hl and serpapi_gl must be two-letter lowercase codes.')
        self.signature = digest(['serpapi-ai-mode-v1', self.topk, self.language, self.country,
                                 Path(__file__).read_text(encoding='utf-8')])

    def _request(self, query, cache):
        params = {'engine': 'google_ai_mode', 'q': query, 'hl': self.language,
                  'gl': self.country, 'output': 'json'}
        trace = self.root / 'requests' / cache.stem / uuid4().hex[:16]
        save(trace / 'request.json', params)
        reason = 'SerpApi request failed.'
        with httpx.Client(timeout=httpx.Timeout(self.timeout, connect=20), trust_env=False) as client:
            for attempt in range(1, self.attempts + 1):
                try:
                    response = client.get(ENDPOINT, params={**params, 'api_key': self.key})
                    status = response.status_code
                    try:
                        data = sanitized(response.json(), self.key)
                    except ValueError:
                        data = {}
                    if not isinstance(data, dict):
                        data = {}
                    if status != 200:
                        reason = f'SerpApi HTTP {status}: ' + str(data.get('error') or 'Check account access, quota and network.')[:500]
                        save(trace / f'attempt-{attempt}.json', {'http_status': status, 'reason': reason})
                        if status in (500, 502, 503, 504) and attempt < self.attempts:
                            time.sleep(min(2 ** attempt, 4))
                            continue
                        # 429 can mean exhausted credits; retain the pending action rather than spending again.
                        break
                    save(trace / f'response-{attempt}.json', data)
                    result = parse_response(data, self.topk)
                    if result.get('ai_mode_answer'):
                        (trace / 'ai-mode-answer.md').write_text(result['ai_mode_answer'], encoding='utf-8')
                    result.update(request_attempts=attempt, trace=str(trace),
                                  raw_response=str(trace / f'response-{attempt}.json'))
                    return result
                except httpx.RequestError as exc:
                    reason = 'SerpApi network failure: ' + type(exc).__name__
                    save(trace / f'attempt-{attempt}.json', {'reason': reason})
                    if attempt < self.attempts:
                        time.sleep(min(2 ** attempt, 4))
                        continue
                    break
        return {'status': 'error', 'fatal': True, 'results': [], 'reason': reason,
                'request_attempts': attempt, 'trace': str(trace)}

    def __call__(self, query):
        path = self.root / ('serpapi-ai-mode-' + digest([query, self.signature])[:24] + '.json')
        result, reused = None, False
        if path.exists():
            cached = load(path)
            if cached.get('status') == 'ok':
                result, reused = cached, True
        if result is None:
            result = self._request(query, path)
            save(path, result)
        self.usage.append({'stage': 'serpapi-ai-mode-search', 'provider': 'serpapi',
                           'engine': 'google_ai_mode', 'reused': reused, 'cache': str(path),
                           'search_id': result.get('search_id'),
                           'request_attempts': 0 if reused else result.get('request_attempts'),
                           'scope': 'request_attempts_not_a_billing_statement'})
        if result.get('fatal'):
            raise ValueError(result['reason'])
        return result
