"""Streaming thinking calls with complete-answer caching and provider usage tracking."""
import json
import re
import time

import httpx

from .common import digest, load, save, serialized, token_count


class ModelCallError(ValueError):
    """A sanitized provider/transport failure safe to show in the terminal."""


def safe_error_code(error):
    if not isinstance(error, dict):
        return 'unspecified'
    code = str(error.get('code') or error.get('type') or 'unspecified')
    return code if re.fullmatch(r'[A-Za-z0-9_.:-]{1,100}', code) else 'unspecified'


def thinking_call(engine, stage, system, data, limit):
    env, config = engine.env, engine.settings
    model = env.get('QUERY_LLM_MODEL') or env.get('LLM_MODEL')
    host = (env.get('QUERY_LLM_BINDING_HOST') or env['LLM_BINDING_HOST']).rstrip('/')
    key = env.get('QUERY_LLM_BINDING_API_KEY') or env['LLM_BINDING_API_KEY']
    budget = config.get('thinking_budget', 4096)
    if type(budget) is not int or not 256 <= budget <= 16384:
        raise ValueError('thinking_budget must be 256..16384.')
    payload = {'model': model, 'messages': [{'role': 'system', 'content': system},
               {'role': 'user', 'content': serialized(data)}],
               'enable_thinking': True, 'thinking_budget': budget,
               'max_tokens': limit + budget, 'stream': True,
               'stream_options': {'include_usage': True}, 'response_format': {'type': 'json_object'}}
    estimate = token_count(system + serialized(data))
    if estimate > config['max_writer_input_tokens']:
        raise ValueError(f'{stage}: input exceeds model-call budget.')
    path = engine.root / 'shared/cache' / f'{stage}-thinking-{digest([host, payload])[:20]}.json'
    save(path.with_suffix('.request.json'),{'endpoint':host+'/chat/completions','payload':payload,'request_hash':digest(payload)})
    if path.is_file():
        cached = load(path)
        engine.usage.append({'stage': stage, 'cache': str(path), 'reused': True,
                             'thinking': True, 'usage': cached.get('usage')})
        return cached['result']
    print(f'LLM {stage}: approximately {estimate} input tokens; thinking on (budget {budget}).', flush=True)
    content, reasoning_chars, usage, finish = [], 0, None, None
    try:
        with httpx.Client(timeout=httpx.Timeout(600, connect=20), trust_env=False) as client:
            for attempt in range(3):
                with client.stream('POST', host + '/chat/completions', json=payload,
                                   headers={'Authorization': 'Bearer ' + key}) as response:
                    if response.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                        save(path.with_suffix(f'.http_attempt_{attempt+1}.json'),{'status':response.status_code,'retry':True})
                        time.sleep(2 ** (attempt + 1))
                        continue  # Retry only before consuming model output.
                    if response.is_error:
                        raw=response.read().decode('utf-8',errors='replace').replace(key,'[REDACTED]')
                        raw=re.sub(r'\bsk-[A-Za-z0-9_.-]{5,}','[REDACTED_KEY]',raw)
                        save(path.with_suffix('.http_error.json'),{'status':response.status_code,'body':raw})
                        raise ModelCallError(f'{stage}: model HTTP {response.status_code}.')
                    if 'application/json' in response.headers.get('content-type','').lower():
                        raw=json.loads(response.read())
                        if raw.get('error'):raise ModelCallError(f'{stage}: provider JSON error ({safe_error_code(raw["error"])}).')
                        choices=raw.get('choices') or []
                        if not choices:raise ModelCallError(f'{stage}: JSON response has no choices.')
                        choice=choices[0];content.append(choice.get('message',{}).get('content') or '')
                        reasoning_chars+=len(choice.get('message',{}).get('reasoning_content') or '')
                        finish=choice.get('finish_reason');usage=raw.get('usage');break
                    for line in response.iter_lines():
                        if not line.startswith('data:'):
                            continue
                        value = line[5:].strip()
                        if value == '[DONE]':
                            break
                        if not value:
                            continue
                        frame = json.loads(value)
                        if frame.get('error'):
                            raise ModelCallError(f'{stage}: provider stream error ({safe_error_code(frame["error"])}); progress saved.')
                        if frame.get('usage'):
                            usage = frame['usage']
                        for choice in frame.get('choices') or []:
                            delta = choice.get('delta') or {}
                            content.append(delta.get('content') or '')
                            reasoning_chars += len(delta.get('reasoning_content') or '')
                            if choice.get('finish_reason'):
                                finish = choice['finish_reason']
                    break
        text = ''.join(content).strip()
        if finish != 'stop':
            raise ValueError(f'{stage}: incomplete thinking response ({finish}); not cached as success.')
        if text.startswith('```') and text.endswith('```'):
            text = text.split('\n', 1)[1].rsplit('```', 1)[0].strip()
        result = json.loads(text)
        if not isinstance(result, dict):
            raise ValueError(f'{stage}: JSON response must be an object.')
        save(path, {'result': result, 'usage': usage, 'thinking': True,
                    'reasoning_received': reasoning_chars > 0, 'reasoning_characters': reasoning_chars,
                    'request_hash': digest(payload), 'finish_reason': finish})
        return result
    except BaseException as exc:
        interrupted = isinstance(exc, (KeyboardInterrupt, SystemExit))
        reason = str(exc) if isinstance(exc, (ModelCallError, ValueError)) else type(exc).__name__
        save(path.with_suffix('.failure.json'), {'answer_content': ''.join(content), 'usage': usage,
             'finish_reason': finish, 'thinking': True, 'reasoning_received': reasoning_chars > 0,
             'stage': stage, 'status': 'interrupted' if interrupted else 'failed',
             'exception_type': type(exc).__name__, 'reason': reason,
             'answer_characters': sum(map(len, content)),
             'note': 'Partial output is not accepted evidence; no private reasoning text is retained.'})
        if isinstance(exc, httpx.HTTPError):
            raise ModelCallError(f'{stage}: model connection failed ({type(exc).__name__}); saved progress retained.') from None
        raise
    finally:
        engine.usage.append({'stage': stage, 'cache': str(path), 'reused': False,
                             'thinking': True, 'reasoning_received': reasoning_chars > 0, 'usage': usage})
