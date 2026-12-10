"""Resume a bounded report-refinement loop; original runs and libraries are read-only."""




import re

from copy import deepcopy




from pathlib import Path


from . import prompts

from .common import digest, load, save, serialized, token_count


from .report_contract import CJK, require_english, validate_gaps

from .thinking import thinking_call

from .web import Web, canonical, ranked

from .synthesis import SCOPE, synthesis_records, synthesis_index, check_synthesis_basis




class Model:
    def __init__(self, root, settings, env):
        self.root, self.settings, self.env = root, settings, env
        self.usage = []

    def llm(self, stage, system, data, limit=4500):
        return thinking_call(self, stage, system, data, limit)


def validate_sentences(sentences, evidence):
    if not isinstance(sentences, list) or not 1 <= len(sentences) <= 18:
        raise ValueError('Return 1..18 sentences as a connected explanation.')
    for sentence in sentences:
        if not isinstance(sentence, dict) or not isinstance(sentence.get('text'), str) or not sentence['text'].strip():
            raise ValueError('Empty explanation sentence.')
        require_english(sentence['text'], 'Explanation sentence')
        refs = sentence.get('evidence_ids')
        if not isinstance(refs, list) or any(not isinstance(i, str) or i not in evidence for i in refs):
            raise ValueError('Sentence cites an unavailable evidence ID; use inspected sources only.')
        if sentence.get('basis') not in ('observed', 'direct', 'inference', 'unresolved'):
            raise ValueError('Unknown sentence basis.')
        check_synthesis_basis(sentence, evidence)
        if sentence['basis'] != 'unresolved' and not refs:
            raise ValueError('Supported/inferred sentences need evidence IDs.')
        if re.search(r'\[(?:\d+|[RWKF][A-Za-z0-9]+)\]', sentence['text']):
            raise ValueError('Do not write citation markers in text; provide evidence_ids.')


def candidate_view(state, size):
    pool = [r for r in state['candidates'].values() if r['id'] not in state['read_pages']]
    query = state.get('candidate_filter', '')
    if query:
        pool = ranked(pool, query, 'title')
    offset = state.get('candidate_offset', 0)
    return {'total_unread': len(pool), 'offset': offset, 'page_size': size,
            'items': pool[offset:offset + size]}


def bounded_active(state, new_ids, settings):
    used = {i for s in state.get('sentences', []) for i in s['evidence_ids']}
    fixed = [i for i in state['active'] if i in used or i == 'OBS' or i.startswith('K')]
    ordered = list(dict.fromkeys(fixed + new_ids + state['active']))
    picked, omitted = [], []
    for identity in ordered:
        test = picked + [identity]
        if token_count(serialized([state['evidence'][i] for i in test])) <= settings['max_evidence_tokens']:
            picked.append(identity)
        else:
            omitted.append(identity)
    if used - set(picked):
        raise ValueError('Cited evidence exceeds active evidence budget; retain a shorter supported explanation.')
    state['active'] = picked
    return [i for i in new_ids if i in picked], [i for i in new_ids if i in omitted]


def request_data(bundle, state, settings):
    available = ['finish', 'inspect_local', 'inspect_search', 'list_candidates']
    if state['counts']['searches'] < settings['max_searches']:
        available.append('search_web')
    if state['counts']['pages'] < settings['max_pages'] or any(p.get('status') == 'ok' for p in state['read_pages'].values()):
        available.append('read_page')
    index = [{'id': f['id'], 'claim': f['claim'], 'conditions': f['conditions']}
             for f in bundle['facts'] if any(i not in state['active'] for i in f['evidence_ids'])]
    pages = [{'candidate_id': cid, 'title': p.get('page', {}).get('title', ''),
              'window_count': len(p.get('windows', []))}
             for cid, p in state['read_pages'].items() if p.get('status') == 'ok']
    return {'original_conditional_explanation_NOT_EVIDENCE': bundle['original_condition'],
            'authoritative_card': bundle.get('card', {}),
            'current_sentences': state['sentences'], 'gaps': state['gaps'],
            'conflicts': state.get('conflicts', []),
            'evidence': [state['evidence'][i] for i in state['active']],
            'search_synthesis_index': synthesis_index(state),
            'available_local_facts': index, 'candidate_pages': candidate_view(state, settings['candidate_page_size']),
            'read_pages_available_for_more_windows': pages,
            'recent_observations': state['history'][-3:], 'available_actions': available,
            'remaining': {'steps': settings['max_steps'] - state['step'],
                          'searches': settings['max_searches'] - state['counts']['searches'],
                          'pages': settings['max_pages'] - state['counts']['pages']}}


def act(action, state, bundle, settings, web, folder):
    name = action.get('type')
    if name == 'search_web':
        query = action.get('query', '')
        if state['counts']['searches'] >= settings['max_searches']:
            return {'status': 'error', 'reason': 'Search budget reached.'}, False
        key = re.sub(r'\s+', ' ', query.strip().casefold()) if isinstance(query, str) else ''
        if not key or len(query) > 350 or key in state['queries'] or re.search(r'[A-Za-z]:[\\/]|api[_ -]?key|bearer\s|\n', query, re.I):
            return {'status': 'error', 'reason': 'Empty, repeated or non-public query; choose another action.'}, False
        result = web.search(query)
        save(folder / 'tools' / f'{state["step"]:02}-search.json', result)
        state['queries'].append(key)
        state['counts']['searches'] += 1
        new = 0
        rows = ranked(result.get('results') or [], query, 'title')
        for row in rows:
            try:
                url = canonical(row['url'])
            except (KeyError, ValueError):
                continue
            if not url.startswith(('https://', 'http://')):
                continue
            identity = 'C' + digest(url)[:12]
            if identity not in state['candidates']:
                new += 1
                state['candidates'][identity] = {'id': identity, 'url': url, 'title': row.get('title', '')[:240]}
        state['candidate_offset'], state['candidate_filter'] = 0, query
        records = synthesis_records(result, query)
        for row in records:
            state['evidence'][row['id']] = row
        shown, omitted = bounded_active(state, [row['id'] for row in records], settings)
        fresh_syntheses = set(shown) - set(state['seen_evidence'])
        state['seen_evidence'] = list(dict.fromkeys(state['seen_evidence'] + shown))
        # Answer text enters bounded evidence context, not repeated history entries.
        return {'status': result.get('status', 'error'), 'reason': result.get('reason'),
                'new_candidates': new, 'returned_count': len(rows),
                'synthesis_ids': shown, 'synthesis_parts_total': len(records),
                'omitted_due_to_budget': omitted, 'synthesis_scope': SCOPE}, bool(new or fresh_syntheses)
    if name == 'inspect_search':
        requested = action.get('synthesis_ids', [])
        if not isinstance(requested, list) or not requested or any(
                not isinstance(i, str) or state['evidence'].get(i, {}).get('scope') != SCOPE
                for i in requested):
            return {'status': 'error', 'reason': 'Select synthesis IDs from search_synthesis_index.'}, False
        shown, omitted = bounded_active(state, requested, settings)
        new = set(shown) - set(state['seen_evidence'])
        state['seen_evidence'] = list(dict.fromkeys(state['seen_evidence'] + shown))
        return {'status': 'ok', 'synthesis_ids': shown, 'omitted_due_to_budget': omitted,
                'scope': SCOPE}, bool(new)
    if name == 'list_candidates':
        offset = action.get('offset', 0)
        if type(offset) is not int or offset < 0:
            return {'status': 'error', 'reason': 'Candidate offset must be nonnegative integer.'}, False
        query = str(action.get('filter_text', ''))[:350]
        state['candidate_offset'], state['candidate_filter'] = offset, query
        return {'status': 'ok', 'reason': 'Candidate view updated.'}, False
    if name == 'inspect_local':
        requested = action.get('fact_ids', [])
        if not isinstance(requested, list):
            return {'status': 'error', 'reason': 'fact_ids must be a list.'}, False
        lookup = {f['id']: f for f in bundle['facts']}
        if not requested or any(not isinstance(i, str) or i not in lookup for i in requested):
            return {'status': 'error', 'reason': 'Select known local fact IDs.'}, False
        refs = list(dict.fromkeys(i for f in requested for i in lookup[f]['evidence_ids']))
        new = [i for i in refs if i not in state['seen_evidence']]
        shown, omitted = bounded_active(state, refs, settings)
        state['seen_evidence'] = list(dict.fromkeys(state['seen_evidence'] + shown))
        return {'status': 'ok', 'inspected_ids': shown, 'omitted_due_to_budget': omitted}, bool(set(new) & set(shown))
    if name == 'read_page':
        cid, offset = action.get('candidate_id'), action.get('offset', 0)
        if not isinstance(cid, str) or cid not in state['candidates'] or type(offset) is not int or offset < 0:
            return {'status': 'error', 'reason': 'Choose a discovered candidate ID and nonnegative offset.'}, False
        if cid not in state['read_pages']:
            if state['counts']['pages'] >= settings['max_pages']:
                return {'status': 'error', 'reason': 'New page budget reached.'}, False
            result = web.read(state['candidates'][cid]['url'])
            state['counts']['pages'] += 1
            state['read_pages'][cid] = result
            save(folder / 'tools' / f'{state["step"]:02}-page.json', result)
        result = state['read_pages'][cid]
        if result['status'] != 'ok':
            return {'status': 'error', 'candidate_id': cid, 'reason': result.get('reason', 'Read failed; choose another source.')}, False
        rows = ranked(result['windows'], str(action.get('question', '')))
        picked = rows[offset:offset + 5]
        for row in picked:
            state['evidence'][row['id']] = row
        shown, omitted = bounded_active(state, [r['id'] for r in picked], settings)
        new = set(shown) - set(state['seen_evidence'])
        state['seen_evidence'] = list(dict.fromkeys(state['seen_evidence'] + shown))
        return {'status': 'ok', 'candidate_id': cid, 'inspected_ids': shown,
                'total_windows': len(rows), 'offset': offset, 'omitted_due_to_budget': omitted,
                'scope': result['page']['scope'], 'truncated': result['page']['truncated']}, bool(new)
    return {'status': 'error', 'reason': 'Unknown/unavailable action.'}, False


def assess(model, data, state, folder):
    # Recover a paid legacy action even when the old combined report schema failed.
    legacy = folder / 'steps' / f'{state["step"]:02}.raw.json'
    stage = f'controller-{state["step"]:02}'
    raw = load(legacy) if legacy.exists() else model.llm(stage, prompts.STEP, data, 1800)
    def action_valid(value):
        return isinstance(value, dict) and isinstance(value.get('action'), dict) and value['action'].get('type') in (
            'search_web', 'read_page', 'inspect_local', 'inspect_search', 'list_candidates', 'finish')
    if not action_valid(raw):
        raw = model.llm(stage + '-action-repair', prompts.STEP,
                        {**data, 'invalid_action': raw, 'validation_error': 'Return a valid action object; no report is required.'}, 1800)
    if not action_valid(raw):
        raise ValueError('Controller did not return an action after repair; saved progress retained.')
    save(folder / 'steps' / f'{stage}.json', raw)
    return raw


def update_controller_state(raw, state):
    # Optional legacy prose is never required to execute a valid action.
    if raw.get('sentences'):
        try:
            validate_sentences(raw['sentences'], {i: state['evidence'][i] for i in state['active']})
            state['sentences'] = raw['sentences']
        except ValueError:
            state['unaccepted_legacy_draft'] = raw['sentences']
    gaps = raw.get('gaps')
    if isinstance(gaps, list) and len(gaps) <= 8 and all(
            isinstance(g, dict) and isinstance(g.get('id'), str) and g.get('question')
            and g.get('changes_claim') and g.get('status') in ('open', 'resolved', 'needs_experiment', 'unavailable') for g in gaps):
        state['gaps'] = gaps
    if isinstance(raw.get('conflicts'), list):
        for conflict in raw['conflicts']:
            if isinstance(conflict, dict) and conflict not in state.setdefault('conflicts', []):
                state['conflicts'].append(conflict)
    if raw.get('change_note'):
        state['changes'].append(str(raw['change_note']))


def resolve_draft(raw, state, bundle, settings):
    """Resolve fact aliases to exact windows; semantic support is checked afterwards."""
    result = deepcopy(raw)
    facts = {f['id']: f['evidence_ids'] for f in bundle['facts']}
    requested, mappings = [], {}
    sentences = result.get('sentences')
    if not isinstance(sentences, list):
        raise ValueError('Writer must return sentences.')
    for sentence in sentences:
        if not isinstance(sentence, dict) or not isinstance(sentence.get('evidence_ids'), list):
            raise ValueError('Writer sentence needs an evidence_ids list.')
        refs = []
        for identity in sentence['evidence_ids']:
            if not isinstance(identity, str):
                raise ValueError('Evidence IDs must be strings.')
            if identity in facts:
                mappings[identity] = facts[identity]
                refs.extend(facts[identity])
            elif identity in state['evidence']:
                refs.append(identity)
            else:
                raise ValueError('Unknown evidence ID: ' + identity)
        sentence['evidence_ids'] = list(dict.fromkeys(refs))
        requested.extend(refs)
    requested = list(dict.fromkeys(requested))
    # No dropping required source windows to make a claim appear verified.
    mandatory = [i for i in state['active'] if i == 'OBS' or i.startswith('K')]
    all_ids = list(dict.fromkeys(mandatory + requested))
    validate_sentences(sentences, {i: state['evidence'][i] for i in all_ids})
    validate_gaps(result)
    # Retrieval's active-window cap is not the final review's input limit. Fact
    # aliases can expand into several literal windows; retain every cited window
    # and measure the actual review prompt, including units and card duplication.
    review_state = {**state, 'active': all_ids, 'sentences': sentences,
                    'evidence_gaps': result['evidence_gaps']}
    review_tokens = token_count(prompts.REVIEW + serialized(review_request(review_state)))
    if review_tokens > settings['max_writer_input_tokens']:
        raise ValueError(f'Full review requires {review_tokens} input tokens; model-call budget is '
                         f'{settings["max_writer_input_tokens"]}. Select fewer relevant citations without dropping support.')
    state['active'] = all_ids
    state['seen_evidence'] = list(dict.fromkeys(state['seen_evidence'] + all_ids))
    result['resolved_fact_aliases'] = mappings
    return result


def initial_state(bundle):
    active = [i for i in bundle['evidence'] if i == 'OBS' or i.startswith('K')]
    return {'phase': 'running', 'step': 0, 'sentences': [], 'gaps': [], 'history': [], 'changes': [],
            'counts': {'searches': 0, 'pages': 0}, 'candidates': {}, 'queries': [], 'read_pages': {},
            'evidence': bundle['evidence'], 'active': active, 'seen_evidence': active[:],
            'stalled': 0, 'stop_reason': None, 'pending': None, 'evidence_gaps': [], 'conflicts': []}


def loop(model, web, bundle, settings, folder):
    path = folder / 'state.json'
    state = load(path) if path.exists() else initial_state(bundle)
    while state['phase'] == 'running':
        if state['pending'] is None:
            data = request_data(bundle, state, settings)
            if token_count(prompts.STEP + serialized(data)) > settings['max_writer_input_tokens']:
                state.update(phase='review', stop_reason='input_budget')
                save(path, state)
                break
            raw = assess(model, data, state, folder)
            update_controller_state(raw, state)
            action = raw['action']
            print(f'ReAct {state["step"] + 1}: {action.get("type")}; open gaps: '
                  f'{sum(g["status"] == "open" for g in state["gaps"])}', flush=True)
            if action.get('type') == 'finish' or state['step'] >= settings['max_steps'] or state['stalled'] >= settings['max_stalled_steps']:
                reason = action.get('stop_reason')
                if state['step'] >= settings['max_steps']:
                    reason = 'action_budget'
                elif state['stalled'] >= settings['max_stalled_steps']:
                    reason = 'no_progress_within_this_search'
                elif reason not in ('sufficient', 'needs_experiment', 'sources_exhausted', 'budget'):
                    reason = 'sources_exhausted'
                if reason == 'sufficient' and any(g['status'] != 'resolved' for g in state['gaps']):
                    reason = 'bounded_explanation_with_remaining_gaps'
                state.update(phase='review', stop_reason=reason)
                save(path, state)
                break
            state['pending'] = action
            save(path, state)  # Persist decision before any network side effect.
        action = state['pending']
        observation, progress = act(action, state, bundle, settings, web, folder)
        if observation.get('status') == 'error' and action.get('type') == 'read_page':
            print('  Page unavailable: ' + observation.get('reason', 'Cannot read this source.')
                  + ' Continuing with other sources; the workflow has not failed.', flush=True)
        else:
            print('  Observation: ' + serialized(observation), flush=True)
        state['history'].append({'action': action.get('type'), 'reason': action.get('reason', '')[:400], 'observation': observation})
        state['stalled'] = 0 if progress else state['stalled'] + 1
        state['step'] += 1
        state['pending'] = None
        save(path, state)
    return state


def review_request(state):
    units = [{'unit_id': f'U{i}', **sentence} for i, sentence in enumerate(state['sentences'], 1)]
    for unit in units:
        synthesized = any(state['evidence'][i].get('scope') == SCOPE for i in unit['evidence_ids'])
        unit['allowed_verdicts'] = ['bounded_inference', 'revise'] if synthesized else ['supported', 'bounded_inference', 'revise']
    units.extend({'unit_id': f'G{i}', 'kind': 'gap_experiment', **gap}
                 for i, gap in enumerate(state.get('evidence_gaps', []), 1))
    return {'units': units,
            'authoritative_card': [row for identity, row in state['evidence'].items() if identity.startswith('K')],
            'evidence': [state['evidence'][i] for i in state['active']],
            'remaining_gaps': state['gaps'], 'conflicts': state.get('conflicts', [])}


def render(state, folder):
    labels, refs = {}, []

    def cite(identity):
        if identity not in labels:
            refs.append(identity)
            labels[identity] = len(refs)
        return f'[{labels[identity]}]'

    paragraph = ' '.join(sentence['text'] + ''.join(cite(i) for i in sentence['evidence_ids'])
                         for sentence in state['sentences'])
    passed = state.get('audit', {}).get('passed', False)
    lines = ['# Mechanistic interpretation', '## Conditional explanation', paragraph, '## References']
    for identity in refs:
        row = state['evidence'][identity]
        title = row.get('title', identity).replace('[', '(').replace(']', ')')
        if CJK.search(title):
            title = 'Source ' + str(labels[identity])
        label = f'[{title}]({row["url"]})' if row.get('url') else title
        reference = f'[{labels[identity]}] {label}'
        if row.get('scope') == SCOPE:
            reference += ' (AI-generated search synthesis; not an original publication.)'
        elif row.get('scope') in ('researcher_observation','researcher_card_not_independent_measurement'):
            reference += ' (Provided study input.)'
        lines.append(reference)
    path = folder / 'report.md'
    temp = path.with_suffix('.md.tmp')
    temp.write_text('\n\n'.join(lines) + '\n', encoding='utf-8')
    temp.replace(path)
    save(folder / 'evidence.json', {identity: state['evidence'][identity] for identity in refs})
    save(folder / 'audit.json', state.get('audit', {}))
    save(folder / 'run_log.json', {'stop_reason': state.get('stop_reason'),
                                 'changes': state.get('changes', []), 'search_gaps': state['gaps'],
                                 'conflicts': state.get('conflicts', []), 'counts': state['counts']})
    save(folder / 'result.json', {'sentences': state['sentences'],
                                 'evidence_gaps': [],
                                 'audit_passed': passed, 'counts': state['counts']})


