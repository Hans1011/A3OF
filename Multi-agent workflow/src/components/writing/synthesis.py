"""Expose generated search synthesis separately from literal source evidence."""
from .common import digest
from .serpapi_ai_mode import public_link

SCOPE = 'ai_mode_generated_synthesis_not_verified_original_source'


def synthesis_records(result, query):
    """Keep every answer character and all returned references, with explicit scope."""
    text = result.get('ai_mode_answer')
    if result.get('status') != 'ok' or not isinstance(text, str) or not text.strip():
        return []
    references = []
    for row in result.get('references', []):
        if isinstance(row, dict) and public_link(row.get('link')):
            references.append({'index': row.get('index'), 'title': row.get('title', ''),
                               'url': row['link']})
    if not references:
        return []
    # Bounded chunks can be re-inspected without repeating a paid search. Slicing
    # preserves the entire answer; it never labels a partial view as the full answer.
    parts = [text[n:n + 6000] for n in range(0, len(text), 6000)]
    group = digest([query, text, references])[:16]
    return [{'id': 'S' + digest([group, n])[:18], 'text': part,
             'title': f'Google AI Mode synthesis: {query} (part {n + 1}/{len(parts)})',
             'scope': SCOPE, 'source_type': 'generated_search_synthesis',
             'query': query, 'answer_group': group, 'part': n + 1, 'parts': len(parts),
             'search_id': result.get('search_id'), 'references': references,
             'reference_scope': 'Provider references for the whole answer; individual claim entailment is not verified.',
             'raw_response': result.get('raw_response')}
            for n, part in enumerate(parts)]


def synthesis_index(state):
    return [{'id': i, 'query': row['query'], 'part': row['part'], 'parts': row['parts'],
             'in_context': i in state['active']}
            for i, row in state['evidence'].items() if row.get('scope') == SCOPE]


def check_synthesis_basis(sentence, evidence):
    refs = sentence['evidence_ids']
    if any(evidence[i].get('scope') == SCOPE for i in refs):
        if sentence['basis'] not in ('inference','unresolved'):
            raise ValueError('AI Mode synthesis cannot be direct/observed evidence. Use inspected original sources for factual claims; explicit inferences and unresolved gaps still require scientific review.')
