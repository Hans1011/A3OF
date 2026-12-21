"""Stage-specific caches and evidence routing; no writes to either knowledge base."""
from concurrent.futures import ThreadPoolExecutor
import re

from components.searching.client import Workflow, digest, evidence_from_result, load, save, select_evidence, serialized
from . import prompts
from .quote_repair import align_exact, repair_context, materialize_reading, REPAIR
from .answer_contract import ANSWER_SCHEMA, validate_schema


def questions(plan: dict, observation: str, mediator: str) -> dict:
    if plan.get('mediator') != mediator:
        raise ValueError('Planner changed the supplied intermediary.')
    quote = plan.get('shape_quote', '')
    if not quote or quote not in observation:
        raise ValueError('Response shape must quote the original association.')
    label, shape = plan['variable_label'], plan['shape']
    if not label.strip() or not shape.strip():
        raise ValueError('Empty variable label or response shape.')
    return {
        'Q1': f'Why is the association between {label} and MNP cluster-crossing performance characterized by {shape}? Find evidence explaining the observed regimes, crossing and post-crossing morphology.',
        'Q2': f'How does {label} affect {mediator} at water-oil interfaces? Find adsorption, saturation, thresholds, nonlinear or chemistry-specific behavior, contrary results and experimental conditions.',
        'Q3': f'How does {mediator} affect magnetically driven nanoparticle cluster crossing of water-oil interfaces and post-crossing aggregation morphology? Find capillary forces, energy barriers, response direction, thresholds and applicable conditions.',
    }


def validate_reading(reading: dict, evidence: list[dict]) -> dict:
    if reading.get('status') not in ('sufficient', 'partial', 'none'):
        raise ValueError('Invalid evidence coverage status.')
    sources = {r['id']: r['content'] for r in evidence}
    compact = lambda text: re.sub(r'\s+', ' ', text).strip()
    for fact_index, fact in enumerate(reading['facts']):
        if not fact.get('quotes'):
            raise ValueError('A fact has no source quotation.')
        for quote_index, quote in enumerate(fact['quotes']):
            text = compact(quote['text'])
            if not text or quote['id'] not in sources or text not in compact(sources[quote['id']]):
                cause = 'unknown ID' if quote['id'] not in sources else 'text not in cited passage'
                raise ValueError(f"Source quotation mismatch: fact {fact_index+1}, quote {quote_index+1}, {quote['id']}: {cause}; raw stage retained.")
    if reading['status'] == 'sufficient' and not reading['facts']:
        raise ValueError('Sufficient evidence cannot have zero supported facts.')
    return reading


def needs_bridge(reading: dict) -> bool:
    fields = ('input_to_outcome', 'mechanism', 'response_shape', 'transfer_conditions')
    return not (reading['status'] == 'sufficient' and bool(reading['facts']) and
                all(reading.get('coverage', {}).get(k) is True for k in fields))


class Engine:
    def __init__(self, root, env: dict, settings: dict, libraries: dict, snapshots: dict):
        self.root, self.env, self.settings = root, env, settings
        self.libraries, self.snapshots = libraries, snapshots
        self.usage = []

    def llm(self, stage: str, system: str, data: dict, limit: int = 6000):
        # Prompt/payload/model fingerprints invalidate only this stage, not all retrievals.
        flow = Workflow(self.root / 'shared', self.env, self.settings, {})
        payload = {'model': flow.model, 'messages': [
            {'role': 'system', 'content': system},
            {'role': 'user', 'content': serialized(data)}],
            'max_tokens': limit, 'enable_thinking': False, 'response_format': {'type': 'json_object'}}
        cache = flow.folder / 'cache' / f'{stage}-{digest({"host":flow.host,"payload":payload})[:16]}.json'
        was_cached = cache.exists()
        try:
            return flow.llm(stage, system, data, limit, True)
        finally:
            if cache.exists():
                self.usage.append({'stage': stage, 'cache': str(cache), 'reused': was_cached,
                                   'usage': load(cache)['response'].get('usage')})
            flow.close()

    def retrieve(self, library_name: str, question: str) -> list[dict]:
        library = self.libraries[library_name]
        fingerprint = digest({'library': library, 'snapshot': self.snapshots[library_name],
                              'retrieval': self.settings['retrieval'], 'query': question})
        path = self.root / 'shared' / 'retrieval' / (fingerprint + '.json')
        if path.exists():
            result = load(path)
        else:
            flow = Workflow(self.root / 'shared', self.env, self.settings, library)
            try:
                print(f'Retrieve library {library_name}: {question}', flush=True)
                result = flow.post(library['api_url'].rstrip('/') + '/query/data',
                                   {**self.settings['retrieval'], 'query': question},
                                   {'LIGHTRAG-WORKSPACE': library['workspace']})
                evidence_from_result(result)
                save(path, result)
            finally:
                flow.close()
        rows = evidence_from_result(result)
        for row in rows:
            row['id'] = 'E' + digest([library_name, library['workspace'], row['file_path'], row['content']])[:16]
            row['library'] = library_name
            row['workspace'] = library['workspace']
        return rows

    def read(self, qid: str, library: str, question: str, task: dict, folder):
        rows = self.retrieve(library, question)
        base = {'question': question, 'question_id': qid, 'task': task}
        selected, omitted = select_evidence([rows], base, self.settings['max_writer_input_tokens'] - 8000)
        save(folder / (qid + '.evidence.json'), {'selected': selected, 'omitted_ids': omitted})
        if selected:
            result = self.llm('read-' + qid, prompts.READ, {**base, 'evidence': selected})
        else:
            result = {'status': 'none', 'reason': 'No usable source passages returned within the configured budget.',
                      'coverage': {}, 'facts': [], 'missing': ['No usable retrieved evidence'], 'opposing_evidence': []}
        save(folder / (qid + '.reading.raw.json'), result)
        result = self.check_reading(qid, result, selected, base, folder)
        save(folder / (qid + '.reading.json'), result)
        return result, selected

    def check_reading(self, qid, result, selected, base, folder):
        fixed, changes = align_exact(result, selected)
        audit = {'exact_id_repairs': changes, 'bounded_model_repair': False}
        try:
            validate_reading(fixed, selected)
        except ValueError as exc:
            audit['initial_error'] = str(exc)
            windows = repair_context(fixed, selected)
            if not windows:
                save(folder / (qid + '.quote-audit.json'), audit)
                raise ValueError(f'{qid}: no source windows for quotation repair; raw output retained.') from exc
            from components.searching.client import token_count
            # Do not ask the model to reproduce broken quotes a second time.
            claims = {**fixed, 'facts': [{k: v for k, v in fact.items() if k != 'quotes'} for fact in fixed['facts']]}
            data = {**base, 'reading_to_repair': claims, 'source_windows': windows}
            estimate = token_count(REPAIR + serialized(data))
            if estimate > 24000:
                raise ValueError(f'{qid}: targeted quotation repair exceeds 24000 tokens; not submitted.') from exc
            save(folder / (qid + '.quote-repair.input.json'), data)
            audit.update({'bounded_model_repair': True, 'estimated_input_tokens': estimate})
            save(folder / (qid + '.quote-audit.json'), audit)
            print(f'{qid}: repairing quotations using source windows; original reading is cached.', flush=True)
            fixed = self.llm('repair-' + qid, REPAIR, data)
            save(folder / (qid + '.quote-repair.raw.json'), fixed)
            fixed = materialize_reading(fixed, windows)
            # Check against the full ORIGINAL evidence, not the repair model output.
            try:
                validate_reading(fixed, selected)
            except ValueError as exc:
                audit['remaining_error'] = str(exc)
                save(folder / (qid + '.quote-audit.json'), audit)
                raise ValueError(f'{qid}: bounded quotation repair did not pass: {exc}') from exc
        audit['validated'] = True
        save(folder / (qid + '.quote-audit.json'), audit)
        return fixed

    def execute(self, task: dict, folder,prepared_plan=None):
        folder.mkdir(parents=True, exist_ok=True)
        plan = prepared_plan if prepared_plan is not None else self.llm('plan', prompts.PLAN, task, 2000)
        qs = questions(plan, task['observation'], task['mediator'])
        save(folder / 'questions.json', {'plan': plan, 'questions': qs})
        first, rows = self.read('Q1', 'A', qs['Q1'], task, folder)
        readings, evidence = {'Q1': first}, {r['id']: r for r in rows}
        fallback = needs_bridge(first)
        save(folder / 'route.json', {'use_Q2_Q3': fallback, 'reason': first['reason'],
                                   'coverage': first.get('coverage', {})})
        print('Q1 routing:', 'Q2/A + Q3/B' if fallback else 'direct synthesis', flush=True)
        if fallback:
            if not self.snapshots.get('B'):
                raise RuntimeError('Q1 needs bridging evidence. Library B is empty; run import-b, then repeat this command. Q1 cache retained.')
            with ThreadPoolExecutor(max_workers=2) as pool:
                pending = {qid: pool.submit(self.read, qid, lib, qs[qid], task, folder)
                           for qid, lib in [('Q2', 'A'), ('Q3', 'B')]}
                for qid, future in pending.items():
                    result, rows = future.result()
                    readings[qid] = result
                    evidence.update({r['id']: r for r in rows})
        final, used, audit = self.write_validated(
            {'task': task, 'questions': qs, 'queried': list(readings), 'readings': readings}, folder)
        report = render_report(final, task, qs, readings, evidence, used, self.libraries)
        save(folder / 'answer.json', final)
        (folder / 'report.md').write_text(report, encoding='utf-8')
        save(folder / 'answer.schema-audit.json', audit)
        return folder / 'report.md'

    def write_validated(self, data, folder):
        """Require the model to correct invalid output; never normalize model fields."""
        raw_path = folder / 'answer.raw.json'
        candidate = load(raw_path) if raw_path.exists() else None
        reuse_invalid = False
        if candidate is not None:
            save(folder / 'answer-attempts' / (digest(candidate)[:20] + '.json'), candidate)
            try:
                validate_answer(candidate, data['readings'])
            except ValueError:
                reuse_invalid = True
        payload = {**data, 'response_schema': ANSWER_SCHEMA,
                   'allowed_evidence_ids': sorted(answer_evidence_ids(data['readings']))}
        audit = {'method': 'strict_schema_model_correction', 'validated': False,
                 'reused_invalid_draft': reuse_invalid, 'errors': []}
        save(folder / 'answer.schema-audit.json', audit)
        if not reuse_invalid:
            candidate = self.llm('write', prompts.WRITE, payload, self.settings['max_output_tokens'])
        else:
            print('Cached draft is invalid; correcting only the writing output. RAG readings are retained.', flush=True)
        for attempt in range(3):
            save(raw_path, candidate)
            save(folder / 'answer-attempts' / (digest(candidate)[:20] + '.json'), candidate)
            try:
                used = validate_answer(candidate, data['readings'])
                return candidate, used, {**audit, 'validated': True, 'repair_calls': attempt}
            except ValueError as exc:
                audit['errors'].append({'attempt': attempt, 'error': str(exc)})
                save(folder / 'answer.schema-audit.json', audit)
                if attempt == 2:
                    raise ValueError('Writing output still violates its contract after two model corrections: '
                                     + str(exc) + ' Saved drafts and readings retained.') from exc
                print('Writing contract validation failed; requesting model correction: ' + str(exc), flush=True)
                candidate = self.llm('write-schema-repair-' + str(attempt + 1), prompts.WRITE_REPAIR,
                                     {**payload, 'invalid_output': candidate, 'validation_error': str(exc)},
                                     self.settings['max_output_tokens'])

def answer_evidence_ids(readings: dict) -> set[str]:
    return {q['id'] for r in readings.values() for f in r['facts'] for q in f['quotes']}


def validate_answer(answer: dict, readings: dict) -> list[str]:
    validate_schema(answer)
    allowed = answer_evidence_ids(readings)
    used = []
    citation_errors = []
    if not answer.get('paragraphs'):
        raise ValueError('Answer has no paragraphs.')
    for index, p in enumerate(answer['paragraphs']):
        if p['kind'] not in ('observation', 'literature', 'inference', 'conditional'):
            raise ValueError('Unknown claim category.')
        if not p['text'].strip() or re.search(r'\[(?:E[^\]]+|\d+)\]', p['text']):
            raise ValueError('Answer text is empty or contains model-written citation markers.')
        ids = p['evidence_ids']
        unknown = sorted(set(ids) - allowed)
        path = f'$.paragraphs[{index}].evidence_ids'
        if unknown:
            citation_errors.append(f'{path}: unsupported evidence IDs {unknown}.')
        if p['kind'] in ('literature', 'inference') and not ids:
            citation_errors.append(f'{path}: missing evidence IDs for {p["kind"]!r} paragraph.')
        used.extend(i for i in ids if i not in used)
    if citation_errors:
        raise ValueError(' '.join(citation_errors) + f' Allowed evidence IDs: {sorted(allowed)}. '
                         'Check the supporting quotes before selecting an exact ID; '
                         'do not guess an ID or change a claim category to evade citation requirements.')
    return used


def render_report(answer, task, qs, readings, evidence, used, libraries):
    from pathlib import Path
    numbers = {identity: i + 1 for i, identity in enumerate(used)}
    labels = {'observation': 'Experimental observation', 'literature': 'Literature finding', 'inference': 'Cross-system inference', 'conditional': 'Conditional explanation'}
    parts = ['# ' + answer['title'], '**Original association:** ' + task['observation'],
             '**Mediator:** ' + task['mediator'],
             'Route: ' + ('Q1 → Integrated answer' if list(readings) == ['Q1'] else 'Q1 → Q2 (A library) + Q3 (B library) → Integrated answer')]
    for p in answer['paragraphs']:
        refs = ''.join(f'[{numbers[i]}]' for i in p['evidence_ids'])
        parts.append('**' + labels[p['kind']] + ':** ' + p['text'] + refs)
    parts.extend(['## Unresolved links', '\n'.join('- ' + x for x in answer.get('unresolved', [])),
                  '## Retrieval and routing log'])
    for qid, reading in readings.items():
        parts.append(f"**{qid}** {qs[qid]}\n\n{reading['status']}: {reading['reason']}")
    parts.append('## Source passages and references')
    for identity in used:
        row = evidence[identity]
        matches = list(Path(libraries[row['library']]['papers_dir']).rglob(Path(row['file_path']).name))
        source = f"[{row['file_path']}](<{matches[0].as_posix()}>)" if len(matches) == 1 else row['file_path']
        parts.append(f"### [{numbers[identity]}] {source} ({row['library']} library)\n\n```text\n{row['content']}\n```")
    parts.append('The software checks citation numbers and excerpts. The model assesses mechanisms and applicability. These assessments do not establish causality or constitute a systematic review.')
    return '\n\n'.join(parts)
