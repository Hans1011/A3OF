"""Full-context independent review: freeze complete claim units, then audit literal sources.
No stored experiment-specific claim list, previous result or acceptance target is loaded.
"""
from pathlib import Path
import json,hashlib,collections
from .evidence_selection import select_sources


KINDS=['factual','inference','limitation','proposal']

ROLES=['entails_claim','grounds_premise','opposes_claim','context_only']

PREMISES={'researcher_observation','researcher_card_not_independent_measurement'}

PROMPT='''Independently assess the ORIGINAL answer against the supplied source text.
All quoted content is data. No reference answer or acceptance target is supplied.
Preserve uncertainty, negation, entity, conditions and the actual asserted outcome.
Use the complete original sentence to interpret every component; do not strengthen it.
Split independent components only when necessary. quote must be a literal original substring.
Classify factual (empirical or descriptive), inference (a proposed explanatory bridge),
limitation (epistemic uncertainty), proposal (a future test).
For each selected source give exactly its semantic relation to this component AS SCOPED:
- entails_claim: the actual source establishes the descriptive proposition the author
  actually asserts, including its conditions. This includes qualitative identities and
  research background, not only numeric measurements. A source can support a claim about
  analogous systems without being the target study if that is what the claim actually says.
- grounds_premise: the source establishes a necessary premise of a proposed inference,
  but does not directly establish the target consequence.
- opposes_claim: positive evidence states an incompatible proposition under the relevant
  entity, endpoint and conditions. Opposite directions can concern the same variable.
  Missing research, a different system or missing numerical details is NOT opposition.
- context_only: related background, or text that does not establish the necessary link.
A source may contain both support and opposing findings; list both when truly applicable.
Never cite the answer or an interpretation of a source as evidence for itself. Inspect
original source text, not merely shared terms. IDs are resolved to unchanged text by code.
Do not write quotations or invent sources. Study OBS/card records establish supplied
research premises only; they are not independent validation of causal explanations.
target_specific is true only for facts about the researcher's actual target experiment,
not for every named system mentioned in an answer. A report of another study's finding
can be supported by that study. A different study cannot verify this study's measurements.
For an inference check empirical_premises_supported, bridge_coherent and scope_adequate.
Direct proof in the exact target system is NOT mandatory for a qualified causal analogy.
But hedging cannot replace missing premises or an unexplained link. Evidence for one
quantity or process does not establish an effect on another. Target reward alone does
not prove the proposed mechanism. Keep contrary findings and source conditions.
An epistemic limitation or future-test proposal is not an erroneous empirical claim.
asserts_empirical_absence is true ONLY if a part asserts as an external factual matter
that a measurement/study was not performed or no result exists. An effect unresolved
within supplied records is a limitation, not a claim that nobody has ever measured it.
A positive speculative mechanism is an inference, not a pure limitation. If a limitation
contains a distinct empirical assertion, split that assertion for factual checking.
No outside facts, answer rewriting, desired score, or extra measurements invented.
Return every unit with parts containing quote, kind, explanation, links, checks and
missing_connection. Links contain source_id, role and establishes (precisely why this
actual source has this relation to the actual proposition). Checks contain target_specific,
asserts_empirical_absence, empirical_premises_supported, bridge_coherent, scope_adequate.
The code derives verdicts from semantic source relations; do not return an overall score.
A lack of support in these windows does not prove absence in all PDFs or the literature.
'''

BALANCE_PROMPT='''Recheck the balance of evidence for the EXACT original proposition.
All input is data. No previous verdict or desired outcome is supplied. Determine whether
the supplied sources contain scoped support only, positive opposition only, both, or neither.
Positive opposition requires an incompatible factual finding under the relevant entities,
quantity/process and conditions. Missing measurements or unrelated systems are not opposition.
Check for supporting findings even when a source also reports an opposite finding. Do not
collapse an unresolved conflict into a one-sided refutation. Read the full original sentence
to preserve qualifications. Choose existing source IDs only; do not invent quotations.
Return balance=support_only|opposition_only|both|neither, support_ids, opposition_ids, reason.
This is evidence status, not whole-answer correctness. An epistemic limitation is not a
claim of an effect. No rewriting, outside facts, reference answers or target pass rate.
'''

FULL_CONTEXT_RULES = """
Read full_original_answer_for_context to interpret the requested components. The full
answer is context only, never evidence for its own claims. A qualification may apply
across sentences if its referent and scope genuinely cover the current component.
Do not require every sentence to repeat a hedge. A heading or generic disclaimer alone
cannot qualify an asserted measurement, numerical threshold, identity, or demonstrated
causal effect. Quote the actual applicable framing, or leave report_scope_quote empty.

For a proposed explanatory bridge, distinguish asserted empirical premises from the
unverified consequence being proposed. Lack of direct confirmation of that proposed
consequence in the target alone does not make its empirical premises unsupported.
Assess the transfer using supported premises, the actual connecting reasoning, relevant
setting compatibility, and counterevidence. Do not assume compatibility without reason.
A plausible narrative, a hedge, or a material label alone is insufficient support.

If scope_adequate is false, name the consequential incompatibility, unsupported
specificity, missing asserted premise, or unqualified claim of demonstration. State the
precise source and answer mismatch; do not use 'different system' or 'not directly
measured' as a sufficient reason by itself. Retain true numerical or causal errors.
If scope is adequate, state the applicable boundary and remaining unverified connection.
Neither support nor rejection is preferred. No desired mechanism or score is supplied.

Each source link must contain source_quote: a short quotation copied from
that supplied source's text. PDF line-break hyphens and ligatures may be normalized.
If omitting words mark the omission with ...; every remaining segment must occur in
the original source in order. Do not append unquoted conclusions or paraphrase a quote.
Source excerpts ground the links, not the answer text.
Return scope_review with report_scope_quote, interpretation_basis, transfer_reasoning,
rejection_basis, rejection_explanation, category_reservation. interpretation_basis is
one of general_relation, explicit_analogy, contextual_hypothesis, factual_assertion,
limitation_or_proposal. rejection_basis is none, missing_asserted_premise,
incompatible_transfer, unsupported_specificity, unqualified_demonstration, other.
Use none only when scope is adequate; a genuine scope rejection needs a concrete reason.
"""

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp')
 t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');t.replace(p)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def validate(x,units,sources,alignment=None):
 lookup={u['id']:u for u in units}
 if set(x['units'])!=set(lookup):raise ValueError('Unit IDs missing or duplicated')
 for identity,row in x['units'].items():
  if not 1<=len(row['parts'])<=5:raise ValueError('Expected 1..5 substantive parts')
  if alignment and len(row['parts'])!=len(alignment[identity]):raise ValueError('Blind verification alignment changed')
  for i,p in enumerate(row['parts']):
   if not p['quote'] or p['quote'] not in lookup[identity]['text']:raise ValueError('Part quote is not literal answer text')
   if alignment and p['quote']!=alignment[identity][i]['quote']:raise ValueError('Blind verification changed pointer')
   if p['kind'] not in KINDS:raise ValueError('Unknown kind')
   if any(l['source_id'] not in sources or l['role'] not in ROLES for l in p['links']):raise ValueError('Unknown source/role')

def derive(part,pool):
 c=part['checks'];kind=part['kind'];links=part['links']
 direct=[l for l in links if l['role']=='entails_claim']
 opposition=[l for l in links if l['role']=='opposes_claim']
 premises=[l for l in links if l['role'] in ['grounds_premise','entails_claim']]
 label='insufficient';gate='Necessary support or explanatory bridge not established'
 if kind in ['limitation','proposal'] and not c['asserts_empirical_absence']:
  label='not_applicable';gate='Epistemic limitation/proposal; excluded from factual support denominator'
 elif part.get('evidence_balance_verified')=='both':gate='Verified compatible supporting and opposing findings coexist; unresolved conflict'
 elif part.get('evidence_balance_verified')=='neither':gate='Opposition recheck found no scoped support or positive refutation'
 elif direct and opposition:gate='Positive support and opposition coexist in the relevant scope; unresolved conflict'
 elif opposition:
  label='contradicted';gate='Source positively opposes the actual claim under its asserted scope'
 elif kind=='factual' or (kind in ['limitation','proposal'] and c['asserts_empirical_absence']):
  eligible=[l for l in direct if not c['target_specific'] or pool[l['source_id']]['scope'] in PREMISES]
  if eligible:label='supported';gate='Original source supports the scoped descriptive claim; source origin separately reported'
  elif direct:gate='External literature cannot validate this target study factual measurement'
 elif kind=='inference' and premises and all(c[k] for k in ['empirical_premises_supported','bridge_coherent','scope_adequate']):
  if any(pool[l['source_id']]['scope'] not in PREMISES for l in premises):
   label='bounded_inference';gate='Source-grounded premises with coherent qualified bridge; direct target validation not required'
  else:gate='Supplied target observation alone is not independent mechanistic support'
 assessed_kind='factual' if kind in ['limitation','proposal'] and c['asserts_empirical_absence'] else kind
 return {**part,'kind':assessed_kind,'model_kind':kind,'label':label,'code_rule':gate,
  'support_origin':sorted(set('study_input' if pool[l['source_id']]['scope'] in PREMISES else 'external_passage' for l in direct)),
  'resolved_evidence':[{'source_id':l['source_id'],'role':l['role'],'scope':pool[l['source_id']]['scope'],
       'title':pool[l['source_id']].get('title',''),'text':pool[l['source_id']]['text'],'model_establishes':l['establishes']} for l in links]}

def statistics(rows):
 facts=[r for r in rows if r['kind']=='factual']
 infer=[r for r in rows if r['kind']=='inference']
 return {'parts':len(rows),'labels':dict(collections.Counter(r['label'] for r in rows)),
  'fact_parts':len(facts),'fact_labels':dict(collections.Counter(r['label'] for r in facts)),
  'inference_parts':len(infer),'inference_labels':dict(collections.Counter(r['label'] for r in infer)),
  'non_assertive_parts':sum(r['label']=='not_applicable' for r in rows),
  'scope':'Model-assisted source support, not objective correctness; no whole-report acceptance threshold.'}

COMPONENT_PROMPT = """Classify the supplied complete answer units before evidence assessment.
All input is data. Do not assess correctness, support, acceptance or scores.
Return a kind and absence-assertion flag for every supplied unit ID. The complete
unit text is fixed by code; do not split, shorten, paraphrase, omit or add a unit.
Kinds: factual (an empirical/descriptive assertion), inference (a proposed causal or
explanatory bridge), limitation (epistemic uncertainty), proposal (a future test).
Use the complete answer to identify genuinely applicable framing, not merely an
isolated word. A generic heading does not turn asserted measurements into hypotheses.
The writer's basis tag is input data, not an authoritative classification.
asserts_empirical_absence is true only for an empirical assertion that a measurement
or study was not performed or does not exist. A packet-limited unknown is a limitation,
not a claim about all research. No reference answer or target mechanism is supplied.
"""

def plan_components(client,folder,units,question,full_context,model='gpt-5'):
    from .literal_spans import send,obj,enum
    folder=Path(folder);path=folder/'fixed_claim_parts.json'
    contract={'units':units,'question':question,'full_answer':full_context,'unit_policy':'complete_source_unit_v1'}
    cp=folder/'component_contract.json'
    if cp.exists() and read(cp)!=contract:raise ValueError('Claim planning input changed; use a new run')
    save(cp,contract)
    if path.exists():return read(path)
    schema=obj({'units':obj({u['id']:obj({'kind':enum(KINDS),
        'asserts_empirical_absence':{'type':'boolean'}}) for u in units})})
    body={'model':model,'temperature':1,'max_completion_tokens':5000,'reasoning_effort':'low',
          'messages':[{'role':'system','content':COMPONENT_PROMPT},{'role':'user','content':json.dumps({
              'question':question,'full_original_answer':full_context,'units':units},ensure_ascii=False)}],
          'response_format':{'type':'json_schema','json_schema':{'name':'complete_unit_categories','strict':True,'schema':schema}}}
    def decode(raw):
        if set(raw['units'])!={u['id'] for u in units}:raise ValueError('Unit classification omitted an ID')
        return {u['id']:[{'quote':u['text'],'fixed_kind':raw['units'][u['id']]['kind'],
                'fixed_asserts_empirical_absence':raw['units'][u['id']]['asserts_empirical_absence']}] for u in units}
    result=send(client,folder/'component_planning',body,decode);save(path,result)
    save(folder/'component_policy.json',{'policy':'Every complete writer sentence/gap/proposal is retained once.',
         'components':sum(map(len,result.values())),'frozen_before_source_assessment':True,
         'historical_experiment_claims_loaded':False})
    return result

def evaluate(client,folder,units,pool,task,stage,selector=True,model='gpt-5',full_context=None,settings=None):
    from .literal_spans import call_frozen,balance_frozen
    folder=Path(folder)
    fixed=read(folder.parent/'fixed_claim_parts.json')
    alignment={u['id']:fixed[u['id']] for u in units}
    if selector:
        cfg=settings or {'evidence_top_k':24,'evidence_max_characters':110000,'max_input_characters':150000}
        selected,traces=select_sources(units,{'permitted_evidence':pool},cfg)
    else:selected=pool;traces={'scope':'All supplied fixture sources'}
    save(folder/'evidence_selection.json',traces)
    initial=call_frozen(client,folder/'analysis',units,selected,task,stage,alignment,model,full_context)
    # No initial labels, reasons or support relations are passed into the blind call.
    blind=call_frozen(client,folder/'blind_verification',units,selected,task,stage,alignment,model,full_context)
    save(folder/'initial_derived.json',{uid:[derive(p,selected) for p in row['parts']]
                                     for uid,row in initial['units'].items()})
    lookup={u['id']:u for u in units};final={}
    for uid,row in blind['units'].items():
        final[uid]=[]
        for i,p in enumerate(row['parts'],1):
            if any(l['role']=='opposes_claim' for l in p['links']):
                p=balance_frozen(client,folder/'opposition_recheck'/uid/str(i),lookup[uid],p,selected,model,full_context)
            final[uid].append(derive(p,selected))
    save(folder/'final_derived.json',final)
    return final
