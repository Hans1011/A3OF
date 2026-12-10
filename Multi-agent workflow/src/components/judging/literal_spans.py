"""Literal-source span transport shared by fresh full-context Judging calls."""
from pathlib import Path
import json,hashlib,time,re
from . import claim_assessment as core

TRANSPORT='''
The component pointers, categories and absence-assertion flags are fixed outside the
model. Return exactly the requested component object keys. Do not split, merge,
reclassify or rewrite any claim. Do not output a verdict, acceptance count, or score.
Choose source IDs and source_span_ids from the indexed original sources. A span is
literal source text; do not invent or rewrite a quotation. Select the span(s) that
actually ground each relation, retaining source conditions and opposing findings.
Choose report_scope_span_ids only from the indexed narrative/gap paragraphs when
framing genuinely applies. Use [] if no applicable framing. The full answer is
context, not evidence for itself, including any generated summaries in its appendix.
A heading alone does not turn specific factual assertions into hypotheses.
Write explanatory reasons in Chinese. No reference explanation or target score is supplied.
'''

def save(p,x):return core.save(p,x)
def read(p):return core.read(p)

def chunks(text,prefix,width=550):
 result=[];start=0
 while start<len(text):
  end=min(start+width,len(text))
  if end<len(text):
   cut=text.rfind(' ',start+width//2,end)
   if cut>start:end=cut+1
  result.append({'span_id':prefix+str(len(result)+1).zfill(3),'text':text[start:end]})
  start=end
 assert ''.join(s['text'] for s in result)==text
 return result

def prepare(sources,full_context):
 indexed=[];spans={}
 for source_id,row in sources.items():
  ss=chunks(row['text'],source_id+'::')
  spans.update({s['span_id']:{**s,'source_id':source_id} for s in ss})
  indexed.append({'source_id':source_id,'scope':row.get('scope'),'title':row.get('title'),'literal_spans':ss})
 narrative=full_context.split('## Evidence and sources')[0]
 report_spans={};cursor=0
 for p in re.split(r'\n\s*\n',narrative):
  if p.strip():report_spans['CTX'+str(len(report_spans)+1).zfill(3)]=p
 return indexed,spans,report_spans

def obj(props):return {'type':'object','additionalProperties':False,'properties':props,'required':list(props)}
def enum(xs):return {'type':'string','enum':list(xs)}
def string():return {'type':'string'}
def arr(item):return {'type':'array','items':item}

def scope_schema():return obj({
 'report_scope_span_ids':arr(string()),
 'interpretation_basis':enum(['general_relation','explicit_analogy','contextual_hypothesis','factual_assertion','limitation_or_proposal']),
 'transfer_reasoning':string(),
 'rejection_basis':enum(['none','missing_asserted_premise','incompatible_transfer','unsupported_specificity','unqualified_demonstration','other']),
 'rejection_explanation':string(),'category_reservation':string()})

def assessment_schema(units,sources,alignment):
 keys={}
 for u in units:
  pp={}
  for i,p in enumerate(alignment[u['id']],1):
   pp['P'+str(i).zfill(2)]=obj({'explanation':string(),
    'links':arr(obj({'source_id':enum(sources),'role':enum(core.ROLES),'establishes':string(),'source_span_ids':arr(string())})),
    'checks':obj({k:{'type':'boolean'} for k in ['target_specific','empirical_premises_supported','bridge_coherent','scope_adequate']}),
    'missing_connection':string(),'scope_review':scope_schema()})
  keys[u['id']]=obj(pp)
 return obj({'units':obj(keys)})

def literal_for(ids,spans,source_id=None):
 ids=sorted(set(ids))
 if not ids:raise ValueError('Evidence relation requires a literal source span')
 for i in ids:
  if i not in spans or (source_id is not None and spans[i]['source_id']!=source_id):raise ValueError('Unknown or cross-source span '+str(i))
 return ' ... '.join(spans[i]['text'] for i in ids)

def decode(x,units,sources,alignment,spans,report_spans):
 if set(x['units'])!={u['id'] for u in units}:raise ValueError('Frozen unit set changed')
 result={'units':{}}
 for u in units:
  uid=u['id'];fixed=alignment[uid];expected=['P'+str(i).zfill(2) for i in range(1,len(fixed)+1)]
  if set(x['units'][uid])!=set(expected):raise ValueError('Frozen component set changed')
  parts=[]
  for key,f in zip(expected,fixed):
   p=x['units'][uid][key]
   p['quote']=f['quote'];p['kind']=f['fixed_kind'];p['checks']['asserts_empirical_absence']=f['fixed_asserts_empirical_absence']
   for l in p['links']:
    if l['source_id'] not in sources:raise ValueError('Unknown source')
    l['source_quote']=literal_for(l['source_span_ids'],spans,l['source_id'])
   sc=p['scope_review'];ids=sc['report_scope_span_ids']
   if any(i not in report_spans for i in ids):raise ValueError('Unknown report-context span')
   sc['report_scope_quote']=' ... '.join(report_spans[i] for i in ids)
   if not p['checks']['scope_adequate'] and (sc['rejection_basis']=='none' or not sc['rejection_explanation'].strip()):raise ValueError('Specify the actual scoped mismatch, without preferring acceptance')
   parts.append(p)
  result['units'][uid]={'parts':parts}
 return result

def send(client,folder,body,decode_func):
 from .engine import response_choices,ProviderQuotaError
 identity=hashlib.sha256(json.dumps(body,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
 save(folder/'request.json',body)
 if (folder/'validated.json').exists() and read(folder/'key.json')['hash']==identity:
  return read(folder/'validated.json')
 save(folder/'key.json',{'hash':identity})
 for attempt in range(1,3):
  print(str(folder.parent.name)+' '+folder.name+' span-protocol attempt '+str(attempt),flush=True)
  try:
   r=client.chat.completions.create(**body);save(folder/f'response_{attempt}.json',r.model_dump())
   choice=response_choices(r.model_dump())[0]
   if choice['finish_reason']!='stop':raise ValueError('Incomplete response')
   raw=json.loads(choice['message']['content']);x=decode_func(raw);save(folder/'validated.json',x);return x
  except Exception as e:
   save(folder/f'error_{attempt}.json',{'type':type(e).__name__,'message':str(e) if isinstance(e,(ValueError,KeyError,ProviderQuotaError)) else 'Provider or transport error'})
   if isinstance(e,ProviderQuotaError):raise
   if attempt==2:raise
   if isinstance(e,(ValueError,KeyError)):
    body['messages'].append({'role':'user','content':'Repair only the structural/span-reference error: '+str(e)+'. Use the supplied keys and span IDs; do not target a label or score. Return complete JSON.'})
   time.sleep(2)

def call_frozen(client,folder,units,sources,task,stage,alignment=None,model='gpt-5',full_context=None):
 if alignment is None:raise ValueError('Fixed component contract is required')
 indexed,spans,report_spans=prepare(sources,full_context)
 save(folder/'literal_span_map.json',spans);save(folder/'report_context_spans.json',report_spans)
 system=core.PROMPT.split('Return every unit with parts containing quote')[0]+core.FULL_CONTEXT_RULES.split('Each source link')[0]+TRANSPORT
 if folder.name=='blind_verification':system+='\nIndependent verification: no previous assessments, source-role summaries, scores or verdicts are supplied.\n'
 payload={'question':task,'original_answer_units':units,'frozen_components':alignment,
 'full_original_answer_for_context':full_context,'report_context_spans':report_spans,
 'original_source_windows':indexed,'source_role_note':'Original source text only is admissible evidence. Answer context and generated synthesis are never evidence.'}
 body={'model':model,'temperature':1,'max_completion_tokens':12000,'reasoning_effort':'low',
 'messages':[{'role':'system','content':system},{'role':'user','content':json.dumps(payload,ensure_ascii=False)}],
 'response_format':{'type':'json_schema','json_schema':{'name':'fixed_source_relations','strict':True,'schema':assessment_schema(units,sources,alignment)}}}
 return send(client,folder,body,lambda raw:decode(raw,units,sources,alignment,spans,report_spans))

def balance_frozen(client,folder,unit,part,pool,model,full_context=None):
 indexed,spans,report_spans=prepare(pool,full_context)
 save(folder/'literal_span_map.json',spans)
 prompt=core.BALANCE_PROMPT.split('Return balance=')[0]+'''
Return balance (support_only, opposition_only, both, neither), support_ids, opposition_ids,
reason, source_excerpts. Each source_excerpts item selects source_id and source_span_ids
from the unchanged indexed sources. Do not write a quote; code resolves literal text.
Keep applicable full-answer framing, but a title alone is not evidence or qualification
for factual specifics. Missing exact-target confirmation alone is not contradiction.
Write the reason in Chinese. No previous label or target score is supplied.
'''
 schema=obj({'balance':enum(['support_only','opposition_only','both','neither']),
 'support_ids':arr(enum(pool)),'opposition_ids':arr(enum(pool)),'reason':string(),
 'source_excerpts':arr(obj({'source_id':enum(pool),'source_span_ids':arr(string())}))})
 body={'model':model,'temperature':1,'max_completion_tokens':4500,'reasoning_effort':'low',
 'messages':[{'role':'system','content':prompt},{'role':'user','content':json.dumps({'original_sentence':unit['text'],'component_quote':part['quote'],'full_original_answer_for_context':full_context,'sources':indexed},ensure_ascii=False)}],
 'response_format':{'type':'json_schema','json_schema':{'name':'balance_fixed_spans','strict':True,'schema':schema}}}
 def dec(raw):
  required={'support_only':(True,False),'opposition_only':(False,True),'both':(True,True),'neither':(False,False)}[raw['balance']]
  if (bool(raw['support_ids']),bool(raw['opposition_ids']))!=required:raise ValueError('Evidence balance and IDs disagree')
  for row in raw['source_excerpts']:row['source_quote']=literal_for(row['source_span_ids'],spans,row['source_id'])
  if not set(raw['support_ids']+raw['opposition_ids'])<=set(x['source_id'] for x in raw['source_excerpts']):raise ValueError('Missing balance source excerpt')
  return raw
 r=send(client,folder,body,dec);updated=json.loads(json.dumps(part));updated['before_balance_links']=updated['links'];updated['evidence_balance_verified']=r['balance'];updated['balance_reason']=r['reason']
 q={x['source_id']:x for x in r['source_excerpts']}
 updated['links']=[{'source_id':i,'role':role,'establishes':r['reason'],'source_quote':q[i]['source_quote'],'source_span_ids':q[i]['source_span_ids']} for ids,role in [(r['support_ids'],'entails_claim'),(r['opposition_ids'],'opposes_claim')] for i in ids]
 return updated
