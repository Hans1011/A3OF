"""Only real192 grouped SHAP is accepted. Never falls back to the old168 file."""
from pathlib import Path
import json,hashlib
import numpy as np
SCHEMA='a3of_real192_signed_group_shap_v1'
def canon(k,v):
 if k in ['Rwater','ROil','Ion']:return float(v)
 return {'CDEA':'CDEA'}.get(v,v) if k=='SW' else {'AEO-5':'AEO-5'}.get(v,v) if k=='SO' else {'Mineral oil':'Mineral oil'}.get(v,v)
def build_prior(root,c):
 root=Path(root);spec=c['prior_spec'];p=root/spec['file'];data=json.loads(p.read_text(encoding='utf-8-sig'))
 if data.get('schema')!=SCHEMA or data.get('measurements')!=192 or data.get('synthetic_augmentation') is not False:raise RuntimeError('192 real SHAP required; old/augmented input rejected')
 columns=data['history']['X']['columns'];raw=data['history']['X']['data'];sh=data['signed_group_shap'];phi=np.array(sh['data'],dtype=float)
 if columns!=['SW','Rwater','ROil','Oil','SO','Ion'] or not set(c['keys']).issubset(columns) or sh['columns']!=columns or len(raw)!=192 or phi.shape!=(192,6) or not np.isfinite(phi).all():raise RuntimeError('192 grouped SHAP schema/shape mismatch')
 for row in raw:
  if not isinstance(row,list) or len(row)!=6:raise RuntimeError('192 input row dimension mismatch')
  for k,v in zip(columns,row):
   if k in ['Rwater','ROil','Ion']:
    if isinstance(v,bool) or not isinstance(v,(int,float)) or not np.isfinite(v) or v<0:raise RuntimeError('Invalid numeric input in 192 JSON: '+k)
   elif not isinstance(v,str) or not v.strip():raise RuntimeError('Invalid categorical input in 192 JSON: '+k)
 for row in sh['data']:
  if any(isinstance(v,bool) or not isinstance(v,(int,float)) for v in row):raise RuntimeError('SHAP values must be numeric')
 trials=[]
 task_phi=phi[:,[columns.index(k) for k in c['keys']]]
 n_active=len(c['keys'])
 for eps,nd in [(1e-6,n_active)]+[(0.,n) for n in range(n_active,0,-1)]:
  ids=np.flatnonzero((task_phi>eps).sum(axis=1)>=nd);trials.append({'eps':eps,'min_positive':nd,'selected':len(ids)})
  if len(ids):break
 if not len(ids):raise RuntimeError('No valid SHAP-positive source rows; no uniform/old fallback')
 alpha=np.abs(task_phi[ids]).sum(axis=1);alpha/=alpha.sum()
 weights={};excluded={}
 for k,values in c['levels'].items():
  canon_values=[canon(k,v) for v in values];counts=np.full(len(values),1e-6);outside=[];j=columns.index(k)
  for i,a in zip(ids,alpha):
   r=dict(zip(columns,raw[i]))
   if (k=='SW' and r['Rwater']==0) or (k=='SO' and r['ROil']==0):continue
   if r[k] in canon_values:counts[canon_values.index(r[k])]+=a
   else:outside.append({'source_row':int(i+1),'value':r[k]})
  counts/=counts.sum();weights[k]={str(v):float(w) for v,w in zip(values,counts)};excluded[k]=outside
 return weights,{'prior_schema':SCHEMA,'source_measurements':192,'active_prior_variables':c['keys'],'active_variables_only_for_sign_selection_and_alpha':True,'synthetic_augmentation':False,'loaded_JSON':str(p),'loaded_JSON_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'source_shap_definition':data['shap_definition'],'trials':trials,'selected_source_rows':(ids+1).tolist(),'out_of_target_levels_excluded':excluded,'absent_surfactant_type':'ignored at zero loading; neutral when scoring','reward_used_for_prior_selection':False,'fallback':False}
