"""Deterministic 192-real-observation ExtraTrees/TreeSHAP; no network on import."""
from pathlib import Path
import json, hashlib, sys, platform
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

ALIASES={'SW':'surfactant_in_water','Rwater':'ratio_of_surfactant_in_water',
         'ROil':'ratio_of_surfactant_in_oil','Oil':'oil_type','SO':'surfactant_in_oil','Ion':'ion_concentration_in_water'}
CAT=['surfactant_in_water','oil_type','surfactant_in_oil']
NUM=['ratio_of_surfactant_in_water','ratio_of_surfactant_in_oil','ion_concentration_in_water']
FEATURES=CAT+NUM

from sklearn.preprocessing import OneHotEncoder

class RecipeEncoder(OneHotEncoder):
    def fit(self, X, y=None):
        if not isinstance(self.categories,str) or self.categories!='auto':
            return super().fit(X,y)
        # Compute categories from this training fold only. The original oil
        # surfactant token sorted as SR. A plain rename would reorder tree inputs.
        levels=[]
        for col in X.columns:
            labels=set(X[col])
            if col=='surfactant_in_oil':
                if {'AEO-5','SR'} <= labels:
                    raise ValueError("Mixed historical and public oil surfactant labels")
                levels.append(sorted(labels,key=lambda x:'SR' if x=='AEO-5' else x))
            else:
                levels.append(sorted(labels))
        self.categories=levels
        try:
            return super().fit(X,y)
        finally:
            self.categories='auto'

def fit_shap(data_path, output, oil_path=None, images_path=None, expected_rows=192, heldout_plan=None, analysis_settings=None, refit_settings=None):
    import numpy as np
    import pandas as pd
    import sklearn,shap,joblib
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import ExtraTreesRegressor
    from shap_analysis.oil_context import _build_oil_property_evidence,_load_oil_descriptor_context
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(data_path,keep_default_na=False)
    df=raw.rename(columns=ALIASES).copy()
    if len(df)!=expected_rows:raise ValueError(f'Expected {expected_rows} real observations, got {len(df)}')
    if df.columns.duplicated().any():raise ValueError('Ambiguous duplicate feature columns')
    if not set(FEATURES+['reward']).issubset(df.columns):raise ValueError('Missing six inputs or reward')
    for c in NUM+['reward']:df[c]=pd.to_numeric(df[c],errors='raise')
    if not np.isfinite(df[NUM+['reward']].to_numpy()).all():raise ValueError('Non-finite measurements')
    for c in CAT:
        df[c]=df[c].astype(str).str.strip()
        if df[c].eq('').any():raise ValueError('Unspecified categorical identity')
    df.loc[df[NUM[0]]==0,CAT[0]]='__NONE__'
    df.loc[df[NUM[1]]==0,CAT[2]]='__NONE__'
    df['trial_id']=[f'T{i:04d}' for i in range(1,len(df)+1)]
    # Match source recipe encoding and row order exactly; retain all zero rewards.
    selection=None
    if analysis_settings:
        from shap_analysis.model_selection import run as select_model
        selection=select_model(data_path,analysis_settings,out/'model_selection')
        if selection['selected_model']!='ExtraTrees':
            raise ValueError('Selected model is not ExtraTrees; this SHAP worker supports ExtraTrees.')
        heldout_plan=Path(selection['selected_fold_parameters'])
    X=df[FEATURES].copy();y=df.reward
    pre=ColumnTransformer([('categorical',RecipeEncoder(handle_unknown='ignore',sparse_output=False),CAT),
                           ('numeric',StandardScaler(),NUM)],remainder='drop',verbose_feature_names_out=False)
    encoded=np.asarray(pre.fit_transform(X),dtype=float)
    full_parameters={'n_estimators':300,'random_state':20260916,'n_jobs':1,
                     'max_depth':None,'min_samples_leaf':1,'max_features':1.0}
    refit_spec={'method':'full_data_refit','model':'ExtraTrees',
                'parameter_source':'historical192_full_data_association_extractor','parameters':full_parameters}
    if refit_settings:
        refit_spec=json.loads(Path(refit_settings).read_text(encoding='utf-8-sig'))
        if refit_spec.get('method')!='full_data_refit' or refit_spec.get('model')!='ExtraTrees':
            raise ValueError('Association extraction requires the explicit full-data ExtraTrees refit configuration')
        full_parameters=refit_spec['parameters']
    model=ExtraTreesRegressor(**full_parameters)
    model.fit(encoded,y)
    explainer=shap.TreeExplainer(model)
    sv=np.asarray(explainer.shap_values(encoded),dtype=float)
    if sv.ndim==3:sv=sv[:,:,0]
    base=float(np.asarray(explainer.expected_value).reshape(-1)[0]);pred=model.predict(encoded)
    # Use transformer category counts and output slices, not fragile prefix matching.
    owners=[]
    for feature,levels in zip(CAT,pre.named_transformers_['categorical'].categories_):owners.extend([feature]*len(levels))
    owners.extend(NUM)
    if len(owners)!=sv.shape[1]:raise ValueError('Transformed-column ownership mismatch')
    grouped=np.column_stack([sv[:,[i for i,o in enumerate(owners) if o==f]].sum(1) for f in FEATURES])
    method='full_data_refit_for_association'
    validation=None
    if heldout_plan:
        from shap_analysis.heldout_shap import compute
        validation_out=out/'heldout_validation';validation_out.mkdir(parents=True,exist_ok=True)
        heldout_values,heldout_base,heldout_pred=compute(raw,heldout_plan,validation_out)
        heldout_detail=df[['trial_id']+FEATURES+['reward']].copy()
        heldout_detail['predicted_reward']=heldout_pred
        for j,f in enumerate(FEATURES):heldout_detail['SHAP__'+f]=heldout_values[:,j]
        heldout_detail.to_csv(validation_out/'shap_samples.csv',index=False,encoding='utf-8-sig')
        np.savez_compressed(validation_out/'shap_arrays.npz',grouped_shap=heldout_values,
                            base_value=heldout_base,predictions=heldout_pred)
        validation={'role':'held-out cross-validation diagnostics',
                    'method':'five_repeat_grouped_heldout_mean','folder':'heldout_validation',
                    'max_additivity_error':float(np.max(np.abs(heldout_pred-heldout_base-heldout_values.sum(1))))}
    error=float(np.max(np.abs(pred-base-grouped.sum(1))))
    if error>1e-5:raise ValueError('SHAP additivity failure')
    df['predicted_reward']=pred;df.to_csv(out/'observations.normalized.csv',index=False,encoding='utf-8-sig')
    detail=df[['trial_id']+FEATURES+['reward','predicted_reward']].copy()
    for j,f in enumerate(FEATURES):detail['SHAP__'+f]=grouped[:,j]
    detail.to_csv(out/'shap_samples.csv',index=False,encoding='utf-8-sig')
    np.savez_compressed(out/'shap_arrays.npz',grouped_shap=grouped,base_value=base,predictions=pred)
    np.savez_compressed(out/'association_encoded_arrays.npz',encoded=encoded,encoded_shap=sv)
    joblib.dump({'preprocessor':pre,'model':model,'role':'full-data refitted model used for association SHAP'},out/'association_model.joblib')
    (out/'association_refit.json').write_text(json.dumps(refit_spec,ensure_ascii=False,indent=2),encoding='utf-8')
    image_records=[]
    if images_path:
        images=pd.read_csv(images_path,keep_default_na=False)
        if 'trial_id' not in images or images.trial_id.duplicated().any():raise ValueError('Image descriptions need unique explicit trial_id; no row-order guessing')
        if not set(images.trial_id).issubset(set(df.trial_id)):raise ValueError('Image trial_id outside experiment data')
        if len(images.columns)<2:raise ValueError('No image description fields')
        image_records=images.to_dict('records')
    def plain(v):
        return json.loads(json.dumps(v,default=lambda x:x.item() if hasattr(x,'item') else str(x),allow_nan=False))
    variables={};documents=[]
    for j,f in enumerate(FEATURES):
        rows=[]
        for level,indices in df.groupby(f,sort=True).groups.items():
            ix=list(indices); vals=grouped[ix,j];r=df.loc[ix,'reward']
            row={'level':plain(level),'n':len(ix),'measured_reward_mean':float(r.mean()),'measured_reward_min':float(r.min()),
                 'measured_reward_max':float(r.max()),'mean_signed_SHAP':float(vals.mean()),'mean_abs_SHAP':float(np.abs(vals).mean()),
                 'trial_ids':df.loc[ix,'trial_id'].tolist()}
            rows.append(row)
        variables[f]={'id':f,'mean_abs_SHAP':float(np.abs(grouped[:,j]).mean()),'levels':rows}
        documents.append({'id':'STAT_'+f,'text':json.dumps(variables[f],ensure_ascii=False)})
    oil=''
    if oil_path:
        descriptors=_load_oil_descriptor_context(Path(oil_path))
        computed=_build_oil_property_evidence(df,Path(oil_path))
        (out/'oil_descriptor_context.txt').write_text(descriptors,encoding='utf-8')
        (out/'oil_property_computed.txt').write_text(computed,encoding='utf-8')
        oil=descriptors+'\n\n'+computed
        documents.append({'id':'OIL_PROPERTIES','text':oil})
    (out/'oil_property_evidence.txt').write_text(oil,encoding='utf-8')
    for record in image_records:documents.append({'id':'IMAGE_'+record['trial_id'],'text':json.dumps(record,ensure_ascii=False)})
    from shap_analysis.association_summary import prepare
    prepare(out)
    summary={'rows':len(df),'zero_rewards_retained':int((y==0).sum()),'features':FEATURES,'variables':variables,
             'base_value':base.tolist() if hasattr(base,'tolist') else base,'max_additivity_error':error,'seed':20260916,'shap_method':method,
             'image_descriptions':{'provided':bool(images_path),'count':len(image_records),'join':'explicit trial_id only'},
             'categorical_alias_note':'CEDA is the stored historical spelling of CDEA; AEO-5 is the public label for historical SR, preserving the training column order; no ordinal model encoding',
             'scope':'SHAP describes the ExtraTrees model refitted on all192 measurements. Oil descriptors provide explanatory context.',
             'versions':{'python':platform.python_version(),'sklearn':sklearn.__version__,'shap':shap.__version__,'numpy':np.__version__},
             'association_model_parameters':model.get_params(),
             'association_refit':refit_spec,
             'heldout_validation':validation,
             'analysis_workflow':selection,
             'encoded_feature_names':pre.get_feature_names_out().tolist(),'column_owners':owners}
    for name,value in [('summary.json',summary),('evidence_documents.json',documents)]:
        (out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    return summary

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--output',required=True)
    p.add_argument('--oil');p.add_argument('--images');p.add_argument('--heldout-plan');p.add_argument('--analysis-settings');p.add_argument('--refit-settings');p.add_argument('--expected-rows',type=int,default=192);a=p.parse_args()
    result=fit_shap(a.data,a.output,a.oil,a.images,a.expected_rows,a.heldout_plan,a.analysis_settings,a.refit_settings)
    print(json.dumps({'rows':result['rows'],'max_additivity_error':result['max_additivity_error']}))
