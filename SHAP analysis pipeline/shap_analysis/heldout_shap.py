"""Refit the 25 manuscript grouped-CV models with their recorded inner-CV parameter selections.

No held-out outcomes are used in these refits. Recorded hyperparameters are an explicit
reproduction input, not claimed as a newly executed grid search. This is separate from
the 500 out-of-bag recipe-bootstrap refits used for Fig3e uncertainty intervals.
"""
from pathlib import Path
import json

def compute(raw,plan_path,out,seed=20260916):
    import pandas as pd,numpy as np,shap,joblib
    from sklearn.model_selection import GroupKFold
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder,StandardScaler
    from sklearn.ensemble import ExtraTreesRegressor
    from shap_analysis.fit_shap import CAT,NUM,FEATURES,ALIASES
    original=raw.copy();data=raw.rename(columns=ALIASES).copy()
    for c in NUM+['reward']:data[c]=pd.to_numeric(data[c],errors='raise')
    data.loc[np.isclose(data[NUM[0]],0),CAT[0]]='__NONE__';data.loc[np.isclose(data[NUM[1]],0),CAT[2]]='__NONE__'
    keys=[CAT[0],NUM[0],NUM[1],CAT[1],CAT[2],NUM[2]]
    codes,_=pd.factorize(pd.MultiIndex.from_frame(data[keys]),sort=False)
    groups=np.array([f'R{v+1:03d}' for v in codes]);X=data[FEATURES];y=data.reward.to_numpy()
    plan=pd.read_csv(plan_path);values=np.zeros((5,len(data),6));bases=np.zeros((5,len(data)));predictions=np.zeros((5,len(data)))
    if len(plan)!=25 or set(plan['repeat'])!={1,2,3,4,5}:raise ValueError('Expected recorded 5x5 grouped-CV parameter plan')
    records=[];folder=Path(out)/'heldout_models';folder.mkdir(parents=True,exist_ok=True)
    for repeat in range(5):
        outer=GroupKFold(n_splits=5,shuffle=True,random_state=seed+repeat)
        for fold,(train,test) in enumerate(outer.split(X,y,groups),1):
            if set(groups[train])&set(groups[test]):raise ValueError('Recipe leakage')
            match=plan[(plan['repeat']==repeat+1)&(plan['fold']==fold)]
            if len(match)!=1:raise ValueError('Ambiguous recorded fold parameters')
            row=match.iloc[0]
            if int(row.train_rows)!=len(train) or int(row.test_rows)!=len(test):raise ValueError('Recorded fold/data dimensions differ')
            params={k.removeprefix('model__'):v for k,v in json.loads(row.selected_parameters).items()}
            pre=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CAT),('num',StandardScaler(),NUM)])
            xt=pre.fit_transform(X.iloc[train]);xe=pre.transform(X.iloc[test])
            model=ExtraTreesRegressor(n_estimators=300,random_state=seed,n_jobs=1,**params);model.fit(xt,y[train])
            ex=shap.TreeExplainer(model);sv=np.asarray(ex.shap_values(xe));base=float(np.asarray(ex.expected_value).reshape(-1)[0])
            owners=[]
            for f,levels in zip(CAT,pre.named_transformers_['cat'].categories_):owners.extend([f]*len(levels))
            owners.extend(NUM)
            grouped=np.column_stack([sv[:,[i for i,o in enumerate(owners) if o==f]].sum(1) for f in FEATURES])
            pred=model.predict(xe);err=float(np.max(np.abs(pred-base-grouped.sum(1))))
            if err>1e-5:raise ValueError('Held-out SHAP additivity failed')
            values[repeat,test,:]=grouped;bases[repeat,test]=base;predictions[repeat,test]=pred
            joblib.dump({'preprocessor':pre,'model':model},folder/f'repeat{repeat+1}_fold{fold}.joblib')
            records.append({'repeat':repeat+1,'fold':fold,'parameters':params,'train_rows_1based':(train+1).tolist(),
                            'test_rows_1based':(test+1).tolist(),'recipe_overlap':0,'additivity_error':err})
    np.savez_compressed(Path(out)/'heldout_shap_repeats.npz',values=values,base_values=bases,predictions=predictions)
    (Path(out)/'heldout_refit_audit.json').write_text(json.dumps({'method':'25 refits with recorded inner-CV selections; no new grid search',
        'seed':seed,'physical_recipes':len(set(groups)),'folds':records},ensure_ascii=False,indent=2),encoding='utf-8')
    return values.mean(0),bases.mean(0),predictions.mean(0)
