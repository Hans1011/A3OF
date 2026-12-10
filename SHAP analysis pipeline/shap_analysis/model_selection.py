"""Fig.3c: five-model nested recipe-grouped CV, training-fold grid search and ranking.

The search spaces and split seeds are taken from the historical real192 analysis.
Test folds never participate in preprocessing or inner hyperparameter selection.
"""
from pathlib import Path
import json,hashlib,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def save_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');temp.replace(path)


def prepare_data(path):
    import pandas as pd,numpy as np
    from shap_analysis.fit_shap import ALIASES,CAT,NUM,FEATURES
    data=pd.read_csv(path,keep_default_na=False).rename(columns=ALIASES)
    if not set(FEATURES+['reward']).issubset(data):raise ValueError('Missing inputs or reward')
    for f in NUM+['reward']:data[f]=pd.to_numeric(data[f],errors='raise')
    if not np.isfinite(data[NUM+['reward']].to_numpy()).all():raise ValueError('Nonfinite data')
    data.loc[np.isclose(data[NUM[0]],0),CAT[0]]='__NONE__'
    data.loc[np.isclose(data[NUM[1]],0),CAT[2]]='__NONE__'
    keys=[CAT[0],NUM[0],NUM[1],CAT[1],CAT[2],NUM[2]]
    codes,_=pd.factorize(pd.MultiIndex.from_frame(data[keys]),sort=False)
    groups=np.array([f'R{v+1:03d}' for v in codes])
    return data,groups


def candidates(settings):
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.linear_model import Ridge,ElasticNet
    from sklearn.svm import SVR
    from xgboost import XGBRegressor
    seed=settings['seed']
    all_models={
        'ExtraTrees':ExtraTreesRegressor(n_estimators=settings['extra_trees_estimators'],random_state=seed,n_jobs=1),
        'XGBoost':XGBRegressor(objective='reg:squarederror',random_state=seed,n_jobs=1,tree_method='hist',verbosity=0),
        'RBF_SVR':SVR(kernel='rbf'),
        'ElasticNet':ElasticNet(max_iter=20000,selection='cyclic'),
        'Ridge':Ridge()}
    if set(settings['models'])!=set(all_models):raise ValueError('Fig3c requires the five named candidates')
    return {k:all_models[k] for k in settings['models']}


def metrics(y,pred):
    from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
    return {'rmse':float(mean_squared_error(y,pred)**.5),'mae':float(mean_absolute_error(y,pred)),
            'r2':float(r2_score(y,pred))}


def run(data_path,settings_path,output):
    import numpy as np,pandas as pd,joblib,sklearn,xgboost
    from sklearn.model_selection import GroupKFold,GridSearchCV
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder,StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.base import clone
    from shap_analysis.fit_shap import CAT,NUM,FEATURES
    data_path,settings_path,output=map(Path,[data_path,settings_path,output]);output.mkdir(parents=True,exist_ok=True)
    settings=json.loads(settings_path.read_text(encoding='utf-8-sig'));data,groups=prepare_data(data_path)
    contract={'data_sha256':hashlib.sha256(data_path.read_bytes()).hexdigest(),'settings':settings,
              'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'versions':{'sklearn':sklearn.__version__,'xgboost':xgboost.__version__,'numpy':np.__version__},
              'rows':len(data),'physical_recipes':len(set(groups))}
    cp=output/'contract.json'
    if cp.exists() and json.loads(cp.read_text(encoding='utf-8'))!=contract:raise ValueError('Model selection inputs/settings/code changed; use a new output directory')
    save_json(cp,contract)
    X=data[FEATURES];y=data.reward.to_numpy();seed=settings['seed'];all_summary=[];all_repeat=[]
    for name,estimator in candidates(settings).items():
        model_out=output/name;model_out.mkdir(exist_ok=True);fold_rows=[];prediction_rows=[];repeat_rows=[]
        for repeat in range(settings['repeats']):
            outer=GroupKFold(n_splits=settings['folds'],shuffle=True,random_state=seed+repeat)
            for fold,(train,test) in enumerate(outer.split(X,y,groups),1):
                if set(groups[train]) & set(groups[test]):raise ValueError('Outer recipe leakage')
                stage=model_out/f'repeat{repeat+1}_fold{fold}';stage.mkdir(exist_ok=True)
                result_path=stage/'result.json'
                if result_path.exists():
                    saved=json.loads(result_path.read_text(encoding='utf-8'))
                    for relative,h in saved['file_hashes'].items():
                        if hashlib.sha256((stage/relative).read_bytes()).hexdigest()!=h:raise ValueError('Cached fold output changed')
                    fold_rows.append(saved['metrics']);prediction_rows.extend(saved['predictions'])
                    print(f'CV {name} repeat={repeat+1} fold={fold}: saved completed fit',flush=True);continue
                pre=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CAT),('num',StandardScaler(),NUM)])
                pipeline=Pipeline([('preprocessor',pre),('model',clone(estimator))])
                inner=GroupKFold(n_splits=settings['inner_folds'],shuffle=True,random_state=seed+1000*repeat+fold)
                inner_splits=[]
                for ti,vi in inner.split(X.iloc[train],y[train],groups[train]):
                    if set(groups[train[ti]]) & set(groups[train[vi]]):raise ValueError('Inner recipe leakage')
                    inner_splits.append({'train_rows_1based':(train[ti]+1).tolist(),'validation_rows_1based':(train[vi]+1).tolist(),'recipe_overlap':0})
                save_json(stage/'split.json',{'train_rows_1based':(train+1).tolist(),'test_rows_1based':(test+1).tolist(),'outer_recipe_overlap':0,'inner_splits':inner_splits})
                search=GridSearchCV(pipeline,settings['models'][name],scoring='neg_root_mean_squared_error',cv=inner,
                                    refit=True,n_jobs=settings['jobs'],error_score='raise',return_train_score=False)
                print(f'CV {name} repeat={repeat+1} fold={fold}: grid search',flush=True)
                search.fit(X.iloc[train],y[train],groups=groups[train])
                pred=np.asarray(search.best_estimator_.predict(X.iloc[test]),dtype=float)
                train_pred=np.asarray(search.best_estimator_.predict(X.iloc[train]),dtype=float)
                row={'analysis':'real192_Fig3c_nested_grouped_CV','model':name,'repeat':repeat+1,'fold':fold,
                     'train_rows':len(train),'test_rows':len(test),'train_recipes':len(set(groups[train])),'test_recipes':len(set(groups[test])),
                     'inner_best_rmse':-float(search.best_score_),'selected_parameters':json.dumps(search.best_params_,sort_keys=True)}
                row.update({'train_'+k:v for k,v in metrics(y[train],train_pred).items()});row.update({'test_'+k:v for k,v in metrics(y[test],pred).items()})
                predictions=[{'model':name,'repeat':repeat+1,'fold':fold,'row_id':int(i+1),'recipe_id':str(groups[i]),'observed_reward':float(y[i]),'predicted_reward':float(p)} for i,p in zip(test,pred)]
                pd.DataFrame(search.cv_results_).to_csv(stage/'grid_search.csv',index=False,encoding='utf-8-sig')
                joblib.dump(search.best_estimator_,stage/'fitted_pipeline.joblib')
                hashes={f:hashlib.sha256((stage/f).read_bytes()).hexdigest() for f in ['split.json','grid_search.csv','fitted_pipeline.joblib']}
                save_json(result_path,{'metrics':row,'predictions':predictions,'file_hashes':hashes})
                fold_rows.append(row);prediction_rows.extend(predictions)
            per_repeat=pd.DataFrame([r for r in prediction_rows if r['repeat']==repeat+1])
            per_recipe=per_repeat.groupby('recipe_id',sort=True)[['observed_reward','predicted_reward']].mean()
            repeat_rows.append({'model':name,'repeat':repeat+1,'level':'physical_recipe',**metrics(per_recipe.observed_reward,per_recipe.predicted_reward)})
        pd.DataFrame(fold_rows).to_csv(model_out/'fold_parameters.csv',index=False,encoding='utf-8-sig')
        pd.DataFrame(prediction_rows).to_csv(model_out/'heldout_predictions.csv',index=False,encoding='utf-8-sig')
        pd.DataFrame(repeat_rows).to_csv(model_out/'recipe_repeat_metrics.csv',index=False,encoding='utf-8-sig')
        summary={'model':name,'repeats':settings['repeats'],'folds':settings['folds'],'inner_folds':settings['inner_folds'],'level':'physical_recipe'}
        for key in ['rmse','r2','mae']:
            values=np.array([r[key] for r in repeat_rows]);summary[key+'_mean']=float(values.mean());summary[key+'_sd']=float(values.std(ddof=1)) if len(values)>1 else 0.
        all_summary.append(summary);all_repeat.extend(repeat_rows)
    ranking=pd.DataFrame(all_summary).sort_values(['rmse_mean','r2_mean','model'],ascending=[True,False,True]).reset_index(drop=True)
    ranking.insert(0,'rank',np.arange(1,len(ranking)+1));ranking.to_csv(output/'model_ranking.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(all_repeat).to_csv(output/'all_recipe_repeat_metrics.csv',index=False,encoding='utf-8-sig')
    selected=str(ranking.iloc[0]['model'])
    result={'selected_model':selected,'selection_rule':'lowest mean recipe-level held-out RMSE; ties resolved by higher R2, then model name',
            'selection_uses_outer_scores':True,'evaluation_scope':'model comparison on repeated grouped CV, not an independent final holdout estimate of the selected-model procedure',
            'outer_folds':settings['folds'],'repeats':settings['repeats'],'inner_folds':settings['inner_folds'],
            'ranking':ranking.to_dict('records'),'selected_fold_parameters':str(output/selected/'fold_parameters.csv'),
            'grid_search_performed':True,'cached_fits_are_request_matched':True,'preprocessing':'inside training pipeline, refitted within inner/outer training folds',
            'zero_rewards_retained':int((y==0).sum()),'rows':len(data),'physical_recipes':len(set(groups)),'contract':str(cp)}
    save_json(output/'selection.json',result);return result


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--config',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    result=run(a.data,a.config,a.output);print(json.dumps({'selected_model':result['selected_model'],'ranking':result['ranking']},ensure_ascii=False,indent=2))
