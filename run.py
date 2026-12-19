import importlib.util, pathlib, json, time
import pandas as pd
R=pathlib.Path('results');R.mkdir(exist_ok=True)
def load(name):
    spec=importlib.util.spec_from_file_location(name,pathlib.Path('modules')/(name+'.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
import joblib,hashlib
p=pathlib.Path('data/creditcard.csv'); df=pd.read_csv(p)
assert set(['Time','Amount','Class']+[f'V{i}' for i in range(1,29)])<=set(df.columns)
assert set(df.Class.unique())=={0,1} and not df.isna().any().any()
features=['Amount']+[f'V{i}' for i in range(1,29)]
a,b,c=load('01_fraud').split(df)
model,name,val,t,models=load('02_training').train(a,b,features)
results={'selected_model':name,'validation_pr_auc':val,'threshold':t,'split_rows':[len(a),len(b),len(c)],'test':{k:load('01_fraud').metrics(c.Class,m.predict_proba(c[features])[:,1],t if k==name else .5) for k,m in models.items()},'latency':load('03_serving').latency(model,c[features]),'ks_drift':load('04_monitoring').drift(a,c,features),'permutation_importance':load('05_governance').explain(model,c[features],c.Class),'dataset_sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
joblib.dump({'model':model,'features':features,'threshold':t},R/'model.joblib');pd.DataFrame({'label':c.Class,'probability':model.predict_proba(c[features])[:,1]}).to_csv(R/'predictions.csv',index=False)

(R/'metrics.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
