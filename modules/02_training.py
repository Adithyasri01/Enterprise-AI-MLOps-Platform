import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve

def train(train, val, features):
    models={'logistic':make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=1000,random_state=42)), 'boosting':HistGradientBoostingClassifier(max_iter=150,class_weight='balanced',random_state=42)}
    scores={}
    for name,m in models.items():
        m.fit(train[features],train.Class); scores[name]=float(average_precision_score(val.Class,m.predict_proba(val[features])[:,1]))
    name=max(scores,key=scores.get); model=models[name]
    p,r,t=precision_recall_curve(val.Class,model.predict_proba(val[features])[:,1]); f=2*p*r/(p+r+1e-12)
    return model,name,scores,float(t[np.argmax(f[:-1])]),models
