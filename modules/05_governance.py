from sklearn.inspection import permutation_importance

def explain(model,X,y):
    r=permutation_importance(model,X,y,scoring='average_precision',n_repeats=3,random_state=42)
    return dict(zip(X.columns,map(float,r.importances_mean)))
