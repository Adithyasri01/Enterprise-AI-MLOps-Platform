import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score

def split(df):
    df=df.sort_values('Time',kind='stable').reset_index(drop=True)
    a,b=int(len(df)*.6),int(len(df)*.8)
    return df.iloc[:a],df.iloc[a:b],df.iloc[b:]

def metrics(y,p,t):
    pred=p>=t
    return dict(pr_auc=float(average_precision_score(y,p)),roc_auc=float(roc_auc_score(y,p)),precision=float(precision_score(y,pred,zero_division=0)),recall=float(recall_score(y,pred,zero_division=0)),f1=float(f1_score(y,pred,zero_division=0)))
