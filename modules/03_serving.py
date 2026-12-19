import time,numpy as np

def latency(model,X):
    times=[]
    for i in range(min(100,len(X))):
        start=time.perf_counter(); model.predict_proba(X.iloc[i:i+1]); times.append((time.perf_counter()-start)*1000)
    return {f'p{q}_ms':float(np.percentile(times,q)) for q in (50,95,99)}
