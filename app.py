from fastapi import FastAPI,HTTPException
from pydantic import BaseModel
import joblib,pandas as pd,math
app=FastAPI()
class Request(BaseModel):
    features:dict[str,float]
@app.post('/predict')
def predict(req:Request):
    bundle=joblib.load('results/model.joblib'); cols=bundle['features']
    if set(req.features)!=set(cols) or not all(math.isfinite(v) for v in req.features.values()): raise HTTPException(422,'Invalid features')
    p=float(bundle['model'].predict_proba(pd.DataFrame([req.features])[cols])[0,1]);return {'probability':p,'flag':p>=bundle['threshold']}
