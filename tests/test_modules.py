import importlib.util, pathlib, json, time
import pandas as pd
def load(name):
    spec=importlib.util.spec_from_file_location(name,pathlib.Path('modules')/(name+'.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def test_split():
    d=pd.DataFrame({'Time':range(10)});a,b,c=load('01_fraud').split(d);assert (len(a),len(b),len(c))==(6,2,2);assert a.Time.max()<b.Time.min()<c.Time.min()
def test_metrics():
    assert load('01_fraud').metrics([0,1],pd.Series([.1,.9]),.5)['f1']==1
