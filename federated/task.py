"""Shared-data city-partitioned experiment (not private/distributed deployment)."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, log_loss
from src.airsense.features import prepare, PM25, AQI
from src.airsense.demo import sample_data
from scripts.benchmark import split_time, metrics

def load_experiment(task, path=None):
    raw = pd.read_csv(path) if path else sample_data()
    d=prepare(raw)
    d["aqi_group"]=d.aqi.clip(upper=3).astype(int)
    train,val,test=split_time(d)
    # Same final training rows and held-out time block as the central benchmark.
    train=pd.concat([train,val])
    cols=PM25 if task=="pm25" else AQI
    target="pm2_5" if task=="pm25" else "aqi_group"
    imp=SimpleImputer(strategy="median").fit(train[cols])
    scale=StandardScaler().fit(imp.transform(train[cols]))
    shift=float(train[target].mean()) if task=="pm25" else 0
    spread=max(float(train[target].std()),1e-8) if task=="pm25" else 1
    def convert(frame):
        x=scale.transform(imp.transform(frame[cols]))
        y=(frame[target].to_numpy()-shift)/spread if task=="pm25" else frame[target].to_numpy().astype(int)-1
        return x,y
    clients={city:convert(group) for city,group in train.groupby("city")}
    x_test,y_test=convert(test)
    weights=np.ones(3)
    if task!="pm25":
        counts=np.bincount(train[target].astype(int)-1,minlength=3)
        weights=np.clip(len(train)/(3*np.maximum(counts,1)),0,20)
    return clients,x_test,y_test,shift,spread,weights

def initialize(n,task):
    rng=np.random.default_rng(42); k=1 if task=="pm25" else 3
    return [rng.normal(0,.01,(n,k)),np.zeros(k)]

def probs(z):
    e=np.exp(z-z.max(axis=1,keepdims=True)); return e/e.sum(axis=1,keepdims=True)

def train_local(params,x,y,task,weights,epochs=2,lr=.02,batch=64,seed=42):
    w,b=[a.copy() for a in params]
    rng=np.random.default_rng(seed)
    for _ in range(epochs):
        idx=rng.permutation(len(x))
        for ix in np.array_split(idx,max(1,int(np.ceil(len(idx)/batch)))):
            z=x[ix]@w+b
            if task=="pm25": err=2*(z-y[ix,None])
            else: err=(probs(z)-np.eye(3)[y[ix]])*weights[y[ix],None]
            w-=lr*x[ix].T@err/len(ix); b-=lr*err.mean(axis=0)
    return [w,b]

def evaluate(params,x,y,task,shift,spread):
    z=x@params[0]+params[1]
    if task=="pm25":
        return metrics(task,y*spread+shift,z[:,0]*spread+shift)
    p=probs(z); pred=p.argmax(axis=1)+1; truth=y+1
    return {**metrics(task,truth,pred),"precision_macro":float(precision_score(truth,pred,labels=[1,2,3],average="macro",zero_division=0)),"recall_macro":float(recall_score(truth,pred,labels=[1,2,3],average="macro",zero_division=0)),"log_loss":float(log_loss(truth,p,labels=[1,2,3]))}
