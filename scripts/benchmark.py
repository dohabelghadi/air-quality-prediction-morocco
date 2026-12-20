"""Chronological validation: select on validation only, evaluate once on test."""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error,r2_score,accuracy_score, balanced_accuracy_score,f1_score,confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.airsense.features import prepare, WEATHER,PM25,AQI
from src.airsense.demo import sample_data

def split_time(d):
    times = sorted(d.timestamp_slot_utc.unique())
    if len(times)<10: raise ValueError("At least ten distinct timestamps required")
    a,b=times[int(len(times)*.6)],times[int(len(times)*.8)]
    return d[d.timestamp_slot_utc<a],d[(d.timestamp_slot_utc>=a)&(d.timestamp_slot_utc<b)],d[d.timestamp_slot_utc>=b]

def metrics(task,y,p):
    if task=="pm25":
        return dict(mae=float(mean_absolute_error(y,p)),rmse=float(np.sqrt(mean_squared_error(y,p))),r2=float(r2_score(y,p)))
    return dict(accuracy=float(accuracy_score(y,p)),balanced_accuracy=float(balanced_accuracy_score(y,p)),macro_f1=float(f1_score(y,p,labels=[1,2,3],average="macro",zero_division=0)))

def model_set(task):
    if task=="pm25":
        return {"dummy":DummyRegressor(strategy="median"),"ridge":Ridge(alpha=1),"hist_gradient_boosting":HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=24,l2_regularization=1,random_state=42)}
    return {"dummy":DummyClassifier(strategy="most_frequent"),"logistic":LogisticRegression(max_iter=2000,class_weight="balanced",random_state=42),"hist_gradient_boosting":HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=20,l2_regularization=1,random_state=42)}

def run(raw, output, model_dir=None, source="private_collected"):
    d=prepare(raw)
    d["aqi_group"]=d.aqi.clip(upper=3).astype(int)
    tr,va,te=split_time(d)
    output.mkdir(parents=True,exist_ok=True)
    if model_dir: model_dir.mkdir(parents=True,exist_ok=True)
    rows=[]; final=[]; distributions=[]
    for name,s in [("train",tr),("validation",va),("test",te)]:
        distributions.append(dict(split=name,rows=len(s),start=str(s.timestamp_slot_utc.min()),end=str(s.timestamp_slot_utc.max()),**{f"aqi_group_{i}":int((s.aqi_group==i).sum()) for i in [1,2,3]}))
    for task,target,assisted in [("pm25","pm2_5",PM25),("aqi_group","aqi_group",AQI)]:
        for feature_name,cols in [("weather_only",WEATHER),("pollutant_assisted",assisted)]:
            trained={}
            for model_name,est in model_set(task).items():
                p=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),est)
                p.fit(tr[cols],tr[target])
                m=metrics(task,va[target],p.predict(va[cols]))
                rows.append(dict(task=task,features=feature_name,model=model_name,**m))
                trained[model_name]=(m,p)
            score="rmse" if task=="pm25" else "macro_f1"
            winner=min(trained,key=lambda key:trained[key][0][score] * (1 if task=="pm25" else -1))
            p=trained[winner][1]; trainval=pd.concat([tr,va]);p.fit(trainval[cols],trainval[target])
            pred=p.predict(te[cols]); m=metrics(task,te[target],pred)
            final.append(dict(task=task,features=feature_name,selected_on_validation=winner,**m))
            if task=="aqi_group":
                pd.DataFrame(confusion_matrix(te[target],pred,labels=[1,2,3]),index=[1,2,3],columns=[1,2,3]).to_csv(output/f"confusion_{feature_name}.csv")
            if model_dir and feature_name=="pollutant_assisted":
                name="best_pm25_regression_model.joblib" if task=="pm25" else "best_aqi_classification_model.joblib"
                joblib.dump(dict(model=p,features=cols,source=source,target=target,grouped=task!="pm25"),model_dir/name,compress=3)
    pd.DataFrame(distributions).to_csv(output/"split.csv",index=False)
    pd.DataFrame(rows).to_csv(output/"validation.csv",index=False)
    pd.DataFrame(final).to_csv(output/"test.csv",index=False)
    (output/"protocol.json").write_text(json.dumps(dict(source=source,split="global distinct UTC timestamps 60/20/20",rows=len(d),seed=42,aqi_group="1 / 2 / 3-5",selection="per task and feature set; min validation RMSE or max validation macro F1; refit train+validation"),indent=2))
    return pd.DataFrame(final)

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--input",type=Path); p.add_argument("--output",type=Path,default=ROOT/"reports"/"rerun");p.add_argument("--models",type=Path);a=p.parse_args()
    raw=pd.read_csv(a.input) if a.input else sample_data()
    print(run(raw,a.output,a.models,"private_collected" if a.input else "synthetic_demo").to_string(index=False))
