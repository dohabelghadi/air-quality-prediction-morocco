"""Render repository architecture and experimental result figures."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]; DEST=ROOT/"docs"
DEST.mkdir(exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":12})
fig,ax=plt.subplots(figsize=(18,14));fig.patch.set_facecolor("#f8fafc");ax.set_xlim(0,18);ax.set_ylim(-2.0,12);ax.axis("off")
ink="#18334c"; muted="#49647c"; blue="#dceafa"; teal="#def2eb"; amber="#fdefd7"; purple="#ece8f8"
def box(x,y,w,h,title,lines,color):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.025,rounding_size=.09",facecolor=color,edgecolor="#c4d1df",linewidth=1.2))
    ax.text(x+.18,y+h-.20,title,color=ink,fontsize=13.4,weight="bold",va="top")
    ax.text(x+.18,y+h-.55,lines,color=muted,fontsize=11.1,va="top",linespacing=1.45)
def arrow(x,y,u,v,color="#6c8aa4"):
    ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle="-|>",mutation_scale=13,linewidth=1.5,color=color,shrinkA=2,shrinkB=2))
def section(y,title,sub):
    ax.text(.55,y,title,fontsize=13,weight="bold",color="#216a9e",va="center")
    ax.text(3.3,y,sub,fontsize=10.9,color=muted,va="center")
ax.text(.55,11.62,"AirSense MA",fontsize=27,weight="bold",color=ink,va="top")
ax.text(.57,10.93,"Data engineering · centralized & federated learning · same-time estimation",fontsize=12.8,color=muted)
ax.text(17.45,11.56,"DOHA BELGHADI",fontsize=12,ha="right",weight="bold",color="#216a9e")
ax.text(17.45,11.21,"PORTFOLIO ARCHITECTURE",fontsize=9.8,ha="right",color=muted)
section(10.53,"01   INGESTION","Public code; authorized provider rows stay local. Demo is fictional.")
box(.55,8.98,4.05,1.20,"OpenWeather endpoints","Weather + air pollution\n10 configured Moroccan cities",blue)
box(5.05,8.98,4.05,1.20,"Collection & validation","UTC slot · deduplicate by city/time\nValidate targets; retain IDs",blue)
box(9.55,8.98,3.8,1.20,"Local dataset","6,020 records · 26 raw fields\nCSV + private raw JSON logs",blue)
box(13.8,8.98,3.65,1.20,"Offline generator","Deterministic synthetic fixtures\nNo API credentials required",purple)
arrow(4.6,9.58,5.05,9.58);arrow(9.1,9.58,9.55,9.58)
section(8.54,"02   MODELING","Shared transformation code and ordered feature contract across runs and app.")
box(.55,6.91,5.05,1.20,"Feature engineering","UTC cyclical time · wind · ratios · log transforms\n16 weather / 29 PM2.5 / 33 AQI features",teal)
box(6.05,6.91,5.05,1.20,"Chronological split","3,590 train · 1,210 validation · 1,220 test\nSame UTC cutoffs for every city",teal)
box(11.55,6.91,5.90,1.20,"Target contract","PM2.5: exclude target and its derivatives\nGrouped AQI: 1 / 2 / 3–5; same-time pollutants",teal)
# routing local data and demo data into feature stage
ax.plot([11.45,11.45,3.07],[8.98,8.78,8.78],color="#6c8aa4",lw=1.3);arrow(3.07,8.78,3.07,8.12)
ax.plot([15.6,15.6,11.45],[8.98,8.78,8.78],color="#8b77b9",lw=1.3)
arrow(5.60,7.51,6.05,7.51);arrow(11.1,7.51,11.55,7.51)
box(.55,4.94,8.15,1.41,"Centralized training & validation selection","Dummy / Ridge or logistic / histogram gradient boosting\nSelect by validation RMSE or macro-F1; refit train + validation\nEvaluate fixed test period → aggregate tables, trusted local model files",teal)
box(9.15,4.94,8.30,1.41,"Flower FedAvg experiment · 10 process clients","Each city trains linear regression / weighted softmax on its partition\nShared train-only imputer/scaler and label mapping; 30 fixed rounds\nServer distributes arrays → sample-weighted mean → global holdout metrics",amber)
arrow(8.57,6.91,4.62,6.35);arrow(8.57,6.91,13.3,6.35)
section(4.45,"03   SERVING","")
ax.text(7.33,4.45,"Local Flask prototype. Flower is evaluated separately.",fontsize=10.9,color=muted,va="center")
box(.55,2.80,4.05,1.22,"Demo / live input","Demo: fictional sample & models\nLive: authorized API + local artifacts",purple)
box(5.05,2.80,4.05,1.22,"Flask model hub","Shared features; ordered columns\nPM2.5 regression + AQI group",teal)
box(9.55,2.80,3.8,1.22,"SQLite history","Separate demo/live stores\nPer-account observations",blue)
box(13.8,2.80,3.65,1.22,"Web interface","Dashboard · estimates · statistics\nJSON endpoint + CSV export",blue)
arrow(4.6,3.41,5.05,3.41);arrow(9.1,3.41,9.55,3.41);arrow(13.35,3.41,13.8,3.41)
ax.plot([4.62,4.62,7.07],[4.94,4.72,4.72],color="#2e8d70",linewidth=1.4);arrow(7.07,4.72,7.07,4.02,"#2e8d70")
box(.55,-1.06,8.15,1.25,"Quality & reproducibility","10 automated checks · GitHub Actions definition · pinned Python environment\nOriginal random-split evidence stored separately from chronological reruns",blue)
box(9.15,-1.06,8.3,1.25,"Interpretation & boundaries","Same-time inference, not forecasting; AQI derived from pollutant information\nShared-data FL simulation, not privacy-preserving production deployment",amber)
section(2.44,"04   HISTORICAL","Read-only analytics from the real collection; no demo/live SQLite writes.")
box(.55,.86,5.1,1.22,"Original study data","Public: daily-city aggregate of 6,020 records\nLocal: optional authorized source CSV",blue)
box(6.10,.86,5.3,1.22,"Historical analytics","City/date filters · weighted daily means\nAQI distribution · optional detailed records",teal)
box(11.85,.86,5.60,1.22,"Historical Data page","PM2.5/PM10 trends · city summaries\nSaved chronological study scores (fixed test)",blue)
arrow(5.65,1.47,6.10,1.47);arrow(11.4,1.47,11.85,1.47)
ax.text(.55,-1.56,"Source: repository implementation and verified run artifacts  |  December 2026",fontsize=10,color=muted)
fig.savefig(DEST/"architecture.png",dpi=180,bbox_inches="tight",pad_inches=.22,facecolor=fig.get_facecolor());plt.close(fig)

test=pd.read_csv(ROOT/"reports/chronological/test.csv")
flr=pd.read_csv(ROOT/"reports/federated_chronological/pm25_history.csv")
flc=pd.read_csv(ROOT/"reports/federated_chronological/aqi_group_history.csv")
fig,axes=plt.subplots(1,2,figsize=(13,5.4));fig.patch.set_facecolor("white")
labels=["Weather only\nCentralized","Pollutant-assisted\nCentralized","Pollutant-assisted\nFlower (linear)"]
for ax,task,metric,fl,title in [(axes[0],"pm25","r2",flr,"PM2.5 · R²"),(axes[1],"aqi_group","macro_f1",flc,"Grouped AQI · macro F1")]:
    vals=list(test[test.task==task][metric])+[fl.iloc[-1][metric]]
    bars=ax.bar(range(3),vals,color=["#9caec0","#167c80","#d99237"],width=.58)
    ax.axhline(0,color="#8192a3",lw=.8);ax.set_ylim(-.18 if task=="pm25" else 0,1.12)
    ax.set_xticks(range(3),labels,fontsize=9.5);ax.set_title(title,weight="bold",loc="left",color=ink)
    ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
    for r,v in zip(bars,vals):ax.text(r.get_x()+r.get_width()/2,v+(.03 if v>=0 else -.04),f"{v:.3f}",ha="center",va="bottom" if v>=0 else "top",weight="bold",color=ink)
    for side in ["top","right"]:ax.spines[side].set_visible(False)
fig.suptitle("Chronological holdout · 1,220 observations",fontsize=16,weight="bold",x=.05,ha="left",color=ink)
fig.text(.05,.02,"Fixed final Flower round (30); model families differ. Grouped AQI uses 1 / 2 / 3–5. Higher is better.",fontsize=10,color=muted)
fig.tight_layout(rect=[.03,.07,1,.91]);fig.savefig(DEST/"chronological_results.png",dpi=180,bbox_inches="tight");plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(12,4))
axes[0].plot(flr["round"],flr["rmse"],color="#167c80",lw=2);axes[0].set(title="PM2.5 · RMSE (µg/m³)",xlabel="Flower round",ylabel="RMSE")
axes[1].plot(flc["round"],flc["macro_f1"],label="Macro F1",color="#167c80",lw=2);axes[1].plot(flc["round"],flc["balanced_accuracy"],label="Balanced accuracy",color="#d99237",lw=2);axes[1].set(title="Grouped AQI · class-balanced metrics",xlabel="Flower round",ylabel="Score",ylim=(0,1));axes[1].legend(frameon=False)
for ax in axes:ax.grid(alpha=.2);ax.spines[["top","right"]].set_visible(False)
fig.suptitle("FedAvg convergence · chronological fixed holdout",weight="bold");fig.tight_layout();fig.savefig(DEST/"flower_convergence.png",dpi=180,bbox_inches="tight");plt.close(fig)
