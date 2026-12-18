"""Leakage-aware, month-held-out purchasing conversion study."""
from pathlib import Path
import argparse,json,hashlib,platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,OneHotEncoder,FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.metrics import (roc_auc_score,average_precision_score,log_loss,brier_score_loss,
 precision_score,recall_score,f1_score,balanced_accuracy_score,precision_recall_curve,roc_curve)
from sklearn.inspection import permutation_importance
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED=20261218
MONTHS=["Jan","Feb","Mar","Apr","May","June","Jul","Aug","Sep","Oct","Nov","Dec"]
TRAIN=["Feb","Mar","May","June","Jul"];VALID=["Aug","Sep"];TEST=["Oct","Nov","Dec"]
COUNTS=["Administrative","Administrative_Duration","Informational","Informational_Duration","ProductRelated","ProductRelated_Duration"]
CONTEXT=["OperatingSystems","Browser","Region","TrafficType","VisitorType","Weekend"]
RATE=["BounceRates","ExitRates","PageValues"]
FEATURES={"behavior_context":COUNTS+["SpecialDay"]+CONTEXT,
          "no_pagevalue":COUNTS+["SpecialDay"]+CONTEXT+["BounceRates","ExitRates"],
          "full_analytics":COUNTS+["SpecialDay"]+CONTEXT+RATE}
LABELS={"behavior_context":"Behavior & context","no_pagevalue":"Without PageValues","full_analytics":"Full analytics"}

def audit_data(path):
    df=pd.read_csv(path)
    expected=set(FEATURES["full_analytics"]+["Month","Revenue"])
    if set(df.columns)!=expected:raise ValueError("Unexpected data columns")
    if df.isna().any().any():raise ValueError("Missing values")
    if not set(df.Revenue.unique())=={True,False}:raise ValueError("Revenue must be Boolean")
    if not set(df.Month).issubset(set(TRAIN+VALID+TEST)):raise ValueError("Unexpected months; revise split explicitly")
    if not np.isfinite(df[COUNTS+RATE+["SpecialDay"]]).all().all() or (df[COUNTS+RATE+["SpecialDay"]]<0).any().any():raise ValueError("Invalid behavioral values")
    return df

def split_data(df):
    parts=[df.index[df.Month.isin(m)].to_numpy() for m in [TRAIN,VALID,TEST]]
    if sum(map(len,parts))!=len(df) or len(np.unique(np.concatenate(parts)))!=len(df):raise AssertionError("Invalid split")
    return parts

def model_factory(name,features):
    cats=[c for c in CONTEXT if c in features]
    counts=[c for c in COUNTS if c in features]
    other=[c for c in features if c not in cats+counts]
    prep=ColumnTransformer([("log_counts",Pipeline([("log",FunctionTransformer(np.log1p)),("scale",StandardScaler())]),counts),
                            ("numeric",StandardScaler(),other),
                            ("categorical",OneHotEncoder(handle_unknown="ignore",sparse_output=False),cats)])
    if name=="Logistic regression":model=LogisticRegression(C=1,max_iter=2000,random_state=SEED)
    elif name=="Random forest":model=RandomForestClassifier(n_estimators=220,min_samples_leaf=12,max_features="sqrt",random_state=SEED,n_jobs=1)
    elif name=="Gradient boosting":model=HistGradientBoostingClassifier(max_iter=150,learning_rate=.07,max_leaf_nodes=15,l2_regularization=1,early_stopping=False,random_state=SEED)
    else:raise ValueError(name)
    return Pipeline([("prepare",prep),("model",model)])

def threshold_f1(y,p):
    precision,recall,threshold=precision_recall_curve(y,p)
    score=np.divide(2*precision[:-1]*recall[:-1],precision[:-1]+recall[:-1],out=np.zeros_like(threshold),where=(precision[:-1]+recall[:-1])>0)
    return float(threshold[np.argmax(score)])

def calibration(y,p,bins=10):
    ix=np.minimum((np.asarray(p)*bins).astype(int),bins-1);rows=[]
    for j in range(bins):
        idx=ix==j
        if idx.any():rows.append(dict(bin=j,n=int(idx.sum()),mean_probability=float(np.mean(p[idx])),actual_rate=float(np.mean(y[idx]))))
    return rows

def evaluate(y,p,threshold):
    p=np.clip(np.asarray(p),1e-10,1-1e-10);pred=p>=threshold
    cal=calibration(y,p)
    return dict(n=len(y),positives=int(np.sum(y)),prevalence=float(np.mean(y)),roc_auc=roc_auc_score(y,p),average_precision=average_precision_score(y,p),brier=brier_score_loss(y,p),log_loss=log_loss(y,p,labels=[0,1]),ece=sum(x["n"]*abs(x["actual_rate"]-x["mean_probability"]) for x in cal)/len(y),threshold=threshold,precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0),f1=f1_score(y,pred,zero_division=0),balanced_accuracy=balanced_accuracy_score(y,pred))

def top_k(y,p,fraction):
    k=max(1,int(np.ceil(fraction*len(y))))
    order=np.argsort(-p,kind="stable")[:k];hits=int(y[order].sum())
    return dict(fraction=fraction,k=k,conversions=hits,precision=hits/k,capture=hits/y.sum(),lift=(hits/k)/y.mean())

def bootstrap(y,p1,p2,months,reps=600):
    """Within-month paired session bootstrap, conditional on observed test months."""
    rng=np.random.default_rng(SEED+31)
    groups=[np.flatnonzero(months==m) for m in np.unique(months)]
    vals=[]
    for _ in range(reps):
        ix=np.concatenate([rng.choice(g,size=len(g),replace=True) for g in groups])
        a,b,yb=p1[ix],p2[ix],y[ix]
        vals.append([average_precision_score(yb,a)-average_precision_score(yb,b),roc_auc_score(yb,a)-roc_auc_score(yb,b),brier_score_loss(yb,a)-brier_score_loss(yb,b)])
    return [{"metric":m,"point":float(fn(y,p1)-fn(y,p2)),"lower":float(np.quantile(np.array(vals)[:,i],.025)),"upper":float(np.quantile(np.array(vals)[:,i],.975)),"replications":reps} for i,(m,fn) in enumerate([("average_precision",average_precision_score),("roc_auc",roc_auc_score),("brier",brier_score_loss)])]

def figures(out,month,metrics,cal,cap,ytest,preds,selected):
    colors=["#537494","#9273a5","#568077"]
    m=month.sort_values("month_order")
    fig,ax=plt.subplots(figsize=(10,4.7),layout="constrained");ax.bar(m.Month,m.rate*100,color=["#688f91" if x in TRAIN else "#b69c71" if x in VALID else "#8d749f" for x in m.Month]);ax.set(ylabel="Conversion rate (%)",title="Observed monthly conversion rate • train / validation / holdout");ax.grid(axis="y",alpha=.2);fig.savefig(out/"monthly_conversion.png",dpi=160);plt.close(fig)
    d=metrics[(metrics.scope=="test")&(metrics.feature_set!="baseline")]
    fig,ax=plt.subplots(figsize=(10,4.7),layout="constrained");d.pivot(index="model",columns="feature_set",values="average_precision").reindex(columns=list(FEATURES)).rename(columns=LABELS).plot.bar(ax=ax,color=colors);ax.set(ylabel="Average precision",xlabel="",title="Final held-out months • feature availability comparison");ax.tick_params(axis="x",rotation=0);ax.axhline(ytest.mean(),color=".4",ls="--",lw=1,label="Prevalence");ax.legend(fontsize=8);fig.savefig(out/"feature_ablation.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,5),layout="constrained")
    for fs,c in zip(FEATURES,colors):
        p=preds[(fs,selected)]
        rec,pre,_=precision_recall_curve(ytest,p)[1],precision_recall_curve(ytest,p)[0],None
        axes[0].plot(rec,pre,color=c,label=LABELS[fs]);q=cal[(cal.model==selected)&(cal.feature_set==fs)]
        axes[1].plot(q.mean_probability,q.actual_rate,"o-",color=c,label=LABELS[fs],ms=4)
    axes[0].axhline(ytest.mean(),ls="--",color=".6");axes[0].set(xlabel="Recall",ylabel="Precision",title="Precision–recall on holdout",xlim=(0,1),ylim=(0,1.02));axes[0].legend(fontsize=8)
    axes[1].plot([0,1],[0,1],ls="--",color=".6");axes[1].set(xlabel="Mean forecast probability",ylabel="Observed conversion fraction",title="Reliability diagram",xlim=(0,1),ylim=(0,1));fig.savefig(out/"precision_calibration.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5),layout="constrained")
    for fs,c in zip(FEATURES,colors):
        q=cap[(cap.model==selected)&(cap.feature_set==fs)]
        ax.plot(q.fraction*100,q.capture*100,"o-",color=c,label=LABELS[fs])
    ax.plot([0,50],[0,50],ls="--",color=".6",label="Random ranking (expectation)");ax.set(xlabel="Percent of sessions selected",ylabel="Percent of converted sessions captured",title="Capacity-constrained ranking (descriptive)");ax.legend(fontsize=8);fig.savefig(out/"capacity_capture.png",dpi=160);plt.close(fig)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--input",default="data/online_shoppers_intention.csv");parser.add_argument("--out",default="results");parser.add_argument("--bootstrap",type=int,default=600);a=parser.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);df=audit_data(a.input);train,val,test=split_data(df)
    y=df.Revenue.astype(int).to_numpy();yt=y[test];yv=y[val]
    print("Data",df.shape,"splits",len(train),len(val),len(test),flush=True)
    month=df.groupby("Month").Revenue.agg(n="size",positives="sum",rate="mean").reset_index();month["month_order"]=month.Month.map({m:i for i,m in enumerate(MONTHS)});month["split"]=month.Month.map({**dict.fromkeys(TRAIN,"train"),**dict.fromkeys(VALID,"validation"),**dict.fromkeys(TEST,"test")});month.sort_values("month_order").to_csv(out/"monthly_statistics.csv",index=False)
    methods=["Logistic regression","Random forest","Gradient boosting"]
    metrics=[];cal=[];cap=[];month_metrics=[];preds={};val_preds={};fitted={}
    for fs,cols in FEATURES.items():
        for m in methods:
            print(fs,m,flush=True)
            model=model_factory(m,cols);model.fit(df.iloc[train][cols],y[train]);pv=model.predict_proba(df.iloc[val][cols])[:,1];pt=model.predict_proba(df.iloc[test][cols])[:,1]
            th=threshold_f1(yv,pv);preds[fs,m]=pt;val_preds[fs,m]=pv;fitted[fs,m]=model
            for scope,yy,pp in [("validation",yv,pv),("test",yt,pt)]:metrics.append(dict(feature_set=fs,model=m,scope=scope,**evaluate(yy,pp,th)))
            for c in calibration(yt,pt):cal.append(dict(feature_set=fs,model=m,**c))
            for f in [.05,.10,.15,.20,.30,.50]:cap.append(dict(feature_set=fs,model=m,**top_k(yt,pt,f)))
            for mon in TEST:
                mask=df.iloc[test].Month.to_numpy()==mon
                month_metrics.append(dict(feature_set=fs,model=m,month=mon,**evaluate(yt[mask],pt[mask],th)))
    base=y[train].mean()
    for scope,yy in [("validation",yv),("test",yt)]:
        metrics.append(dict(feature_set="baseline",model="Training prevalence",scope=scope,**evaluate(yy,np.repeat(base,len(yy)),.5)))
    metrics=pd.DataFrame(metrics);cal=pd.DataFrame(cal);cap=pd.DataFrame(cap)
    selected=metrics[(metrics.scope=="validation")&(metrics.feature_set=="behavior_context")].sort_values(["average_precision","brier"],ascending=[False,True]).iloc[0].model
    print("Selected using validation AP:",selected,flush=True)
    comparison=pd.DataFrame(bootstrap(yt,preds[("full_analytics",selected)],preds[("behavior_context",selected)],df.iloc[test].Month.to_numpy(),a.bootstrap))
    comparison["contrast"]="full_analytics minus behavior_context";comparison["model"]=selected
    perm=permutation_importance(fitted["behavior_context",selected],df.iloc[test][FEATURES["behavior_context"]],yt,scoring="average_precision",n_repeats=12,random_state=SEED,n_jobs=1)
    imp=pd.DataFrame({"feature":FEATURES["behavior_context"],"mean_ap_decrease":perm.importances_mean,"sd_across_permutations":perm.importances_std}).sort_values("mean_ap_decrease",ascending=False)
    # Test predictions are derived from an openly licensed dataset; no customer identifiers.
    pred=pd.DataFrame({"row_index":test,"month":df.iloc[test].Month.to_numpy(),"converted":yt})
    for fs in FEATURES:
        for method in methods:pred[f"{fs}__{method}"]=preds[fs,method]
    for name,t in [("metrics",metrics),("calibration",cal),("capacity_capture",cap),("month_test_metrics",pd.DataFrame(month_metrics)),("paired_bootstrap",comparison),("permutation_importance",imp),("test_predictions",pred)]:t.to_csv(out/(name+".csv"),index=False)
    meta=dict(study="E-commerce conversion under month-held-out validation",data_source="Sakar & Kastro (2018), UCI dataset 468, CC BY 4.0",data_sha256=hashlib.sha256(Path(a.input).read_bytes()).hexdigest(),n=len(df),positives=int(y.sum()),prevalence=float(y.mean()),duplicate_complete_feature_label_rows=int(df.duplicated().sum()),missing=int(df.isna().sum().sum()),train_n=len(train),validation_n=len(val),test_n=len(test),train_positive=int(y[train].sum()),validation_positive=int(yv.sum()),test_positive=int(yt.sum()),train_months=TRAIN,validation_months=VALID,test_months=TEST,selected_model=selected,selection_rule="maximum validation average precision within behavior_context; ties lower Brier",seed=SEED,versions=dict(python=platform.python_version(),pandas=pd.__version__,numpy=np.__version__,sklearn=sklearn.__version__))
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    figures(out,month,metrics,cal,cap,yt,preds,selected)
    print("Complete",out,flush=True)
if __name__=="__main__":main()
