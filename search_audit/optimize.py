"""Pre-release tuning with fixed police snapshots. No later labels enter model selection."""
import gc
import json
from pathlib import Path
from hashlib import sha256
import numpy as np
import lightgbm as lgb
from scipy.special import logit
from scipy.stats import norm, qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

from .context_data import load_panel, BASIC, CALENDAR, PLACE, TOKENS, PANELS
from .data import ROOT, month_id
from .vintages import ORIGINS

OUT=ROOT/"reports"/"optimization"
VIEWS={"base":BASIC,"calendar":BASIC+CALENDAR,"district":BASIC+CALENDAR+["district"],
       "census":BASIC+CALENDAR+PLACE}
# Outcome and arrest are targets only. No raw coordinates, protected fields or outcome history.
VERSIONS=[("2025-01","2025-07","2025-08"),("2025-06","2025-09","2025-11")]
CUTS=np.round(np.arange(.38,.651,.005),3)
DEFAULT=dict(n_estimators=105,learning_rate=.065,num_leaves=23,min_child_samples=220,reg_lambda=10.)


def parts(release,start,end,final=False):
    if ORIGINS[release]!=start:
        raise ValueError("Unregistered evaluation date")
    raw=load_panel(release)
    last=month_id(release)
    if int(raw.period.max())>last:
        raise ValueError("Future record in fit panel")
    fit=raw[raw.period<=last-3]
    cal=raw[raw.period>last-3]
    future=load_panel("evaluation" if final else "2025-11")
    evaluation=future[future.period.between(month_id(start),month_id(end))]
    if not fit.period.max()<cal.period.min()<=cal.period.max()<evaluation.period.min():
        raise ValueError("Overlap")
    return fit,cal,evaluation


def fit_predict(fit,cal,test,view,params):
    fields=VIEWS[view]
    cats=[fields.index(k) for k in TOKENS if k in fields]
    def matrix(df):
        x=df[fields].to_numpy(dtype=np.float32,copy=True)
        for i in cats:
            x[~np.isin(x[:,i],vocab[i]),i]=-1
        return x
    vocab={i:np.unique(fit[fields[i]]) for i in cats}
    m=lgb.LGBMClassifier(**params,objective="binary",n_jobs=3,verbosity=-1,random_state=42,
         deterministic=True,force_col_wise=True,max_bin=63,cat_smooth=30,cat_l2=25)
    m.fit(matrix(fit),fit.action.to_numpy(),categorical_feature=cats)
    # Use the fitted booster directly to preserve positional feature order.
    p=m.booster_.predict(matrix(cal),num_threads=3)
    q=m.booster_.predict(matrix(test),num_threads=3)
    del m
    gc.collect()
    return p,q


def calibrate(y,probs):
    def z(p):
        return logit(np.clip(p,1e-6,1-1e-6))[:,None]
    a,b=probs
    lr=LogisticRegression(C=10).fit(z(a),y)
    if lr.coef_[0,0]<=0:
        raise ValueError("Reversed probability direction")
    return tuple(lr.predict_proba(z(v))[:,1] for v in [a,b])


def best_cut(y,p):
    # Coarse threshold grid and conservative tie break, using calibration data only.
    order=np.argsort(p)
    pos=np.r_[0,np.cumsum(y[order],dtype=int)]
    k=np.searchsorted(p[order],CUTS)
    correct=k+pos[-1]-2*pos[k]
    ties=np.flatnonzero(correct==correct.max())
    return float(CUTS[ties[np.argmin(abs(CUTS[ties]-.5))]])


def quality(y,p,t):
    yes=p>=t
    tp=int(y[yes].sum())
    fp=int(yes.sum())-tp
    fn=int(y.sum())-tp
    tn=len(y)-tp-fp-fn
    return dict(n=len(y),accuracy=(tp+tn)/len(y),recall=tp/max(1,tp+fn),
        precision=tp/max(1,tp+fp),f1=2*tp/max(1,2*tp+fn+fp),tn=tn,fp=fp,fn=fn,tp=tp,
        cutoff=float(t),auc=float(roc_auc_score(y,p)),ap=float(average_precision_score(y,p)),
        brier=float(np.mean((y-p)**2)),balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2)


def params(u):
    return dict(n_estimators=int(60+u[0]*115),learning_rate=float(.035+u[1]*.09),
                num_leaves=int(10+u[2]*37),min_child_samples=int(80+u[3]*550),
                reg_lambda=float(1+u[4]*39))


def search():
    # Low-discrepancy seed designs, followed by Gaussian-process expected improvement.
    fit,cal,dev=parts(*VERSIONS[0])
    fit=fit.sample(n=min(220000,len(fit)),random_state=42)
    choices=qmc.Sobol(5,scramble=True,seed=33).random_base2(9)
    x,objective,trials=[],[],[]
    for i in range(12):
        if i<5:
            u=choices[i]
        else:
            gp=GaussianProcessRegressor(kernel=Matern(.45,nu=2.5),optimizer=None,
                                        alpha=.025,normalize_y=True).fit(x,objective)
            mu,std=gp.predict(choices,return_std=True)
            gain=mu-max(objective)
            z=gain/np.maximum(std,1e-8)
            ei=gain*norm.cdf(z)+std*norm.pdf(z)
            ei[np.array([np.any(np.all(np.isclose(x,c),axis=1)) for c in choices])]=-np.inf
            u=choices[ei.argmax()]
        settings=params(u)
        a,b=calibrate(cal.action,fit_predict(fit,cal,dev,"census",settings))
        stats=quality(dev.action.to_numpy(),b,best_cut(cal.action.to_numpy(),a))
        x.append(u)
        objective.append(stats["accuracy"]-.25*stats["brier"]+.05*stats["ap"])
        trials.append(dict(settings=settings,metrics=stats))
        print("trial",i+1,round(stats["accuracy"],6),flush=True)
    return trials[int(np.argmax(objective))]["settings"],trials


def candidates(fit,cal,dev,tuned):
    predictions={}
    for key in ["base","calendar","district","census","tuned"]:
        view=key if key!="tuned" else "census"
        raw=fit_predict(fit,cal,dev,view,tuned if key=="tuned" else DEFAULT)
        predictions[key]=calibrate(cal.action,raw)
        print("Fit",key,flush=True)
    return predictions


def options():
    weights={}
    for i,name in enumerate(["base","calendar","district","census","tuned"]):
        weights[name]=np.eye(5)[i]
    for i in range(1,5):
        for j in range(i):
            for k in [.25,.5,.75]:
                weights[f"mix_{i}_{j}_{k}"]=np.eye(5)[i]*k+np.eye(5)[j]*(1-k)
    weights["full_mean"]=np.full(5,.2)
    return weights


def combine(pred,w):
    return tuple(sum(value[j]*coef for value,coef in zip(pred.values(),w) if coef)
                 for j in range(2))


def develop():
    OUT.mkdir(parents=True,exist_ok=True)
    tuned,trials=search()
    folds=[]
    for version in VERSIONS:
        print("Selection window",version,flush=True)
        fit,cal,dev=parts(*version)
        pred=candidates(fit,cal,dev,tuned)
        stats={}
        for k,w in options().items():
            a,b=combine(pred,w)
            cut=best_cut(cal.action.to_numpy(),a)
            # Compare the fixed and validation-optimised operating points.
            for suffix,c in [("",.5),("_cut",cut)]:
                stats[k+suffix]=quality(dev.action.to_numpy(),b,c)
        folds.append(stats)
        del fit,cal,dev,pred
    summary={k:{m:float(np.mean([s[k][m] for s in folds]))
            for m in ("accuracy","recall","brier","ap","auc")} for k in folds[0]}
    ref=summary["base"]
    eligible=[k for k,r in summary.items() if r["brier"]<=ref["brier"]+.0001
              and r["ap"]>=ref["ap"]-.0005 and r["recall"]>=ref["recall"]*.8]
    winner=max(eligible,key=lambda k:(summary[k]["accuracy"],-summary[k]["brier"]))
    plan=dict(winner=winner,weights=options()[winner.removesuffix("_cut")].tolist(),
              tuned=tuned,trials=trials,folds=folds,summary=summary,
              source_hash=sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/"selection.json").write_text(json.dumps(plan,indent=2,allow_nan=False))
    print(winner,summary[winner],flush=True)


if __name__=="__main__":
    develop()

