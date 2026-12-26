"""Score the development choice once on the previously reviewed later period."""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import optimize
from .context_sources import BASE
from .data import stamp
from .optimize import OUT, parts, candidates, combine, best_cut, quality
from .vintages import ORIGINS, STORE


def comparison(y,p,cut,reference,units):
    delta=((p>=cut)==y).astype(int)-((reference>=.5)==y).astype(int)
    _,ids=np.unique(units,return_inverse=True)
    n=np.bincount(ids)
    gains=np.bincount(ids,weights=delta)
    samples=np.random.default_rng(42).integers(len(n),size=(4000,len(n)))
    resampled=gains[samples].sum(axis=1)/n[samples].sum(axis=1)
    return dict(added_correct=int(delta.sum()),accuracy_difference=float(delta.mean()),
                interval=np.quantile(resampled,[.025,.975]).tolist(),groups=len(n))


def arrest_backtest(train,test):
    # Independent alternative target at force level. No individual arrest estimator.
    history=train.groupby(["force","period"]).arrest.agg(["size","sum"])
    by_force=history[history["size"]>=100].reset_index()
    errors=[]
    for (force,t),group in test.groupby(["force","period"]):
        earlier=by_force[by_force.force==force]
        yr=earlier[earlier.period==t-12]
        trailing=earlier[earlier.period>=train.period.max()-5]
        if len(yr)==1 and len(trailing)>=4 and len(group)>=100:
            actual=group.arrest.mean()
            errors.append([abs(actual-yr["sum"].sum()/yr["size"].sum()),
                           abs(actual-trailing["sum"].sum()/trailing["size"].sum())])
    return dict(n=len(errors),prior_year_mae=float(np.mean(errors,axis=0)[0]),
                frozen_trailing_mae=float(np.mean(errors,axis=0)[1]))


def confirm():
    plan=json.loads((OUT/"selection.json").read_text())
    if plan["source_hash"]!=sha256(Path(optimize.__file__).read_bytes()).hexdigest():
        raise ValueError("Tuning code changed")
    fit,cal,test=parts("2025-11","2026-02","2026-10",True)
    predictions=candidates(fit,cal,test,plan["tuned"])
    a,p=combine(predictions,plan["weights"])
    cut=best_cut(cal.action.to_numpy(),a) if plan["winner"].endswith("_cut") else .5
    y=test.action.to_numpy()
    baseline=predictions["base"][1]
    out=dict(choice=plan["winner"],weights=plan["weights"],
             counts=[len(fit),len(cal),len(test)],matched=int((test.district>=0).sum()),
             majority=quality(y,np.full(len(y),fit.action.mean()),.5),
             chosen=quality(y,p,cut),frozen_half=quality(y,p,.5),
             comparisons={key:quality(y,b,.5) for key,(_,b) in predictions.items()},
             paired={k:comparison(y,p,cut,baseline,test[k]) for k in ("period","force")},
             alternative=arrest_backtest(optimize.load_panel("2025-11"),test),
             months={},coverage={},snapshots={},sources=json.loads((BASE/"context.json").read_text())["sources"])
    for month in sorted(test.period.unique()):
        mask=(test.period==month).to_numpy()
        out["months"][stamp(month)]=dict(chosen=quality(y[mask],p[mask],cut),
                                       base=quality(y[mask],baseline[mask],.5))
    for name,mask in [("matched",test.district>=0),("unmatched",test.district<0)]:
        if mask.sum()>=100:
            out["coverage"][name]=quality(y[mask],p[mask],cut)
    for release in ORIGINS:
        doc=json.loads((STORE/release/"index.json").read_text())
        out["snapshots"][release]=dict(published=doc["published"],etag=doc["etag"],
            files=len(doc["records"]),changed=sum(not v["original"] for v in doc["records"]))
    (OUT/"comparison.json").write_text(json.dumps(out,indent=2,allow_nan=False))
    print(out["choice"],out["chosen"],out["paired"])


if __name__=="__main__":
    confirm()

