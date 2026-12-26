"""Expanding-window evaluation. Raw training and prediction arrays stay local."""
import gc
import numpy as np
from scipy.special import logit
from scipy.sparse import hstack
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.preprocessing import OneHotEncoder

from .data import TIME, Y, FORCE, OBJECT
from .features import LAG, design

CANDIDATES = ("constant", "force_object", "context", "calendar", "recent", "logistic",
              "catboost", "blend")
WINDOWS = (21, 27, 33)
FINAL = 37


def split(a, start, stop, excluded=None):
    time = a[:, TIME]
    fit = time < start-LAG-2
    calibrate = (time >= start-LAG-2) & (time <= start-LAG)
    evaluate = (time >= start) & (time < stop)
    if excluded is not None:
        held = np.isin(a[:, FORCE], excluded)
        fit &= ~held
        calibrate &= ~held
        evaluate &= held
    if not all(mask.any() for mask in (fit, calibrate, evaluate)):
        raise ValueError("Empty fitting, calibration or evaluation partition")
    return fit, calibrate, evaluate


def threshold(y, p):
    fpr, tpr, cuts = roc_curve(y, p, drop_intermediate=False)
    tp = tpr*y.sum()
    return float(cuts[np.argmax(2*tp/(y.sum()+tp+fpr*(len(y)-y.sum())))])


def score(y, p, cut=0.5):
    if not len(y) or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError("Invalid evaluation sample or probabilities")
    def confusion(c):
        pred = p >= c
        tp = int(y[pred].sum())
        fp = int(pred.sum())-tp
        fn = int(y.sum())-tp
        tn = len(y)-tp-fp-fn
        return dict(threshold=float(c), tn=tn, fp=fp, fn=fn, tp=tp,
                    precision=tp/max(1,tp+fp), recall=tp/max(1,tp+fn),
                    f1=2*tp/max(1,2*tp+fp+fn), accuracy=(tp+tn)/len(y))
    both = y.min()!=y.max()
    return dict(n=len(y), observed=float(y.mean()), estimate=float(p.mean()),
                auc=float(roc_auc_score(y,p)) if both else None,
                ap=float(average_precision_score(y,p)) if both else None,
                brier=float(np.square(p-y).mean()), default=confusion(0.5),
                calibrated_cut=confusion(cut))


def encoded(x, fit, predict, ncat):
    encoder = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)
    encoder.fit(x[fit,:ncat])
    def make(mask):
        return hstack([encoder.transform(x[mask,:ncat]), x[mask,ncat:]], format="csr")
    return make(fit), make(predict)


def raw_predictions(a, hist, name, fit, predict):
    y = a[fit,Y]
    if name == "constant":
        return np.full(predict.sum(), y.mean())
    if name == "force_object":
        k = a[:,FORCE].astype(int)*(int(a[:,OBJECT].max())+1)+a[:,OBJECT]
        size = int(k.max())+1
        rate = (np.bincount(k[fit], weights=y, minlength=size)+50*y.mean())/(
            np.bincount(k[fit], minlength=size)+50)
        return rate[k[predict]]
    x, ncat = design(a, hist, name)
    if name in ("logistic", "catboost"):
        # The linear model treats calendar categories as nominal as well.
        train, future = encoded(x, fit, predict, 7 if name=="logistic" else ncat)
        del x
        if name == "logistic":
            model = LogisticRegression(C=0.5, solver="lbfgs", max_iter=350, tol=0.00005)
        else:
            from catboost import CatBoostClassifier
            model = CatBoostClassifier(iterations=105, depth=6, learning_rate=0.1,
                l2_leaf_reg=6, random_seed=42, thread_count=3, allow_writing_files=False,
                verbose=False, border_count=64)
    else:
        smooth = name=="calendar"
        model = HistGradientBoostingClassifier(
            categorical_features=list(range(ncat)), max_iter=105 if smooth else 75,
            max_leaf_nodes=15 if smooth else 23, min_samples_leaf=250 if smooth else 100,
            l2_regularization=15 if smooth else 5, early_stopping=False, random_state=42)
        train, future = x[fit], x[predict]
        del x
    model.fit(train, y)
    if list(model.classes_) != [0,1]:
        raise ValueError("Unexpected class order")
    return model.predict_proba(future)[:,1]


def evaluate(a, hist, masks, names):
    fit, cal, test = masks
    predict = cal | test
    ycal, y = a[cal,Y], a[test,Y]
    if set(np.unique(ycal)) != {0,1}:
        raise ValueError("Calibration requires two classes")
    results, probabilities = {}, {}
    sources = ("context", "calendar", "recent")
    cache = {}
    for name in names:
        if name == "blend":
            p = np.mean([cache[s] for s in sources], axis=0)
        else:
            p = raw_predictions(a, hist, name, fit, predict)
        if name in sources:
            cache[name] = p
        options = {name:p}
        if name not in ("constant","force_object","leak_check"):
            z = logit(np.clip(p,1e-6,1-1e-6))[:,None]
            scaler = LogisticRegression(C=5).fit(z[cal[predict]], ycal)
            if scaler.coef_[0,0] <= 0:
                raise ValueError("Probability direction failed calibration check")
            options[name+"_platt"] = scaler.predict_proba(z)[:,1]
        for key, pred in options.items():
            cut = threshold(ycal, pred[cal[predict]])
            probabilities[key] = pred[test[predict]]
            results[key] = score(y, probabilities[key], cut)
        print(name, "Brier", round(results[name]["brier"],6),
              "AP", results[name]["ap"], flush=True)
        gc.collect()
    return results, probabilities


def select(folds):
    # Never select on the extension. Require both metrics to improve in >=2 folds
    # and on average versus the uncalibrated context model.
    means = {}
    for name in folds[0]:
        brier = np.mean([f[name]["brier"] for f in folds])
        ap = np.mean([f[name]["ap"] for f in folds])
        wins = sum(f[name]["brier"] < f["context"]["brier"] and
                   f[name]["ap"] >= f["context"]["ap"]-1e-9 for f in folds)
        means[name] = dict(brier=float(brier), ap=float(ap), joint_wins=wins)
    base = means["context"]
    eligible = [k for k,v in means.items() if v["brier"] < base["brier"] and
                v["ap"] >= base["ap"]-1e-9 and v["joint_wins"]>=2]
    return min(eligible, key=lambda k:means[k]["brier"], default="context"), means

