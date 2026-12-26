"""Suppressed monthly rates, reporting flags and delayed rolling forecasts."""
from collections import defaultdict
import numpy as np

from .data import month_id, stamp
from .features import LAG
from .models import FINAL

MIN_COUNT = 100


def wilson(positive, n):
    z = 1.96
    p = positive/n
    center = (p+z*z/(2*n))/(1+z*z/n)
    radius = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [max(0.,float(center-radius)),min(1.,float(center+radius))]


def monthly(files):
    visible = {}
    for f in files:
        t = month_id(f["month"])
        n = f["rows"]-f["missing"]
        flags = []
        if f["missing"] >= 0.1*max(1,f["rows"]):
            flags.append("High missingness")
        if n < MIN_COUNT:
            flags.append("Small sample")
        elif f["positive"] in (0,n):
            flags.append("Single outcome class")
        if f["repeats"] >= 0.1*max(1,f["rows"]):
            flags.append("Frequent repeats")
        details = dict(flags=flags)
        if f["rows"] >= MIN_COUNT:
            details.update(rows=f["rows"], missing=f["missing"], repeats=f["repeats"])
        if n >= MIN_COUNT:
            details.update(n=n, observed=f["positive"]/n, interval=wilson(f["positive"],n))
        visible[(t,f["force"])] = details
    return visible


def forecast(cells, force, t):
    # Only published history is used. The target and months t-1, t-2 never enter.
    def get(s):
        return cells.get((s,force),{})
    prev = get(t-LAG)
    seasonal = get(t-12)
    recent = [get(t-LAG-j) for j in range(6)]
    sample = [c for c in recent if "n" in c]
    if "n" not in prev or "n" not in seasonal or len(sample)<4:
        return None
    trailing = sum(c["observed"]*c["n"] for c in sample)/sum(c["n"] for c in sample)
    return dict(latest=prev["observed"], seasonal=seasonal["observed"], trailing=trailing,
                blend=0.65*trailing+0.25*prev["observed"]+0.10*seasonal["observed"])


def backtest(cells):
    errors = {"development":defaultdict(list), "extension":defaultdict(list)}
    for (t,force), cell in sorted(cells.items()):
        estimates = forecast(cells,force,t)
        if not estimates or "n" not in cell:
            continue
        cell["forecast"] = estimates
        phase = "development" if t<FINAL else "extension"
        for name,value in estimates.items():
            errors[phase][name].append(value-cell["observed"])
    metrics = {phase:{k:dict(n=len(v),mae=float(np.abs(v).mean()),
                              rmse=float(np.sqrt(np.square(v).mean()))) for k,v in group.items()}
               for phase,group in errors.items()}
    dev = metrics["development"]
    if not dev:
        raise ValueError("Not enough complete force histories for forecast evaluation")
    metrics["selected"] = min(dev, key=lambda key:dev[key]["mae"])
    return metrics


def detail(cells):
    return [dict(month=stamp(t),force=f,**v) for (t,f),v in sorted(cells.items())]

