"""Select on earlier months, lock weights and threshold, then audit the later replay."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from .data import stamp
from .models import score
from .rolling_data import DEV, REPLAY, WORK, Panels, WINDOWS
from .rolling_fit import REPORT, identity, signature

CUTS = np.arange(90, 111) / 200
PLAN = REPORT / "development.json"


def save(file, data):
    file.parent.mkdir(exist_ok=True, parents=True)
    file.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_scores(panels, releases):
    columns, log = {}, {}
    for release in releases:
        key = identity(panels, release)
        with np.load(WORK / f"{release}-{key}.npz", allow_pickle=False) as block:
            if str(block["key"]) != key:
                raise ValueError("Model cache mismatch")
            log[release] = {**json.loads(str(block["audit"])), **panels.releases[release],
                            "window": list(WINDOWS[release])}
            for name in block.files:
                if name not in ("key", "audit"):
                    columns.setdefault(name, []).append(block[name])
    flat = {k: np.concatenate(v) for k, v in columns.items()}
    known = flat["action"] >= 0
    if any(len(v) != len(known) for v in flat.values()):
        raise ValueError("Inconsistent lengths")
    audit = {"releases": log, "total": len(known), "missing": int((~known).sum())}
    rows = {k: flat.pop(k)[known] for k in ("action", "force", "repeat", "period")}
    return rows, {k: v[known] for k, v in flat.items()}, audit


def metric(y, p, cut):
    s = score(y, p, cut)
    return {**s["calibrated_cut"], **{k: s[k] for k in ("n", "auc", "ap", "brier", "observed", "estimate")}}


def choices(names):
    for name in names:
        yield {name: 1.}
    for a, b in combinations(names, 2):
        for w in (.25, .5, .75):
            yield {a: w, b: 1-w}


def combine(pred, weights):
    if min(weights.values()) < 0 or not np.isclose(sum(weights.values()), 1.0):
        raise ValueError("Invalid ensemble weights")
    return sum(w * pred[k] for k, w in weights.items())


def grid(y, p):
    """Compute all threshold confusion counts in one pass. Equality predicts one."""
    buckets = np.searchsorted(CUTS, p, side="right")
    n = np.bincount(buckets, minlength=len(CUTS)+1)
    yes = np.bincount(buckets, weights=y, minlength=len(n))
    tp = np.cumsum(yes[::-1])[::-1][1:]
    tn = np.cumsum(n-yes)[:-1]
    return (tn+tp)/len(y), tp/y.sum()


def select(rows, pred):
    y = rows["action"]
    blocks = [np.flatnonzero(rows["period"] == t) for t in np.unique(rows["period"])]
    base = pred["context"]
    ref = np.array([np.mean((base[idx] >= .5) == y[idx]) for idx in blocks])
    recall = y[base >= .5].sum()/y.sum()
    brier = np.square(y-base).mean()
    candidates, checked, feasible = [], 0, 0
    for mix in choices(sorted(pred)):
        checked += len(CUTS)
        p = combine(pred, mix)
        loss = float(np.square(y-p).mean())
        if loss > brier + .0001:
            continue
        accs = np.array([grid(y[i], p[i])[0] for i in blocks])
        acc, rec = grid(y, p)
        eligible = (rec >= recall) & ((accs >= ref[:, None]).sum(axis=0) >= len(ref)//2+1)
        feasible += int(eligible.sum())
        # Equal influence for each development month, then favour row-level accuracy.
        for j in np.flatnonzero(eligible):
            candidates.append(dict(weights=mix, threshold=float(CUTS[j]),
                                   monthly_accuracy=float(accs[:, j].mean()), accuracy=float(acc[j]),
                                   recall=float(rec[j]), brier=loss))
    order = lambda d: (-d["monthly_accuracy"], -d["accuracy"], d["brier"],
                       abs(d["threshold"]-.5), len(d["weights"]))
    best = sorted(candidates, key=order)
    if not best:
        raise ValueError("Missing context benchmark")
    return dict(checked=checked, eligible=feasible, winner=best[0], runners_up=best[1:6])


def plan_signature(panels):
    source = sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return dict(models=signature(), selection=source,
                data={k: identity(panels, k) for k in DEV})


def develop(panels):
    rows, pred, audit = load_scores(panels, DEV)
    chosen = select(rows, pred)
    y = rows["action"]
    summary = {k: metric(y, p, .5) for k, p in pred.items()}
    win = chosen["winner"]
    combined = combine(pred, win["weights"])
    months = {}
    for month in np.unique(rows["period"]):
        mask = rows["period"] == month
        months[stamp(month)] = dict(selected=metric(y[mask], combined[mask], win["threshold"]),
                                    context=metric(y[mask], pred["context"][mask], .5))
    data = dict(**chosen, inputs=plan_signature(panels), audit=audit, individual=summary, months=months)
    save(PLAN, data)
    print("Locked development choice", win, flush=True)


def frozen(panels):
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    if plan["inputs"] != plan_signature(panels):
        raise ValueError("Development sources or model code changed")
    if max(plan["months"]) >= WINDOWS[REPLAY[0]][0]:
        raise ValueError("Selection overlaps replay")
    # An edited choice must not be accepted as the development winner.
    rows, pred, _ = load_scores(panels, DEV)
    if plan["winner"] != select(rows, pred)["winner"]:
        raise ValueError("Frozen choice does not match earlier data")
    return plan["winner"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true")
    if parser.parse_args().evaluate:
        from .rolling_report import evaluate
        evaluate(Panels())
    else:
        develop(Panels())
