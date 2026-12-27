"""Rolling model candidates. Every transformation is learned on an earlier partition."""
import gc

import lightgbm as lgb
import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

from .rolling_data import BASIC, CALENDAR, KEYS, PLACE, TIME_INPUTS

# Strict allowlists. Neither period nor clock quality enters a tree as a predictor.
RICH = BASIC + CALENDAR + PLACE
VIEWS = {
    "context": BASIC,
    "no_hour": [c for c in BASIC if c != "hour"],
    "clock": BASIC,
    "calendar": BASIC + CALENDAR,
    "area": RICH,
    "recent": RICH,
}
GROUPS = (("force",), ("force", "object"), ("force", "law", "object", "type"),
          ("force", "law", "object", "type", "district"))
POOLING = (15, 60, 240)


def split(history, future):
    """Reserve the last three *available* months for calibration."""
    last = int(history.period.max())
    if last >= future.period.min():
        raise ValueError("History overlaps scoring window")
    known = history.action >= 0
    fitting = history[known & (history.period <= last - 3)]
    calibration = history[known & (history.period > last - 3)]
    if (not len(fitting) or not len(calibration) or fitting.period.max() >= calibration.period.min()
            or set(calibration.action.unique()) != {0, 1}):
        raise ValueError("Invalid fit or calibration partition")
    return fitting, calibration


def clock_flags(fit):
    counts = fit.groupby("force").midnight.agg(["size", "mean"])
    return counts.index[(counts["size"] >= 100) & (counts["mean"] >= .05)].to_numpy()


def weights(fit, half_life):
    if half_life is None:
        return None
    w = np.exp2((fit.period.to_numpy() - fit.period.max()) / half_life)
    return w / w.mean()


def tree(fit, targets, name, flags):
    fields = VIEWS[name]
    vocab = {k: fit[k].unique() for k in fields if k in KEYS}

    def matrix(df):
        a = df[fields].to_numpy(dtype=np.float32, copy=True)
        for k, seen in vocab.items():
            col = a[:, fields.index(k)]
            col[(col < 0) | ~np.isin(col, seen)] = np.nan
        if name not in ("context", "no_hour"):
            unreliable = df.force.isin(flags).to_numpy() & (df.midnight.to_numpy() == 1)
            for k in TIME_INPUTS:
                if k in fields:
                    a[unreliable, fields.index(k)] = np.nan
        return a

    m = lgb.LGBMClassifier(
        objective="binary", n_estimators=105, learning_rate=.065, num_leaves=23,
        min_child_samples=220, reg_lambda=10., cat_smooth=30, cat_l2=25,
        deterministic=True, force_col_wise=True, random_state=42, max_bin=63,
        verbosity=-1, n_jobs=4,
    )
    m.fit(matrix(fit), fit.action.to_numpy(), categorical_feature=[fields.index(k) for k in vocab],
          sample_weight=weights(fit, 6 if name == "recent" else None))
    return [m.booster_.predict(matrix(frame), num_threads=4) for frame in targets]


def hierarchy(fit, targets, half_life=None):
    """Fit nested beta-binomial estimates. No row is encoded against its own outcome."""
    w = weights(fit, half_life)
    if w is None:
        w = np.ones(len(fit), dtype=np.float32)
    success = w * fit.action.to_numpy()
    prior = float(success.sum() / w.sum())
    result = {s: [np.full(len(df), prior) for df in targets] for s in POOLING}
    for fields in GROUPS:
        # The lookup contains training groups only. Unknown groups inherit their parent.
        sums = fit[list(fields)].assign(total=w, positive=success).groupby(
            list(fields), sort=False, as_index=False).sum()
        if "district" in fields:
            sums = sums[sums.district >= 0]
        for j, frame in enumerate(targets):
            joined = frame[list(fields)].merge(sums, on=list(fields), how="left", sort=False,
                                               validate="many_to_one")
            total = joined.total.fillna(0).to_numpy()
            positive = joined.positive.fillna(0).to_numpy()
            for strength, stages in result.items():
                stages[j] = (positive + strength * stages[j]) / (total + strength)
    return result


def calibrate(y, raw, group, future_group, strength=None):
    """Fit one global sigmoid, optionally adding penalised force intercepts."""
    a, b = [logit(np.clip(x, 1e-6, 1-1e-6)) for x in raw]
    model = LogisticRegression(C=10, tol=1e-7).fit(a[:, None], y)
    if model.coef_[0, 0] <= 0:
        raise ValueError("Reversed probability direction")
    future = model.decision_function(b[:, None])
    if strength is None:
        return expit(future)
    if strength <= 0:
        raise ValueError("Invalid intercept penalty")
    z = model.decision_function(a[:, None])
    ids, code, n = np.unique(group, return_inverse=True, return_counts=True)
    offset = np.zeros(len(ids))
    for _ in range(12):
        p = expit(z + offset[code])
        grad = np.bincount(code, weights=p-y) + strength * offset
        hess = np.bincount(code, weights=p*(1-p)) + strength
        step = grad / hess
        offset -= step
        if np.max(np.abs(step)) < 1e-7:
            break
    # Pool sparse and never-before-calibrated forces back to the global curve.
    eligible = n >= 100
    avail = np.isin(future_group, ids[eligible])
    future[avail] += offset[eligible][np.searchsorted(ids[eligible], future_group[avail])]
    return expit(future)


def predict_window(history, future, *, fixed=False):
    fit, cal = split(history, future)
    flags = clock_flags(fit)
    group = cal.force.to_numpy()
    test_group = future.force.to_numpy()
    y = cal.action.to_numpy()
    # Score all rows, including missing outcomes. Filter for evaluation only afterwards.
    targets = [cal[RICH + ["midnight"]], future[RICH + ["midnight"]]]
    preds = {}
    for name in VIEWS:
        if fixed and name != "area":
            continue
        raw = tree(fit, targets, name, flags)
        preds[name] = calibrate(y, raw, group, test_group)
        if name in ("area", "recent", "context"):
            for penalty in (20, 150):
                preds[f"{name}_force{penalty}"] = calibrate(y, raw, group, test_group, penalty)
        if name == "area":
            last = cal.period.to_numpy() == cal.period.max()
            preds["short_force"] = calibrate(y[last], (raw[0][last], raw[1]),
                                              group[last], test_group, 75)
        gc.collect()
    if not fixed:
        for half_life in (None, 6):
            for strength, raw in hierarchy(fit, targets, half_life).items():
                name = ("pool" if half_life is None else "decay") + str(strength)
                preds[name] = calibrate(y, raw, group, test_group)
                preds[name + "_force"] = calibrate(y, raw, group, test_group, 75)
    if any(not np.isfinite(p).all() or np.any((p < 0) | (p > 1)) for p in preds.values()):
        raise ValueError("Invalid probabilities")
    return preds, dict(fit=len(fit), calibration=len(cal), clock_flags=len(flags),
                       held_clock=int((future.force.isin(flags) & (future.midnight == 1)).sum()))
