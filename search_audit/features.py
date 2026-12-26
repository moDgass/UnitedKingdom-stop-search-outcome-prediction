"""Origin-safe features for rolling retrospective comparisons."""
import numpy as np

from .data import TIME, Y, FORCE, TYPE, LAW, OBJECT, LINK, WEEKDAY, HOUR, MONTH

CONTEXT = [FORCE, TYPE, LAW, OBJECT, WEEKDAY, HOUR, MONTH]
COLUMNS = ["force", "type", "legislation", "object", "weekday", "hour", "month"]
HISTORY = ["force_long", "force_recent", "object_long", "force_object_long",
           "force_object_recent", "force_type_long"]
LAG = 3  # For October, July is the most recent usable month.


def rates(a, keys, months, strength):
    """Smoothed target history, inclusive of t-LAG, never of t-LAG+1 or later."""
    t = a[:, TIME].astype(np.int32)
    g = np.zeros(len(a), dtype=np.int32)
    for col in keys:
        g = g * (int(a[:, col].max())+1) + a[:, col]
    width = int(g.max())+1
    size = (int(t.max())+2)*width
    indexes = (t+1)*width+g
    upper = np.maximum(0, t-LAG+1)
    lower = np.maximum(0, upper-months) if months else np.zeros_like(upper)

    def totals(weights):
        cells = np.bincount(indexes, weights=weights, minlength=size).reshape(-1, width)
        sums = cells.cumsum(axis=0)
        pooled = sums.sum(axis=1)
        return sums[upper,g]-sums[lower,g], pooled[upper]-pooled[lower]

    n, all_n = totals(None)
    y, all_y = totals(a[:,Y])
    prior = (all_y+1)/(all_n+2)
    return ((y+strength*prior)/(n+strength)).astype(np.float32)


def history(a):
    result = np.empty((len(a), len(HISTORY)), dtype=np.float32)
    for i, (keys, months, strength) in enumerate([
        ([FORCE], None, 150), ([FORCE], 3, 150), ([OBJECT], None, 100),
        ([FORCE, OBJECT], None, 80), ([FORCE, OBJECT], 3, 80), ([FORCE, TYPE], None, 100)
    ]):
        result[:,i] = rates(a, keys, months, strength)
    return result


def design(a, hist, name):
    cols = CONTEXT.copy()
    if name == "no_force":
        cols.remove(FORCE)
    if name == "leak_check":
        cols.insert(4, LINK)
    x = a[:, cols].astype(np.float32)
    if name == "calendar":
        # Weekend nights crossing midnight belong to the preceding evening.
        hour = a[:, HOUR].astype(int)
        evening_day = (a[:, WEEKDAY].astype(int)-(hour<5))%7
        x = np.column_stack((x, (hour+5)%24, evening_day, np.isin(evening_day,[4,5]),
                             np.sin(2*np.pi*hour/24), np.cos(2*np.pi*hour/24))).astype(np.float32)
    if name in ("recent","logistic","catboost"):
        x = np.column_stack((x,hist))
    return x, len(cols)-3

