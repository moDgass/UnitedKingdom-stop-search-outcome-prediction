"""Aggregate comparisons on the previously examined February–October period."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .aggregate import MIN_COUNT
from .data import RAW, ROOT, UPDATE, inventory, stamp
from . import data
from .rolling import PLAN, REPORT, combine, frozen, load_scores, metric, save
from .rolling_data import REPLAY, digest

# Identified after examining the replay. Never used by rolling.select or frozen.
CHALLENGER = "decay240"


def verify_inputs(panels, previous):
    # Ensure the two evaluations use the exact same CSVs, including revisions.
    h = sha256(Path(data.__file__).read_bytes())
    ext = sha256()
    files = inventory([RAW, UPDATE])
    for path in files:
        checksum = digest(path)
        h.update(path.name.encode())
        h.update(bytes.fromhex(checksum))
        if path.is_relative_to(UPDATE):
            ext.update((path.name + ":" + checksum).encode())
    if h.hexdigest() != previous["fingerprint"] or ext.hexdigest() != panels.releases["evaluation"]["manifest"]:
        raise ValueError("Source mismatch with historical benchmark")


def clustered(groups):
    """Resample paired whole groups, weighting each row equally."""
    n, gains = np.asarray(groups, dtype=np.int64).T
    picks = np.random.default_rng(42).integers(len(n), size=(4000, len(n)))
    changes = gains[picks].sum(axis=1) / n[picks].sum(axis=1)
    return dict(groups=len(n), added_correct=int(gains.sum()),
                difference=float(gains.sum()/n.sum()),
                interval=np.quantile(changes, [.025, .975]).tolist())


def paired(y, pred, cut, ref, group, historical):
    # For a whole-force or whole-month bootstrap, old group confusion counts
    # suffice. No need to recover or publish the old individual predictions.
    gains = {"historical": [], "context": [], "majority": []}
    for k, name in group["names"].items():
        mask = group["ids"] == k
        if not mask.any():
            continue
        actual = y[mask]
        n = len(actual)
        old = historical[name]
        if n != old["n"] or actual.sum() != old["default"]["tp"] + old["default"]["fn"]:
            raise ValueError("Group mismatch")
        current = int(((pred[mask] >= cut) == actual).sum())
        prev = old["default"]["tp"] + old["default"]["tn"]
        baseline = int(((ref[mask] >= .5) == actual).sum())
        gains["historical"].append((n, current-prev))
        gains["context"].append((n, current-baseline))
        gains["majority"].append((n, current-int((actual == 0).sum())))
    if sum(n for n, _ in gains["historical"]) != len(y):
        raise ValueError("Incomplete grouping")
    return {k: clustered(v) for k, v in gains.items()}


def sensitivity(panels, rows, pred, cut):
    future = panels.panel("evaluation", "2026-02", "2026-10")
    missing = (future.action < 0).groupby([future.force, future.period]).transform("mean")
    good = missing[future.action >= 0].to_numpy() < .1
    complete = future[future.action >= 0]
    if not all(np.array_equal(complete[k].to_numpy(), rows[k]) for k in rows):
        raise ValueError("Replay row mismatch")
    result = {}
    for label, mask in [("without_exact_repeats", rows["repeat"] == 0),
                        ("under_10pct_missing", good)]:
        y = rows["action"][mask]
        result[label] = dict(selected=metric(y, pred[mask], cut), majority_accuracy=float((y == 0).mean()))
    return result


def evaluate(panels):
    selected = frozen(panels)
    previous = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
    verify_inputs(panels, previous)
    rows, outputs, audit = load_scores(panels, REPLAY)
    old = previous["extension"]
    y = rows["action"]
    cut = selected["threshold"]
    pred = combine(outputs, selected["weights"])
    ref = outputs["context"]
    metrics = metric(y, pred, cut)
    if len(y) != old["counts"][-1]:
        raise ValueError("Review changed evaluation sample")
    groups = {
        "month": dict(ids=rows["period"], names={k: stamp(k) for k in np.unique(rows["period"])}),
        "force": dict(ids=rows["force"], names={v: k for k, v in panels.forces.items()})
    }
    comparisons = {}
    by_group = {}
    for k, group in groups.items():
        comparisons[k] = paired(y, pred, cut, ref, group, old[k])
        by_group[k] = {}
        for value, name in group["names"].items():
            mask = group["ids"] == value
            if mask.sum() >= MIN_COUNT:
                by_group[k][name] = metric(y[mask], pred[mask], cut)
    checks = sensitivity(panels, rows, pred, cut)
    extra = outputs[CHALLENGER]
    exploratory = dict(
        name=CHALLENGER, threshold=.5, status="Identified after replay, not a confirmed gain",
        paired={key: paired(y, extra, .5, ref, group, old[key]) for key, group in groups.items()},
        sensitivity=sensitivity(panels, rows, extra, .5))
    force = list(by_group["force"].values())
    data_out = dict(
        design="Repeated chronological evaluation; no independent new test month",
        reference_fingerprint=previous["fingerprint"],
        selection=selected, development_hash=sha256(PLAN.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        static_inputs=panels.sources, target=panels.releases["evaluation"],
        audit=audit, chosen=metrics, paired=comparisons, exploratory=exploratory,
        majority_accuracy=float((y == 0).mean()),
        historical=old["scores"][previous["development"]["winner"]]["default"],
        global_cut=metric(y, pred, .5), sensitivity=checks,
        zero_positive_forces=sum(m["tp"] + m["fp"] == 0 for m in force),
        force_gaps_over_5pp=sum(abs(m["observed"]-m["estimate"]) > .05 for m in force),
        breakdown=by_group,
        components={k: metric(y, v, .5) for k, v in outputs.items()})
    save(REPORT / "replay.json", data_out)
    from .report import render
    render(previous, ROOT / "reports" / "index.html")
    print("Selected", metrics, "paired changes", comparisons, flush=True)
