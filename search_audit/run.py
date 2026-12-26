"""Full research workflow. Persist aggregate evidence only."""
import argparse
import csv
from importlib.metadata import version
import json
import platform
from pathlib import Path

import numpy as np

from .aggregate import MIN_COUNT, backtest, detail, monthly, wilson, forecast
from .data import RAW, ROOT, UPDATE, AUDIT, TIME, Y, REPEAT, FORCE, load, stamp
from .develop import develop
from .features import history, COLUMNS, HISTORY, LAG
from .models import FINAL, CANDIDATES, split, score, evaluate

HELD = ["metropolitan","kent","cambridgeshire","south-wales"]


def uncertainty(y, p, baseline, group):
    """Paired cluster bootstrap for row-weighted Brier differences."""
    _, ids = np.unique(group,return_inverse=True)
    loss = (p-y)**2-(baseline-y)**2
    sizes = np.bincount(ids)
    sums = np.bincount(ids,weights=loss)
    draws = np.random.default_rng(42).integers(len(sizes),size=(2000,len(sizes)))
    delta = sums[draws].sum(axis=1)/sizes[draws].sum(axis=1)
    return dict(groups=len(sizes),delta=float(loss.mean()),
                interval=np.quantile(delta,[0.025,0.975]).tolist())


def diagnostics(test, meta, probs, winner, cut, cells):
    y = test[:,Y]
    p = probs[winner]
    base = probs["context"]
    output = {}
    months = {stamp(t):t for t in np.unique(test[:,TIME])}
    for field, col, ids in [("month", TIME, months), ("force", FORCE, meta["levels"]["force"]),
                            ("ethnicity_audit", AUDIT, meta["levels"]["Officer-defined ethnicity"])]:
        groups = {}
        for key, code in ids.items():
            mask = test[:,col]==code
            if mask.sum() < MIN_COUNT:
                continue
            result = score(y[mask],p[mask],cut)
            ref = score(y[mask],base[mask])
            result["delta_brier"] = result["brier"]-ref["brier"]
            result["delta_ap"] = result["ap"]-ref["ap"] if ref["ap"] is not None else None
            result["rate_interval"] = wilson(int(y[mask].sum()),int(mask.sum()))
            groups[key or "(missing)"] = result
        output[field] = groups
    # Avoid slicing the full panel once per force-month.
    group = test[:,TIME].astype(int)*1000 + test[:,FORCE]
    for force, code in meta["levels"]["force"].items():
        for t in months.values():
            cell = cells.get((t,force))
            if cell and "n" in cell:
                q = p[group==int(t)*1000+code]
                if len(q) != cell["n"]:
                    raise ValueError("Group count mismatch")
                cell["estimate"] = float(q.mean())
    output["paired_vs_context"] = {
        k:uncertainty(y,p,base,test[:,i]) for k,i in [("force",FORCE),("month",TIME)]}
    output["reliability"] = []
    for j in range(20):
        mask = np.minimum((p*20).astype(int),19)==j
        if mask.sum() >= MIN_COUNT:
            output["reliability"].append(dict(low=j/20,n=int(mask.sum()),
                estimate=float(p[mask].mean()),observed=float(y[mask].mean())))
    return output


def run(roots, refresh=False):
    a, meta = load(roots)
    last = int(a[:,TIME].max())
    if not set(range(1,FINAL)).issubset(np.unique(a[:,TIME])):
        raise ValueError("Expected every original month from February 2023 to January 2026")
    dev = develop(a,meta["fingerprint"],refresh)
    dev_end = 33
    old = a[a[:,TIME]<FINAL]
    excluded = [meta["levels"]["force"][name] for name in HELD]
    print("Transfer to excluded forces", flush=True)
    transfer, _ = evaluate(old,None,split(old,dev_end,FINAL,excluded),["constant","no_force","context"])
    print("Historical outcome-link diagnostic", flush=True)
    checks, _ = evaluate(old,None,split(old,dev_end,FINAL),["context","no_force","leak_check"])
    unique = old[old[:,REPEAT]==0]
    repeat_check, _ = evaluate(unique,None,split(unique,dev_end,FINAL),["context"])
    del old, unique
    cells = monthly(meta["files"])
    aggregate = backtest(cells)
    result = dict(development=dev, files=len(meta["files"]), fingerprint=meta["fingerprint"],
                  first=stamp(a[0,TIME]), last=stamp(last), forces=len(meta["levels"]["force"]),
                  outcomes=meta["outcomes"], known=len(a), records=sum(meta["outcomes"].values()),
                  repeats=sum(f["repeats"] for f in meta["files"]),
                  local_boundary=sum(f["boundary"] for f in meta["files"]),
                  transfer=dict(excluded=HELD,scores=transfer), checks=checks,
                  repeats_removed=repeat_check, aggregate=aggregate, extension=None,
                  features=dict(context=COLUMNS, history=HISTORY, delay=LAG),
                  environment=dict(python=platform.python_version(),packages={d:version(d) for d in
                      ["numpy","scipy","scikit-learn","catboost","tzdata"]}))
    if last>=FINAL:
        if not set(range(FINAL,last+1)).issubset(np.unique(a[:,TIME])):
            raise ValueError("Missing extension month")
        print("Frozen comparison on new months",flush=True)
        masks = split(a,FINAL,last+1)
        winner = dev["winner"]
        scores, probs = evaluate(a,history(a),masks,CANDIDATES)
        cut = scores[winner]["calibrated_cut"]["threshold"]
        result["extension"] = dict(start=stamp(FINAL), end=stamp(last),
            counts=[int(m.sum()) for m in masks], scores=scores,
            **diagnostics(a[masks[2]],meta,probs,winner,cut,cells))
    result["monthly"] = detail(cells)
    result["next_month"] = dict(month=stamp(last+1), through=stamp(last+1-LAG),
        forecasts={f:v[aggregate["selected"]] for f in meta["levels"]["force"]
                   if (v:=forecast(cells,f,last+1))})
    return result, meta["files"]


def write(result, manifest, out):
    from .report import render
    out.mkdir(parents=True,exist_ok=True)
    # The local manifest has source checksums, never event data.
    with (out/"sources.csv").open("w",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=["month","force","sha256"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(manifest)
    (out/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    render(result,out/"index.html")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw",type=Path,default=RAW)
    cli.add_argument("--extension",type=Path,default=UPDATE)
    cli.add_argument("--original-only", action="store_true")
    cli.add_argument("--refresh",action="store_true",help="Refit development folds")
    cli.add_argument("--out",type=Path)
    args = cli.parse_args()
    roots = [args.raw]
    if not args.original_only:
        if not args.extension.exists():
            raise FileNotFoundError("Run python fetch_update.py or use --original-only")
        roots.append(args.extension)
    args.out = args.out or ROOT/("reports-original" if args.original_only else "reports")
    result, files = run(roots,args.refresh)
    write(result,files,args.out)
    print(args.out/"index.html")


if __name__=="__main__":
    main()

