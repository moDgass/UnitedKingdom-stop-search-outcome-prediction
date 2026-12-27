"""Generate temporary out-of-time predictions for the rolling benchmark."""
import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from .data import ROOT
from .rolling_data import DEV, REPLAY, WINDOWS, WORK, Panels
from .rolling_models import predict_window

REPORT = ROOT / "reports" / "rolling"


def signature():
    h = sha256()
    for name in ("rolling_data.py", "rolling_models.py", "rolling_fit.py", "vintages.py", "data.py",
                 "context_data.py"):
        h.update(Path(__file__).with_name(name).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def identity(panels, release):
    target = "2025-11" if release in DEV else "evaluation"
    # Include only the input vintages actually used, never later training releases.
    inputs = [signature(), panels.sources, panels.releases[release], panels.releases[target]]
    return sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def run(replay=False):
    panels = Panels()
    if replay:
        from .rolling import frozen
        frozen(panels)
    releases = REPLAY if replay else DEV
    last = WINDOWS[releases[-1]][1]
    for release in releases:
        start = time.monotonic()
        key = identity(panels, release)
        out = WORK / f"{release}-{key}.npz"
        if out.exists():
            print("Cached", release, flush=True)
            continue
        train, future = panels.fold(release)
        print(release, "fitting", len(train), "testing", len(future), flush=True)
        preds, audit = predict_window(train, future)
        if release == releases[0]:
            all_rows = panels.panel("evaluation" if replay else "2025-11", WINDOWS[release][0], last)
            fixed, _ = predict_window(train, all_rows, fixed=True)
            preds["fixed_area"] = fixed["area"]
            preds["fixed_force"] = fixed["area_force150"]
            del all_rows, fixed
        tmp = out.with_suffix(".partial.npz")
        np.savez(tmp, **preds, audit=json.dumps(audit), key=key,
                 **{k: future[k].to_numpy() for k in ("period", "force", "action", "repeat")})
        tmp.replace(out)
        print(release, "completed in", round(time.monotonic()-start, 1), "s", audit, flush=True)
        del train, future, preds
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    run(parser.parse_args().replay)
