"""Select the model on the original snapshot only."""
from hashlib import sha256
import json
from pathlib import Path

from .data import CACHE, TIME, stamp
from .features import history
from .models import FINAL, WINDOWS, CANDIDATES, split, evaluate, select


def signature():
    h = sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        if path.stem in ("features", "models", "data", "develop"):
            h.update(path.read_bytes())
    return h.hexdigest()


def develop(records, fingerprint, refresh=False):
    a = records[records[:,TIME] < FINAL]
    version = signature()
    hist = None
    folds = []
    for t in WINDOWS:
        path = CACHE/f"fold-{t}-{version[:16]}-{fingerprint[:16]}.json"
        print("Development", stamp(t), flush=True)
        if path.exists() and not refresh:
            fold = json.loads(path.read_text())
        else:
            if hist is None:
                hist = history(a)
            masks = split(a,t,t+4)
            results, _ = evaluate(a,hist,masks,CANDIDATES)
            fold = dict(start=stamp(t), end=stamp(t+3), counts=[int(m.sum()) for m in masks],
                        scores=results)
            path.write_text(json.dumps(fold,allow_nan=False))
        folds.append(fold)
    winner, means = select([f["scores"] for f in folds])
    print("Selected",winner,means[winner],flush=True)
    return dict(version=version, winner=winner, means=means, folds=folds)

