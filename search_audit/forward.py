"""Score the frozen study on the first new month when its police archive is public."""
import io
from hashlib import sha256
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import requests

from fetch_update import ARCHIVE, byte_range, fetch
from .data import PATTERN, month_id
from .rolling import combine, frozen, metric, save
from .rolling_data import BASE, FIELDS, WORK, Context, Panels, digest
from .rolling_models import predict_window
from .rolling_report import CHALLENGER
from .vintages import read_vintage, valid, verify_date

# The September archive was released during November and cannot be used.
TRAIN = "2026-08"
MONTH = "2026-11"


def fetch_new_month():
    url = ARCHIVE.format(MONTH)
    response = requests.head(url, timeout=45)
    if response.status_code in (403, 404):
        return None
    response.raise_for_status()
    _, tail, etag = byte_range(url, "-1500000", response.headers["ETag"])
    with zipfile.ZipFile(io.BytesIO(tail)) as archive:
        members = [m for m in archive.infolist() if m.filename.startswith(MONTH + "/")
                   and PATTERN.fullmatch(Path(m.filename).name)]
    if (not members or len({m.filename for m in members}) != len(members)
            or any(m.filename != MONTH + "/" + Path(m.filename).name
                   or not Path(m.filename).name.startswith(MONTH + "-") for m in members)):
        raise ValueError("Unexpected confirmation inventory")
    dest = WORK / "forward"
    fetch(MONTH, MONTH, dest, len(members))
    paths = []
    manifest = sha256()
    for member in sorted(members, key=lambda m: m.filename):
        path = dest / member.filename
        if not valid(path.read_bytes(), member):
            raise ValueError("Archive changed during download")
        manifest.update((path.name + ":" + digest(path)).encode())
        paths.append(path)
    return paths, dict(month=MONTH, files=len(paths), etag=etag, manifest=manifest.hexdigest())


def assess(history, later, choice):
    if history.period.max() != month_id(TRAIN) or set(later.period) != {month_id(MONTH)}:
        raise ValueError("Expected the registered training and confirmation months")
    # Use all available context rows before inspecting label coverage.
    predictions, audit = predict_window(history, later.drop(columns=["action", "repeat"]))
    point = combine(predictions, choice["weights"])
    keep = later.action.to_numpy() >= 0
    y = later.action.to_numpy()[keep]
    if len(y) < 100 or np.unique(y).size < 2:
        raise ValueError("Insufficient known outcomes for confirmation")
    return dict(training=TRAIN, month=MONTH, selected=metric(y, point[keep], choice["threshold"]),
                context=metric(y, predictions["context"][keep], .5),
                challenger=CHALLENGER, hierarchical=metric(y, predictions[CHALLENGER][keep], .5),
                majority_accuracy=float((y == 0).mean()), missing=int((~keep).sum()), audit=audit)


def run():
    acquired = fetch_new_month()
    if acquired is None:
        print(f"{MONTH} police archive unavailable. No independent result generated.")
        return
    paths, source = acquired
    panels = Panels()
    choice = frozen(panels)
    files, snapshot = read_vintage(TRAIN)
    verify_date(snapshot["published"], MONTH)
    if snapshot["etag"] != panels.releases[TRAIN]["etag"]:
        raise ValueError("Changed training archive")
    context = Context()
    if any(digest(BASE / name) != key for name, key in panels.sources.items()):
        raise ValueError("Changed external inputs")

    def frame(batch):
        return pd.DataFrame(np.concatenate([context.parse(p) for p in batch]), columns=FIELDS)

    # Establish a common categorical vocabulary, always processing the past first.
    history = frame(files)
    later = frame(paths)
    result = assess(history, later, choice)
    output = WORK / f"confirmation-{MONTH}.json"
    save(output, dict(result, selection=choice, source=source))
    print(output, result["selected"])


if __name__ == "__main__":
    run()
