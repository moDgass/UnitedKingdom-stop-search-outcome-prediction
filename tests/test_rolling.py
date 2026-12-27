"""Guard the publication frontier, target isolation and model comparisons."""
import csv
import json
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from search_audit.data import HEADER, NFA, month_id
from search_audit.rolling import CUTS, PLAN, combine, grid, select
from search_audit.rolling_data import DEV, REPLAY, FIELDS, KEYS, WINDOWS, Context, Panels
from search_audit.rolling_fit import REPORT, signature
from search_audit.rolling_models import (VIEWS, GROUPS, calibrate, clock_flags, hierarchy,
                                         predict_window, split, weights)
from search_audit.rolling_report import clustered, paired


def frame(months, per_month=500):
    rng = np.random.default_rng(7)
    n = len(months) * per_month
    df = pd.DataFrame(np.zeros((n, len(FIELDS)), dtype=np.float32), columns=FIELDS)
    df["period"] = np.repeat(months, per_month)
    df["force"] = rng.integers(0, 2, n)
    df["type"] = rng.integers(0, 3, n)
    df["hour"] = rng.integers(0, 24, n)
    df["action"] = (rng.random(n) < .12 + .58 * df.force).astype(int)
    return df


def test_window_registry():
    for releases, start, stop in ((DEV, "2025-07", "2025-11"), (REPLAY, "2026-02", "2026-10")):
        seen = []
        for key in releases:
            a, b = WINDOWS[key]
            assert key < a <= b
            seen.extend(range(month_id(a), month_id(b)+1))
        assert seen == list(range(month_id(start), month_id(stop)+1))


def test_archive_after_start_fails_closed():
    p = object.__new__(Panels)
    p.releases = {"2026-01": {"published": "2026-03-01", "release": "2026-01"}}
    with pytest.raises(ValueError, match="precede"):
        p.fold("2026-01")


def test_fit_and_calibration_partition():
    a = frame(range(9))
    a.loc[0, "action"] = a.loc[len(a)-1, "action"] = -1
    fit, cal = split(a, frame([11]))
    assert fit.period.max() == 5 and cal.period.min() == 6
    assert min(fit.action.min(), cal.action.min()) >= 0
    with pytest.raises(ValueError, match="overlaps"):
        split(a, frame([8]))


def test_no_outcome_or_person_fields():
    allowed = {"force", "type", "law", "object", "district", "weekday", "hour", "month", "day",
               "holiday", "eve", "hour_sin", "hour_cos", "night_weekend", "sun", "density",
               "deprivation", "flats"}
    for columns in [*VIEWS.values(), *GROUPS]:
        assert set(columns) <= allowed
    assert "hour" not in VIEWS["no_hour"]


def test_future_labels_and_later_rows_cannot_change_predictions():
    history, future = frame(range(10)), frame([12])
    baseline, _ = predict_window(history, future)
    future["action"] = -1
    future["repeat"] = 1
    future["Outcome linked to object of search"] = True
    future["Gender"] = "unseen"
    more = frame([13])
    more["force"] = 900
    more["hour"] = 0
    actual, _ = predict_window(history, pd.concat([future, more], ignore_index=True))
    assert set(baseline) == set(actual)
    for name, values in baseline.items():
        np.testing.assert_allclose(actual[name][:len(future)], values, rtol=0, atol=1e-14)


def test_parser_excludes_linked_field_and_tracks_blanks(tmp_path):
    ctx = object.__new__(Context)
    ctx.codes_by_field = {k: {} for k in KEYS}
    ctx.assign = lambda lat, lon: np.full(len(lat), "")
    ctx.centres = ctx.flats = {}
    ctx.holidays = set()
    ctx.data = {"density": {}, "deprivation": {}}
    path = tmp_path / "2024-05-test-stop-and-search.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=HEADER)
        writer.writeheader()
        for outcome, linked in [(NFA, "False"), ("Arrest", "True"), ("", "")]:
            writer.writerow({"Date": "2024-05-11T00:00:00+00:00", "Type": "Person search",
                             "Outcome": outcome, "Outcome linked to object of search": linked})
    data = pd.DataFrame(ctx.parse(path), columns=FIELDS)
    assert data.action.tolist() == [0, 1, -1]
    assert data.hour.tolist() == [1]*3 and data.midnight.tolist() == [1]*3
    assert (data.drop(columns=["action"]).nunique(dropna=False) == 1).all()


def test_clock_and_recency_depend_only_on_fit():
    fit = frame([1, 7], 200)
    fit["force"] = np.repeat([0, 1], 200)
    fit.loc[:11, "midnight"] = 1
    assert clock_flags(fit).tolist() == [0]
    assert len(clock_flags(fit.iloc[:40])) == 0
    w = weights(fit, 6)
    assert np.isclose(w.mean(), 1) and np.isclose(w[-1]/w[0], 2)


def test_hierarchical_fallback_and_shrinkage():
    a = frame([1, 2])
    query = frame([3], 2)
    query.loc[0, "force"] = 9
    query.loc[1, "force"] = 1
    query["object"] = 1000
    p = hierarchy(a, [query])
    prior = a.action.mean()
    assert p[15][0][0] == pytest.approx(prior)
    assert p[15][0][1] > p[240][0][1] > prior


def test_force_partial_pool_and_unknown():
    groups = np.repeat([0, 1], 200)
    rng = np.random.default_rng(3)
    prob = np.tile([.3, .6], 200)
    y = rng.random(400) < prob + groups*.2
    scores = (prob, np.full(3, .5))
    target = np.array([0, 1, 7])
    base = calibrate(y, scores, groups, target)
    small = calibrate(y, scores, groups, target, 20)
    large = calibrate(y, scores, groups, target, 150)
    assert small[1] > large[1] > base[1]
    assert small[2] == large[2] == base[2]
    assert small[0] < large[0] < base[0]


def test_threshold_counts_and_selection_ties():
    y = np.array([0, 0, 1, 1] * 4)
    p = np.array([.45, .47, .50, .55] * 4)
    acc, recall = grid(y, p)
    for j, c in enumerate(CUTS):
        assert acc[j] == np.mean((p >= c) == y)
        assert recall[j] == (p[y == 1] >= c).mean()
    rows = dict(period=np.repeat(range(4), 4), action=y)
    result = select(rows, {"context": p})
    assert result["winner"]["threshold"] == .5
    with pytest.raises(ValueError):
        combine({"context": p}, {"context": .95})


def test_bootstrap_counts_and_pairing():
    out = clustered([(4, 1), (8, 2)])
    assert out["added_correct"] == 3 and out["interval"] == [.25, .25]
    y = np.array([1, 1, 0, 0])
    group = {"ids": np.ones(4), "names": {1: "one"}}
    old = {"one": {"n": 4, "default": dict(tp=0, tn=2, fn=2)}}
    assert paired(y, y, .5, y, group, old)["historical"]["added_correct"] == 2
    old["one"]["n"] = 6
    with pytest.raises(ValueError, match="Group mismatch"):
        paired(y, y, .5, y, group, old)


def test_frozen_evidence_matches_repository():
    from search_audit import rolling
    from pathlib import Path

    def sha(path):
        return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    replay = json.loads((REPORT / "replay.json").read_text(encoding="utf-8"))
    assert plan["inputs"]["models"] == signature()
    assert plan["inputs"]["selection"] == sha(Path(rolling.__file__))
    assert replay["development_hash"] == sha(PLAN)
    assert replay["selection"] == plan["winner"]
    assert set(plan["inputs"]["data"]) == set(DEV)
    assert max(plan["months"]) < min(replay["breakdown"]["month"])
    for study, keys in [(plan, DEV), (replay, REPLAY)]:
        releases = study["audit"]["releases"]
        assert set(releases) == set(keys)
        for k, info in releases.items():
            assert info["published"] < WINDOWS[k][0] + "-01"
            assert tuple(info["window"]) == WINDOWS[k]
    assert plan["audit"]["releases"]["2025-08"]["window"][1] == "2025-11"
    assert replay["audit"]["releases"]["2025-11"]["published"] < "2026-02-01"


def test_replay_totals_and_suppression():
    r = json.loads((REPORT / "replay.json").read_text(encoding="utf-8"))
    m = r["chosen"]
    assert m["n"] == 296209 == r["audit"]["total"] - r["audit"]["missing"]
    assert len(r["breakdown"]["month"]) == 9
    assert all(v["n"] == m["n"] for v in r["components"].values())
    extra = r["exploratory"]
    challenger = r["components"][extra["name"]]
    assert extra["name"] == "decay240" and extra["threshold"] == .5
    assert extra["name"] not in r["selection"]["weights"]
    assert extra["paired"]["month"]["historical"]["difference"] == pytest.approx(
        challenger["accuracy"] - r["historical"]["accuracy"])
    assert r["zero_positive_forces"] == sum(v["tp"] + v["fp"] == 0
                                             for v in r["breakdown"]["force"].values())
    for unit, grouped in r["breakdown"].items():
        assert all(v["n"] >= 100 for v in grouped.values())
        for field in ("tn", "fp", "fn", "tp"):
            assert sum(v[field] for v in grouped.values()) == m[field]
        for baseline, other in [("historical", r["historical"]),
                                ("context", r["components"]["context"])]:
            diff = r["paired"][unit][baseline]
            assert diff["added_correct"] == m["tn"] + m["tp"] - other["tn"] - other["tp"]
            assert diff["difference"] == pytest.approx(m["accuracy"]-other["accuracy"])
        assert r["paired"][unit]["majority"]["added_correct"] == m["tp"]-m["fp"]


def test_new_month_is_independent_of_reported_outcomes(monkeypatch):
    from search_audit import forward
    last = month_id(forward.TRAIN)
    history = frame(range(last-9, last+1))
    later = frame([month_id(forward.MONTH)])
    later.loc[:19, "action"] = -1
    choice = json.loads(PLAN.read_text(encoding="utf-8"))["winner"]
    original = forward.predict_window

    def checked(train, test):
        assert "action" not in test and "repeat" not in test
        return original(train, test)

    monkeypatch.setattr(forward, "predict_window", checked)
    result = forward.assess(history, later, choice)
    assert result["selected"]["n"] == result["context"]["n"] == 480
    assert result["hierarchical"]["n"] == 480 and result["challenger"] == "decay240"
    assert result["selected"]["threshold"] == choice["threshold"]
    assert result["missing"] == 20
    with pytest.raises(ValueError, match="registered"):
        forward.assess(history, later.assign(period=last+2), choice)


def test_unavailable_archive_produces_no_score(monkeypatch, capsys):
    from search_audit import forward
    from types import SimpleNamespace
    monkeypatch.setattr(forward.requests, "head", lambda *a, **kw: SimpleNamespace(status_code=403))
    forward.run()
    assert "No independent result" in capsys.readouterr().out


def test_new_month_download_checks_member_integrity(tmp_path, monkeypatch):
    import io
    import zipfile
    from unittest.mock import Mock
    from search_audit import forward

    archive = io.BytesIO()
    member = "2026-11/2026-11-example-stop-and-search.csv"
    expected = b"example CSV"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(member, expected)
        z.writestr("2026-10/2026-10-example-stop-and-search.csv", b"old month")
    head = Mock(status_code=200, headers={"ETag": "v1"})
    monkeypatch.setattr(forward.requests, "head", lambda *a, **kw: head)
    monkeypatch.setattr(forward, "byte_range", lambda *args: (0, archive.getvalue(), "v1"))
    monkeypatch.setattr(forward, "WORK", tmp_path)
    blob = expected

    def get_file(release, first, dest, count):
        assert release == first == "2026-11" and count == 1
        (dest / first).mkdir(exist_ok=True, parents=True)
        (dest / member).write_bytes(blob)

    monkeypatch.setattr(forward, "fetch", get_file)
    paths, meta = forward.fetch_new_month()
    assert len(paths) == meta["files"] == 1
    blob = b"corrupt"
    with pytest.raises(ValueError, match="Archive changed"):
        forward.fetch_new_month()
