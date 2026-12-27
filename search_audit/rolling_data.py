"""Pack distinct police releases in chronological order. Only aggregate outputs leave the cache."""
import csv
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import shapely

from .context_data import Districts
from .context_sources import BASE
from .data import CACHE, HEADER, LOCAL, PATTERN, UPDATE, label, month_id
from .vintages import ROLLING, read_vintage, verify_date

WORK = CACHE / "rolling"
HOUSING = "https://download.ons.gov.uk/downloads/datasets/TS044/editions/2021/versions/2.csv"
# Census accommodation data v2 was published in January 2023.
FIRST = "2023-04"
DEV = tuple(k for k in ROLLING if k < "2025-11")
REPLAY = tuple(k for k in ROLLING if k >= "2025-11")
WINDOWS = {k: (v, {"2026-01": "2026-04", "2026-03": "2026-06"}.get(k, v))
           for k, v in ROLLING.items()}
KEYS = ["force", "type", "law", "object", "district"]
BASIC = KEYS[:4] + ["weekday", "hour", "month"]
TIME_INPUTS = ["hour", "hour_sin", "hour_cos", "night_weekend", "sun"]
CALENDAR = ["day", "holiday", "eve"] + TIME_INPUTS[1:]
PLACE = ["district", "density", "deprivation", "flats"]
FIELDS = BASIC + CALENDAR + PLACE + ["midnight", "period", "action", "repeat"]
VERSION = 1


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def housing():
    path = BASE / "TS044-v2.csv"
    if not path.exists():
        response = requests.get(HOUSING, timeout=60)
        response.raise_for_status()
        path.write_bytes(response.content)
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f)
        next(rows)
        groups = {}
        for code, _, kind, _, count in rows:
            group = groups.setdefault(code, {})
            if int(kind) in group or int(count) < 0:
                raise ValueError("Invalid accommodation counts")
            group[int(kind)] = int(count)
    if any(set(v) != set(range(1, 9)) for v in groups.values()):
        raise ValueError("Unexpected accommodation categories")
    return {k: sum(v[i] for i in range(4, 8)) / sum(v.values()) for k, v in groups.items()}


class Context(Districts):
    def __init__(self):
        super().__init__(BASE)
        self.flats = housing()
        if set(self.codes) != set(self.flats):
            raise ValueError("Mismatched district codes")
        centres = shapely.centroid(self.tree.geometries)
        self.centres = dict(zip(self.codes, zip(shapely.get_y(centres), shapely.get_x(centres))))
        self.codes_by_field = {field: {} for field in KEYS}

    def code(self, field, value):
        lookup = self.codes_by_field[field]
        return lookup.setdefault(value, len(lookup))

    def parse(self, path):
        period, force = PATTERN.fullmatch(path.name).groups()
        if period < FIRST:
            raise ValueError("Context predates available census inputs")
        t = month_id(period)
        rows, seen = [], set()
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            names = next(reader)
            if sorted(names) != sorted(HEADER):
                raise ValueError(path.name)
            ix = [names.index(k) for k in ("Type", "Legislation", "Object of search",
                                           "Date", "Latitude", "Longitude", "Outcome")]
            for r in reader:
                if len(r) != len(names):
                    raise ValueError(path.name)
                kind, law, obj, value, lat, lon, result = [r[i] for i in ix]
                dt = datetime.fromisoformat(value)
                if dt.tzinfo is None:
                    raise ValueError(value)
                local = dt.astimezone(LOCAL)
                day = local.date()
                if period not in (value[:7], day.isoformat()[:7]):
                    raise ValueError("Date outside file month")
                y = label(result)
                # Audit only. Neither repeat status nor label availability is a feature.
                repeat = tuple(r) in seen
                seen.add(tuple(r))
                ids = [self.code(k, s) for k, s in zip(KEYS[:4], (force, kind, law, obj))]
                midnight = (local.hour == local.minute == 0 or dt.hour == dt.minute == 0)
                utc_hour = local.hour - local.utcoffset().total_seconds() / 3600
                rows.append((*ids, day.weekday(), local.hour, day.month, day.day,
                             day.isoformat() in self.holidays,
                             (day + timedelta(days=1)).isoformat() in self.holidays,
                             utc_hour, day.timetuple().tm_yday, float(lat or "nan"),
                             float(lon or "nan"), midnight, t, -1 if y is None else y, repeat))
        if not rows:
            return np.empty((0, len(FIELDS)), dtype=np.float32)
        a = np.asarray(rows, dtype=np.float64)
        # No street location or precise coordinates retained. Daylight uses district centres.
        codes = self.assign(a[:, 12], a[:, 13])
        district = [self.code("district", k) if k else -1 for k in codes]
        lat, lon = np.array([self.centres.get(k, (52., -1.5)) for k in codes]).T
        lat = np.radians(lat)
        dec = np.radians(23.44) * np.sin(2 * np.pi * (a[:, 11] - 80) / 365.25)
        sun = (np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec)
               * np.cos(np.radians(15 * (a[:, 10] - 12) + lon)))
        angle = a[:, 5] * np.pi / 12
        night = np.isin((a[:, 4] - (a[:, 5] < 5)) % 7, (4, 5)) & ((a[:, 5] >= 18) | (a[:, 5] < 5))
        attrs = [[table.get(k, np.nan) for k in codes]
                 for table in (self.data["density"], self.data["deprivation"], self.flats)]
        return np.column_stack((a[:, :10], np.sin(angle), np.cos(angle), night, sun,
                                district, *attrs, a[:, 14:])).astype(np.float32)


def prepare():
    WORK.mkdir(exist_ok=True, parents=True)
    context = Context()
    files, releases, offsets = {}, {}, {}
    temp = WORK / "rows.partial"
    with temp.open("wb") as stream:
        for release in (*ROLLING, "evaluation"):
            if release == "evaluation":
                paths = sorted(UPDATE.rglob("*.csv"))
                if len(paths) != 305 or any(not "2026-02" <= p.name[:7] <= "2026-10" for p in paths):
                    raise ValueError("Expected February to October label files from fetch_update")
                info = {"release": "2026-10", "role": "assessment only"}
            else:
                paths, m = read_vintage(release)
                info = {k: m[k] for k in ("release", "published", "etag")}
                expected = {r["name"]: r["digest"] for r in m["records"]}
            manifest = sha256()
            bounds = []
            for path in paths:
                checksum = digest(path)
                if release != "evaluation" and checksum != expected[path.name]:
                    raise ValueError("Changed archive member")
                key = path.name + ":" + checksum
                manifest.update(key.encode())
                if key not in files:
                    chunk = context.parse(path)
                    first = stream.tell() // (4 * len(FIELDS))
                    chunk.tofile(stream)
                    files[key] = (first, first + len(chunk), month_id(path.name[:7]))
                bounds.append(files[key])
            releases[release] = dict(info, files=len(paths), manifest=manifest.hexdigest())
            offsets[release] = bounds
            print(release, len(paths), "files,", len(files), "distinct versions", flush=True)
    target = WORK / "rows.bin"
    temp.replace(target)
    meta = dict(version=VERSION, fields=FIELDS, rows_sha256=digest(target),
                sources={f: digest(BASE / f) for f in ("TS044-v2.csv", "context.json", "lad.json")},
                forces=context.codes_by_field["force"], releases=releases, offsets=offsets)
    (WORK / "index.json").write_text(json.dumps(meta), encoding="utf-8")


class Panels:
    def __init__(self):
        meta = json.loads((WORK / "index.json").read_text(encoding="utf-8"))
        target = WORK / "rows.bin"
        if (meta["version"] != VERSION or meta["fields"] != FIELDS
                or digest(target) != meta["rows_sha256"]):
            raise ValueError("Rebuild the rolling cache")
        self.releases = meta["releases"]
        self.sources = meta["sources"]
        self.forces = meta["forces"]
        self.offsets = meta["offsets"]
        self.data = np.memmap(target, dtype=np.float32, mode="r").reshape(-1, len(FIELDS))

    def panel(self, release, first, last):
        lo, hi = month_id(first), month_id(last)
        slices = [self.data[a:b] for a, b, t in self.offsets[release] if lo <= t <= hi]
        data = pd.DataFrame(np.concatenate(slices), columns=FIELDS)
        if set(data.period.unique()) != set(range(lo, hi + 1)):
            raise ValueError("Unexpected month coverage")
        return data

    def fold(self, release):
        start, end = WINDOWS[release]
        info = self.releases[release]
        verify_date(info["published"], start)
        if info["release"] != release or release >= start:
            raise ValueError("Invalid snapshot")
        first = min(t for a, b, t in self.offsets[release])
        from .data import stamp
        train = self.panel(release, stamp(first), release)
        labels = "2025-11" if release in DEV else "evaluation"
        if labels != "evaluation":
            verify_date(self.releases[labels]["published"], WINDOWS[REPLAY[0]][0])
        test = self.panel(labels, start, end)
        return train, test


if __name__ == "__main__":
    prepare()
