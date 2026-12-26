"""Validate monthly files, retain a content manifest, and compact categorical tokens."""
from array import array
from collections import Counter, defaultdict
import csv
from datetime import datetime
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ZoneInfo("Europe/London")
RAW = ROOT / "UK Stop and Search Data, February 2023 to January 2026"
UPDATE = ROOT / "data" / "extension"
CACHE = ROOT / ".cache"
NFA = "A no further action disposal"
KNOWN = {NFA, "Arrest", "Community resolution", "Summons / charged by post",
         "Penalty Notice for Disorder", "Caution (simple or conditional)",
         "Khat or Cannabis warning"}
FIELDS = ("Type", "Legislation", "Object of search", "Officer-defined ethnicity",
          "Outcome linked to object of search")
# Column positions in the local compact cache. Only explicit feature lists reach models.
TIME, Y, REPEAT, FORCE, TYPE, LAW, OBJECT, AUDIT, LINK, WEEKDAY, HOUR, MONTH = range(12)
HEADER = ("Type,Date,Part of a policing operation,Policing operation,Latitude,Longitude,"
          "Gender,Age range,Self-defined ethnicity,Officer-defined ethnicity,Legislation,"
          "Object of search,Outcome,Outcome linked to object of search,"
          "Removal of more than just outer clothing").split(",")
PATTERN = re.compile(r"(\d{4}-\d\d)-([a-z0-9-]+)-stop-and-search\.csv")


def month_id(key):
    d = datetime.strptime(key, "%Y-%m")
    return 12*(d.year-2023) + d.month-1


def stamp(t):
    return f"{2023+int(t)//12}-{1+int(t)%12:02d}"


def label(value):
    if not value.strip():
        return None
    if value not in KNOWN:
        raise ValueError(f"Unmapped outcome {value!r}")
    return int(value != NFA)


def inventory(roots):
    found = {}
    for root in roots:
        if not root.is_dir():
            raise FileNotFoundError(root)
        for path in root.rglob("*.csv"):
            match = PATTERN.fullmatch(path.name)
            if not match or path.parent.name != match[1]:
                raise ValueError(f"Unexpected CSV path: {path}")
            if path.name in found:
                raise ValueError(f"Repeated file: {path.name}")
            found[path.name] = path
    if not found:
        raise ValueError("No source files")
    return [found[k] for k in sorted(found)]


def parse(files):
    levels = defaultdict(dict)
    counts = Counter()
    data = array("H")
    manifest = []
    for path in files:
        period, force = PATTERN.fullmatch(path.name).groups()
        time = month_id(period)
        force_id = levels["force"].setdefault(force, len(levels["force"]))
        raw = path.read_bytes()
        reader = csv.reader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
        header = next(reader, [])
        if sorted(header) != sorted(HEADER):
            raise ValueError(f"{path.name}: schema changed")
        cols = [(header.index(name), levels[name]) for name in FIELDS]
        dt, target = header.index("Date"), header.index("Outcome")
        seen = set()
        total = missing = repeats = positive = boundary = 0
        for row in reader:
            total += 1
            try:
                if len(row) != len(header):
                    raise ValueError("Wrong number of fields")
                d = datetime.fromisoformat(row[dt])
                if d.tzinfo is None:
                    raise ValueError("Missing UTC offset")
                d = d.astimezone(LOCAL)
                if 12*(d.year-2023)+d.month-1 != time:
                    if row[dt][:7] != period:
                        raise ValueError("Neither recorded nor local date in file month")
                    boundary += 1
                y = label(row[target])
            except ValueError as exc:
                raise ValueError(f"{path.name} row {reader.line_num}: {exc}") from exc
            key = tuple(row)
            repeat = int(key in seen)
            repeats += repeat
            seen.add(key)
            counts[row[target].strip()] += 1
            if y is None:
                missing += 1
                continue
            positive += y
            codes = [mapping.setdefault(row[i], len(mapping)) for i, mapping in cols]
            data.extend((time, y, repeat, force_id, *codes, d.weekday(), d.hour, time%12+1))
        manifest.append(dict(month=period, force=force, rows=total, missing=missing,
                             repeats=repeats, positive=positive, boundary=boundary,
                             sha256=sha256(raw).hexdigest()))
    a = np.frombuffer(data, dtype=np.uint16).reshape(-1, 12)
    if len(a) == 0:
        raise ValueError("No known outcomes")
    return a, dict(levels=levels, outcomes=counts, files=manifest)


def load(roots, cache=CACHE):
    files = inventory(roots)
    digest = sha256(Path(__file__).read_bytes())
    for path in files:
        digest.update(path.name.encode())
        digest.update(sha256(path.read_bytes()).digest())
    key = digest.hexdigest()
    cache.mkdir(exist_ok=True, parents=True)
    path = cache / f"{key}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            return saved["records"], json.loads(str(saved["meta"]))
    a, meta = parse(files)
    check = sha256(Path(__file__).read_bytes())
    for f, info in zip(files, meta["files"], strict=True):
        check.update(f.name.encode())
        check.update(bytes.fromhex(info["sha256"]))
    if check.hexdigest() != key:
        raise ValueError("Source changed while parsing")
    meta["fingerprint"] = key
    temp = path.with_suffix(".partial.npz")
    np.savez(temp, records=a, meta=json.dumps(meta))
    temp.replace(path)
    return a, meta

