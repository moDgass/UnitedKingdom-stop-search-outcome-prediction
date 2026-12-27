"""Recover the police data as published before each evaluation window."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from email.utils import parsedate_to_datetime
import hashlib
import io
import json
from pathlib import Path
import zipfile
import zlib

import requests

from .data import CACHE, PATTERN, RAW, UPDATE
from fetch_update import ARCHIVE, byte_range

# Latest archived inputs, observation end and first scoring month.
ORIGINS = {"2025-01":"2025-07", "2025-06":"2025-09", "2025-11":"2026-02"}
# First full month after each archive was available. A release can serve
# multiple scoring months when there was no intervening publication.
ROLLING = {"2025-04":"2025-07", "2025-05":"2025-08", "2025-06":"2025-09",
           "2025-07":"2025-10", "2025-08":"2025-11", "2025-11":"2026-02",
           "2026-01":"2026-03", "2026-03":"2026-05", "2026-04":"2026-07",
           "2026-05":"2026-08", "2026-06":"2026-09", "2026-08":"2026-10"}
STORE = CACHE / "vintages"


def original_path(name):
    root = RAW if name[:7] <= "2026-01" else UPDATE
    return root / name[:7] / name


def verify_date(published, first):
    if date.fromisoformat(published) >= date.fromisoformat(first+"-01"):
        raise ValueError("Archive timestamp must precede the first evaluation month")


def get_vintage(release, first):
    url = ARCHIVE.format(release)
    header = requests.head(url,timeout=45)
    header.raise_for_status()
    published = parsedate_to_datetime(header.headers["Last-Modified"]).date().isoformat()
    verify_date(published,first)
    offset, tail, etag = byte_range(url,"-1500000",header.headers["ETag"])
    target = STORE / release
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(tail)) as z:
        entries = [i for i in z.infolist() if PATTERN.fullmatch(Path(i.filename).name)
                   and "2023-04"<=i.filename[:7]<=release]

    def acquire(info):
        name = Path(info.filename).name
        if info.filename != name[:7]+"/"+name:
            raise ValueError(name)
        original = original_path(name)
        saved = target / name
        for choice in [original, saved]:
            if choice.exists() and valid(choice.read_bytes(),info):
                path = choice
                break
        else:
            start = offset+info.header_offset
            pos, chunk, _ = byte_range(url,f"{start}-{start+info.compress_size+1023}",etag)
            if (pos!=start or chunk[:4]!=b"PK\x03\x04"
                    or info.compress_type!=zipfile.ZIP_DEFLATED):
                raise ValueError("Invalid ZIP member")
            skip = 30+int.from_bytes(chunk[26:28],"little")+int.from_bytes(chunk[28:30],"little")
            raw = zlib.decompress(chunk[skip:skip+info.compress_size],-15)
            if not valid(raw,info):
                raise ValueError(name)
            saved.write_bytes(raw)
            path = saved
        return dict(name=name, original=path==original, digest=hashlib.sha256(path.read_bytes()).hexdigest())

    with ThreadPoolExecutor(4) as pool:
        records = list(pool.map(acquire,entries))
    if len({r["name"] for r in records})!=len(records) or not records:
        raise ValueError("Missing or duplicate source files")
    manifest = dict(release=release, first=first,published=published,etag=etag,records=records)
    (target/"index.json").write_text(json.dumps(manifest,sort_keys=True))
    print(release,published,len(records),"files,",sum(not i["original"] for i in records),
          "earlier or different files recovered",flush=True)


def valid(raw, info):
    return len(raw)==info.file_size and zlib.crc32(raw)==info.CRC


def read_vintage(release):
    target = STORE/release
    m = json.loads((target/"index.json").read_text())
    first = (ORIGINS | ROLLING)[release]
    verify_date(m["published"],first)
    if release!=m["release"] or first!=m["first"]:
        raise ValueError("Archive mismatch")
    files = []
    for item in m["records"]:
        name = item["name"]
        if not PATTERN.fullmatch(name) or not "2023-04"<=name[:7]<=release:
            raise ValueError(name)
        path = original_path(name) if item["original"] else target/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=item["digest"]:
            raise ValueError(f"Changed source {name}")
        files.append(path)
    return sorted(files,key=lambda p:p.name),m


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rolling", action="store_true", help="Fetch the rolling study releases")
    for key,start in (ROLLING if parser.parse_args().rolling else ORIGINS).items():
        get_vintage(key,start)

