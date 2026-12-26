"""Verify or fetch only search CSVs from pinned monthly police.uk releases."""
import argparse
import zlib
import io
import re
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from search_audit.data import RAW, UPDATE, PATTERN

ARCHIVE = "https://policeuk-data.s3.amazonaws.com/archive/{}.zip"
LOCAL = threading.local()


def byte_range(url, interval, etag=None):
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
        retry = Retry(total=4, backoff_factor=0.6, status_forcelist=[429, 500, 502, 503, 504])
        LOCAL.session.mount("https://", HTTPAdapter(max_retries=retry))
    headers = {"Range": "bytes=" + interval}
    if etag:
        headers["If-Match"] = etag
    with LOCAL.session.get(url, headers=headers, timeout=45, stream=True) as r:
        r.raise_for_status()
        if r.status_code != 206:
            raise RuntimeError("Archive server did not accept partial downloads.")
        start = int(r.headers["Content-Range"].split()[1].split("-")[0])
        return start, r.content, r.headers["ETag"]


def fetch(release, first, dest, expected):
    url = ARCHIVE.format(release)
    offset, tail, version = byte_range(url,"-1500000")
    with zipfile.ZipFile(io.BytesIO(tail)) as archive:
        entries = []
        for f in archive.infolist():
            name = Path(f.filename).name
            match = PATTERN.fullmatch(name)
            if match and first <= match[1] <= release and f.filename == match[1]+"/"+name:
                entries.append(f)
    if len(entries)!=expected or len({f.filename for f in entries})!=expected:
        raise ValueError("Unexpected archive inventory. Check the release before continuing.")

    def download(info):
        out = dest / info.filename
        if out.is_file():
            if zipfile.crc32(out.read_bytes()) != info.CRC:
                raise ValueError(f"Existing CSV differs from pinned archive: {out}")
            return
        start = offset + info.header_offset
        pos, payload, _ = byte_range(url, f"{start}-{start+info.compress_size+1023}", version)
        if pos != start:
            raise ValueError("Unexpected range")
        # Read one member at its local header and check against the central directory CRC.
        if payload[:4] != b"PK\x03\x04" or info.compress_type != zipfile.ZIP_DEFLATED:
            raise ValueError("Unexpected ZIP format")
        name_size = int.from_bytes(payload[26:28], "little")
        extra_size = int.from_bytes(payload[28:30], "little")
        first = 30 + name_size + extra_size
        data = zlib.decompress(payload[first:first+info.compress_size], -15)
        if len(data) != info.file_size or zipfile.crc32(data) != info.CRC:
            raise ValueError(info.filename)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("xb") as stream:
            stream.write(data)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for number, _ in enumerate(pool.map(download, entries), 1):
            if number % 40 == 0:
                print(number, "of", len(entries), flush=True)
    print("Verified", len(entries), "files from", url, version)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--all",action="store_true",help="Include the original 36 months")
    if cli.parse_args().all:
        fetch("2026-01","2023-02",RAW,1459)
    fetch("2026-10","2026-02",UPDATE,305)


if __name__ == "__main__":
    main()
