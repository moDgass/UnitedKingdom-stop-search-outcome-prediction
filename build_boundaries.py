"""Optional rebuild of the simplified offline map from police.uk force KML."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import requests

from search_audit.data import CACHE, ROOT

URL = "https://data.police.uk/data/boundaries/force_kmls.zip"


def simplify(points, tolerance=0.65):
    if len(points) < 3:
        return points.tolist()
    delta = points[-1]-points[0]
    dist = points-points[0]
    along = np.clip((dist*delta).sum(axis=1)/max(float(delta@delta),1e-12),0,1)
    d2 = ((dist-along[:,None]*delta)**2).sum(axis=1)
    i = int(d2.argmax())
    if d2[i] <= tolerance**2:
        return [points[0].tolist(),points[-1].tolist()]
    return simplify(points[:i+1],tolerance)[:-1]+simplify(points[i:],tolerance)


def main():
    CACHE.mkdir(exist_ok=True)
    src = CACHE/"force_kmls.zip"
    if not src.exists():
        response = requests.get(URL,timeout=90)
        response.raise_for_status()
        src.write_bytes(response.content)
    paths = {}
    with zipfile.ZipFile(src) as archive:
        for file in archive.namelist():
            key = Path(file).stem
            if key == "northern-ireland" or not file.endswith(".kml"):
                continue
            rings = []
            root = ET.fromstring(archive.read(file))
            for el in root.findall(".//{*}LinearRing/{*}coordinates"):
                coords = np.array([p.split(",")[:2] for p in el.text.split()],dtype=float)
                xy = (coords-[-6.6,56.05])*[60,-100]
                points = simplify(xy,0.10 if key=="city-of-london" else 0.65)
                if len(points)>3:
                    rings.append("M"+"L".join(f"{x:.1f},{y:.1f}" for x,y in points)+"Z")
            if not rings:
                raise ValueError(f"No boundary for {key}")
            paths[key] = "".join(rings)
    data = dict(source=URL,sha256=hashlib.sha256(src.read_bytes()).hexdigest(),paths=paths)
    (ROOT/"search_audit"/"boundaries.json").write_text(json.dumps(data,sort_keys=True))


if __name__=="__main__":
    main()
