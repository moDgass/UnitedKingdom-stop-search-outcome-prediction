"""Collect the published district covariates and the England/Wales holiday calendar."""
import csv
import io
import hashlib
import json
from collections import defaultdict

import requests

from .data import CACHE

BASE = CACHE/"public_inputs"
LAD = ("https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services/"
       "Local_Authority_Districts_December_2021_UK_BGC_2022/FeatureServer/0/query")
ONS = "https://download.ons.gov.uk/downloads/datasets/{}/editions/2021/versions/4.csv"
HOLIDAYS = "https://www.gov.uk/bank-holidays.json"


def fetch():
    BASE.mkdir(parents=True,exist_ok=True)
    sources = {}
    def get(name,url,params=None):
        p=BASE/name
        if not p.exists():
            r=requests.get(url,params=params,timeout=120)
            r.raise_for_status()
            p.write_bytes(r.content)
        data=p.read_bytes()
        sources[name]={"sha256":hashlib.sha256(data).hexdigest(),"url":url,"params":params}
        return data.decode("utf-8-sig")

    def table(key):
        stream=io.StringIO(get(key+".csv",ONS.format(key)))
        reader=csv.reader(stream)
        next(reader)
        return list(reader)

    densities={r[0]:float(r[-1]) for r in table("TS006")}
    counts=defaultdict(dict)
    for r in table("TS011"):
        if int(r[2])>0:
            counts[r[0]][int(r[2])]=int(r[-1])
    if set(densities)!=set(counts) or len(counts)<300:
        raise ValueError("Check ONS codes")
    deprivation={code:sum(v[dim] for dim in (3,4,5))/sum(v.values()) for code,v in counts.items()}
    events=json.loads(get("bank.json",HOLIDAYS))["england-and-wales"]["events"]
    holidays=sorted(e["date"] for e in events if "2023-04"<=e["date"][:7]<="2026-12")
    params={"where":"LAD21CD LIKE 'E%' OR LAD21CD LIKE 'W%'","outFields":"LAD21CD",
            "outSR":"4326","returnGeometry":"true","geometryPrecision":"5","f":"geojson"}
    geo=json.loads(get("lad.json",LAD,params))
    codes=[f["properties"]["LAD21CD"] for f in geo["features"]]
    if set(codes)!=set(counts) or len(set(codes))!=len(codes):
        raise ValueError(f"Boundary mismatch: {set(codes)^set(counts)}")
    data=dict(holidays=holidays,density=densities,deprivation=deprivation,sources=sources)
    (BASE/"context.json").write_text(json.dumps(data,sort_keys=True))
    print(len(codes),"districts",len(holidays),"holidays")


if __name__=="__main__":
    fetch()

