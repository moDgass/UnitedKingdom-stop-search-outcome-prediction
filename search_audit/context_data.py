"""Join coarsened public attributes locally. No coordinates, addresses or demographics saved."""
import csv
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import shapely

from .context_sources import BASE
from .data import CACHE, UPDATE, PATTERN, HEADER, KNOWN, NFA, month_id
from .vintages import read_vintage, ORIGINS

PANELS=CACHE/"panels"
TOKENS=["force","type","law","object","district"]
BASIC=["force","type","law","object","weekday","hour","month"]
CALENDAR=["holiday","eve","day","weekend_night","daylight","hour_sin","hour_cos"]
PLACE=["district","density","deprivation"]
# These are the only input CSV columns inspected beyond the schema.
READ=["Date","Type","Legislation","Object of search","Latitude","Longitude","Outcome"]


class Districts:
    def __init__(self,base):
        self.data=json.loads((base/"context.json").read_text())
        geo=json.loads((base/"lad.json").read_text())
        codes=[f["properties"]["LAD21CD"] for f in geo["features"]]
        shapes=shapely.from_geojson([json.dumps(f["geometry"]) for f in geo["features"]])
        self.tree=shapely.STRtree(shapes)
        self.codes=np.array(codes)
        self.holidays=set(self.data["holidays"])

    def assign(self,lat,lon):
        result=np.full(len(lat),"",dtype="U9")
        valid=np.flatnonzero(np.isfinite(lat)&np.isfinite(lon))
        points=shapely.points(lon[valid],lat[valid])
        pos,idx=self.tree.query(points,predicate="within")
        if len(pos):
            unique=np.bincount(pos)[pos]==1
            result[valid[pos[unique]]]=self.codes[idx[unique]]
        return result


def build(files, districts):
    # Read each source once, irrespective of which historical snapshots share it.
    rows=[]
    ids={c:{} for c in TOKENS}
    manifest={}
    holidays=districts.holidays
    for i,path in enumerate(files):
        period,force=PATTERN.fullmatch(path.name).groups()
        t=month_id(period)
        digest=sha256(path.read_bytes()).hexdigest()
        with path.open(encoding="utf-8-sig",newline="") as f:
            reader=csv.reader(f,strict=True)
            header=next(reader)
            if sorted(header)!=sorted(HEADER):
                raise ValueError(path.name)
            ix=[header.index(c) for c in READ]
            start=len(rows)
            for r in reader:
                if len(r)!=len(header):
                    raise ValueError(path.name)
                stamp,kind,law,obj,lat,lon,y=[r[j] for j in ix]
                if not y.strip():
                    continue
                if y not in KNOWN:
                    raise ValueError(y)
                dt=datetime.fromisoformat(stamp)
                if dt.tzinfo is None:
                    raise ValueError(stamp)
                local=dt.astimezone(ZoneInfo("Europe/London"))
                if stamp[:7]!=period and local.date().isoformat()[:7]!=period:
                    raise ValueError(stamp)
                day=local.date()
                codes=[ids[key].setdefault(token,len(ids[key]))
                       for key,token in zip(TOKENS,[force,kind,law,obj])]
                rows.append((*codes,day.weekday(),local.hour,day.month,
                        day.isoformat() in holidays,(day+timedelta(days=1)).isoformat() in holidays,
                        day.day, (day.weekday()-(local.hour<5))%7 in (4,5),
                        (day-day.replace(month=1,day=1)).days, float(lat or "nan"),
                        float(lon or "nan"),int(y!=NFA),int(y=="Arrest"),t))
            manifest[str(path)]=dict(start=start,stop=len(rows),sha256=digest)
        if len(rows)>90000 or i==len(files)-1:
            yield compact(rows,districts,ids),manifest.copy()
            rows.clear()
            manifest.clear()


def compact(rows,districts,ids):
    a=np.asarray(rows,dtype=np.float64)
    pos=districts.assign(a[:,12],a[:,13])
    district=[ids["district"].setdefault(k,len(ids["district"])) if k else -1 for k in pos]
    density=[districts.data["density"].get(k,np.nan) for k in pos]
    depr=[districts.data["deprivation"].get(k,np.nan) for k in pos]
    # Approximate solar elevation at the centre of England and Wales using civil time.
    declination=np.radians(23.44)*np.sin(2*np.pi*(a[:,11]-80)/365.25)
    light=np.sin(np.radians(52))*np.sin(declination)+np.cos(np.radians(52))*np.cos(declination)*np.cos(
        np.pi*(a[:,5]-12)/12)
    return np.column_stack((a[:,:11],light,np.sin(a[:,5]*np.pi/12),np.cos(a[:,5]*np.pi/12),
                            district,density,depr,a[:,14:])).astype(np.float32)


def prepare():
    PANELS.mkdir(exist_ok=True)
    sources={r:read_vintage(r)[0] for r in ORIGINS}
    sources["evaluation"]=sorted(UPDATE.rglob("*.csv"))
    if len(sources["evaluation"])!=305:
        raise ValueError("Expected verified extension from fetch_update.py")
    files=list(dict.fromkeys(p for group in sources.values() for p in group))
    lookup={}
    context=Districts(BASE)
    for i,(block,index) in enumerate(build(files,context)):
        np.save(PANELS/f"{i}.npy",block)
        lookup.update({p:dict(block=i,**v) for p,v in index.items()})
        print(i,len(block),flush=True)
    index={r:[lookup[str(p)] for p in batch] for r,batch in sources.items()}
    index["version"]=sha256(Path(__file__).read_bytes()).hexdigest()
    (PANELS/"manifest.json").write_text(json.dumps(index))


def load_panel(release):
    index=json.loads((PANELS/"manifest.json").read_text())
    if sha256(Path(__file__).read_bytes()).hexdigest()!=index["version"]:
        raise ValueError("Source builder changed. Rebuild panels.")
    items=index[release]
    chunks={i:np.load(PANELS/f"{i}.npy",mmap_mode="r") for i in {m["block"] for m in items}}
    data=np.concatenate([chunks[m["block"]][m["start"]:m["stop"]] for m in items])
    return pd.DataFrame(data,columns=BASIC+CALENDAR+PLACE+["action","arrest","period"])


if __name__=="__main__":
    prepare()

