"""Check that published evidence matches the executable project."""
import json

from search_audit.data import ROOT
from search_audit.develop import signature
from search_audit.report import render


def report():
    return json.loads((ROOT/"reports/metrics.json").read_text(encoding="utf8"))


def test_snapshot_consistency():
    d=report()
    assert d["known"]+d["outcomes"][""]==d["records"]==1776593
    assert d["files"]==len(d["monthly"])==1764
    assert d["development"]["winner"]=="blend_platt"
    assert d["development"]["version"]==signature()
    assert all("leak_check" not in f["scores"] for f in d["development"]["folds"])
    assert d["development"]["folds"][-1]["end"] < d["extension"]["start"]
    assert {s["n"] for s in d["extension"]["scores"].values()}=={296209}
    assert all("estimate" not in row or row.get("n",0)>=100 for row in d["monthly"])


def test_forecast_uses_common_support():
    d=report()
    m=d["aggregate"]["extension"]
    assert {v["n"] for v in m.values()}=={239}
    lift=1-m[d["aggregate"]["selected"]]["mae"]/m["latest"]["mae"]
    assert round(lift*100,1)==11.2
    assert len(d["next_month"]["forecasts"])==26


def test_html_matches_metrics(tmp_path):
    target=tmp_path/"proof.html"
    render(report(),target)
    assert target.read_text(encoding="utf8")==(ROOT/"reports/index.html").read_text(encoding="utf8")
    assert "__AUDIT_DATA__" not in target.read_text(encoding="utf8")


def test_notebook_runs_offline(monkeypatch):
    monkeypatch.chdir(ROOT)
    nb=json.loads(next(ROOT.glob("UK*01.ipynb")).read_text(encoding="utf8"))
    state={}
    for cell in nb["cells"]:
        if cell["cell_type"]=="code":
            exec(compile("".join(cell["source"]), "analysis.ipynb","exec"),state)
    assert not state["REBUILD"]
    assert state["winner"]==report()["development"]["winner"]

