import csv
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from search_audit.aggregate import monthly, wilson, forecast
from search_audit.cloud import verify_run
from search_audit.data import (HEADER, NFA, AUDIT, LINK, FORCE, TIME, Y, HOUR, REPEAT,
                               label, load, inventory, stamp, month_id)
from search_audit.features import design, history, rates
from search_audit.models import split, select, score, threshold, evaluate
from search_audit.run import uncertainty


def panel():
    a = np.zeros((960,12),dtype=np.uint16)
    a[:,TIME] = np.repeat(np.arange(1,41),24)
    a[:,FORCE] = np.arange(len(a))%3
    a[:,Y] = np.arange(len(a))%2
    return a


def file_at(tmp_path):
    path = tmp_path/"raw"/"2023-04"/"2023-04-test-stop-and-search.csv"
    path.parent.mkdir(parents=True)
    with path.open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=HEADER)
        w.writeheader()
        for value in ["",NFA,NFA,"Arrest"]:
            w.writerow({"Date":"2023-03-31T23:30:00+00:00","Outcome":value})
    return path


def test_labels():
    assert label(NFA)==0 and label("Arrest")==1
    assert label(" ") is None
    with pytest.raises(ValueError,match="Unmapped"):
        label("unknown new code")


def test_local_date_missing_repeats_and_cache(tmp_path):
    p = file_at(tmp_path)
    roots=[p.parents[1]]
    a, meta = load(roots,tmp_path/"cache")
    assert a[:,HOUR].tolist()==[0,0,0]
    assert a[:,REPEAT].tolist()==[0,1,0]
    assert meta["files"][0]["missing"]==1 and len(a)==3
    np.testing.assert_array_equal(a,load(roots,tmp_path/"cache")[0])
    p.write_text(p.read_text().replace("Arrest","Unmapped"))
    with pytest.raises(ValueError):
        load(roots,tmp_path/"cache")


def test_inventory_rejects_duplicates(tmp_path):
    path = file_at(tmp_path)
    with pytest.raises(ValueError,match="Repeated"):
        inventory([path.parent,path.parent])


@pytest.mark.parametrize("before,after", [("Outcome,","Result,"),("23:30:00+00:00","23:30:00"),
                                          ("2023-03-31","2022-11-30")])
def test_reject_invalid(tmp_path,before,after):
    path=file_at(tmp_path)
    path.write_text(path.read_text().replace(before,after))
    with pytest.raises(ValueError):
        load([path.parent],tmp_path/"cache")


def test_time_keys():
    assert all(month_id(stamp(t))==t for t in range(1,47))


def test_strict_cutoffs():
    a=panel()
    fit,cal,test=split(a,33,37,[1])
    assert a[fit,TIME].max()==27 and a[cal,TIME].min()==28 and a[cal,TIME].max()==30
    assert a[test,TIME].min()==33 and a[test,TIME].max()==36
    assert not (a[fit|cal,FORCE]==1).any() and (a[test,FORCE]==1).all()


def test_future_labels_do_not_change_history():
    a=panel()
    b=a.copy()
    b[b[:,TIME]>=18,Y]=1
    safe = a[:,TIME]<=20
    np.testing.assert_allclose(history(a)[safe],history(b)[safe])
    assert not np.allclose(history(a)[~safe],history(b)[~safe])


@pytest.mark.parametrize("model",["context","no_force","recent","logistic","calendar","catboost"])
def test_prohibited_columns_never_enter_design(model):
    a=panel()
    b=a.copy()
    b[:,[AUDIT,LINK,REPEAT]]=1
    np.testing.assert_allclose(design(a,history(a),model)[0],design(b,history(b),model)[0])


def test_smoothed_fallback():
    a=panel()
    a[-1,FORCE]=40
    assert rates(a,[FORCE],None,50)[-1]==pytest.approx(0.5)


def test_suppression_and_interval():
    cells=monthly([dict(month="2023-04",force="test",rows=110,missing=11,repeats=1,positive=23)])
    assert "observed" not in cells[3,"test"]
    assert "Small sample" in cells[3,"test"]["flags"]
    lower,upper=wilson(30,100)
    assert lower<.3<upper


def test_aggregate_delay_and_coverage():
    c={(i,"f"):dict(n=100,observed=i/20) for i in range(1,18)}
    expected=forecast(c,"f",16)
    assert expected["latest"]==13/20 and expected["seasonal"]==4/20
    for t in [14,15,16,17]:
        c[t,"f"]["observed"]=0
    assert forecast(c,"f",16)==expected
    del c[4,"f"]
    assert forecast(c,"f",16) is None


def test_probabilities_and_single_class():
    assert score(np.array([1,1]),np.array([.3,.7]))["auc"] is None
    assert threshold(np.array([0,1]),np.array([.2,.9]))==.9
    with pytest.raises(ValueError):
        score(np.array([1,1]),np.array([2.,0.]))


def test_two_metrics_required():
    base=dict(brier=.22,ap=.4)
    worse=dict(brier=.2,ap=.39)
    better=dict(brier=.21,ap=.41)
    folds=[dict(context=base,a=worse,b=better)]*3
    assert select(folds)[0]=="b"


def test_cluster_interval():
    y=np.array([0,1,0,1])
    assert uncertainty(y,y,y,np.array([1,1,2,2]))["interval"]==[0.,0.]


def test_evaluation_has_no_label_feedback():
    a=panel()
    masks=split(a,33,37)
    other=a.copy()
    other[masks[2],Y]=1-a[masks[2],Y]
    r,p=evaluate(a,None,masks,["constant","force_object"])
    s,q=evaluate(other,None,masks,["constant","force_object"])
    for name in p:
        np.testing.assert_array_equal(p[name],q[name])
        assert r[name]["calibrated_cut"]["threshold"]==s[name]["calibrated_cut"]["threshold"]


def test_aws_exact_run_and_schema(tmp_path):
    archive=tmp_path/"model.tar.gz"
    archive.write_bytes(b"test")
    client=Mock()
    labels={"no_further_action":0,"other_known":1}
    manifest=dict(job_name="one",job_arn="arn:one",features=["a","b"],class_map=labels,
                  artifact_uri="s3://example/one.tar.gz",sha256=sha256(b"test").hexdigest())
    client.describe_training_job.return_value=dict(TrainingJobName="one",TrainingJobArn="arn:one",
        TrainingJobStatus="Completed",ModelArtifacts={"S3ModelArtifacts":manifest["artifact_uri"]})
    assert verify_run(client,manifest,["a","b"],labels,archive)==manifest["artifact_uri"]
    client.describe_training_job.assert_called_once_with(TrainingJobName="one")
    with pytest.raises(ValueError):
        verify_run(client,manifest,["b","a"],labels,archive)
    with pytest.raises(ValueError):
        verify_run(client,manifest,["a","b"],{},archive)
    client.describe_training_job.return_value["TrainingJobName"]="another"
    with pytest.raises(ValueError):
        verify_run(client,manifest,["a","b"],labels,archive)

