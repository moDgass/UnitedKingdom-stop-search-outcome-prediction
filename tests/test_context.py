import json
import numpy as np
import pytest
from search_audit.data import ROOT
from search_audit.vintages import verify_date
from search_audit.optimize import VIEWS, best_cut, options, OUT


def test_published_before_window():
    verify_date("2025-08-12","2025-09")
    with pytest.raises(ValueError):
        verify_date("2025-09-01","2025-09")


def test_no_label_inputs():
    for cols in VIEWS.values():
        assert not set(cols).intersection({"Outcome","action","arrest","period","LINK","AUDIT"})
    for w in options().values():
        assert np.isclose(sum(w),1) and min(w)>=0


def test_calibration_only_grid():
    y=np.array([0,1,1,0])
    p=np.array([.46,.54,.51,.38])
    assert np.array_equal(p>=best_cut(y,p),y)


def test_preserved_selection():
    plan=json.loads((OUT/"selection.json").read_text())
    report=json.loads((OUT/"comparison.json").read_text())
    assert report["choice"]==plan["winner"]
    assert report["weights"]==plan["weights"]
    assert report["chosen"]["n"]==296209
    assert len(report["months"])==9
    assert report["paired"]["force"]["added_correct"]==report["paired"]["period"]["added_correct"]

