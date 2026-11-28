"""Public imports and mutable FWI calibration data."""

import importlib
import inspect

import numpy as np
import pytest

from cffdrs import cffwis


# ---- calendar ----
@pytest.mark.parametrize("name,args", [
    ("dailyDC", (123., 20., 0.)),
    ("dailyDMC", (55., 20., 50., 0.)),
    ("startupDC", (100., 10., 12., 300., 20.)),
])
def test_month_mapping_replacement(monkeypatch, name, args):
    reference = importlib.import_module("cffdrs.cffwis.python")
    monkeypatch.setattr(cffwis, "month_dict", {"custom": 7})
    method = getattr(reference, name)
    assert method(*args, "custom") == method(*args, 7)
    cffwis.month_dict["next"] = 8
    assert method(*args, "next") == method(*args, 8)


# ---- compatibility imports ----
def test_legacy_lawson_module_is_canonical():
    legacy = importlib.import_module("cffdrs.diurnal_ffmc_lawson")
    canonical = importlib.import_module("cffdrs.cffwis.python.diurnal_ffmc_lawson")
    assert legacy is canonical
    assert np.isclose(legacy.hourly_ffmc_lawson_vectorized(85., 70., 7, 10), 72.25)


def test_public_signatures_match_reference():
    reference = importlib.import_module("cffdrs.cffwis.python")
    for name in reference.__all__:
        assert inspect.signature(getattr(cffwis, name)) == inspect.signature(getattr(reference, name))
