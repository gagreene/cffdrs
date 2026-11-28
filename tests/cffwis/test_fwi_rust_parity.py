"""Installed Rust weather engine versus the NumPy implementation."""

import importlib

import numpy as np
import pytest

from cffdrs.cffwis import python as reference


# ---- array and dtype contracts ----
@pytest.mark.parametrize("dtype", [np.float32, np.int16, np.uint8, np.float64])
@pytest.mark.parametrize("name,values,options", [
    ("dailyDMC", (68, 20, 50, 4), (7,)),
    ("dailyFFMC", (85, 20, 50, 10, 3), ()),
    ("startupDC", (100, 10, 12, 30, 20), (7,)),
])
def test_dtype_sensitive_intermediates(name, values, options, dtype):
    native = importlib.import_module("cffdrs.cffwis.rust")
    args = [np.array([value, value + 1], dtype=dtype) for value in values]
    expected = getattr(reference, name)(*args, *options)
    actual = getattr(native, name)(*args, *options)
    assert expected.dtype == actual.dtype
    # NumPy 1.x retains float32 through several intermediate operations.
    # Eight float32 epsilons cover their accumulated finite rounding.
    tolerance = 8 * np.finfo(np.float32).eps if expected.dtype == np.float32 else 1e-9
    np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)


def test_float32_power_overflow_and_integer_ffmc():
    native = importlib.import_module("cffdrs.cffwis.rust")
    severity = np.array([1.e10, 1.e30], dtype=np.float32)
    weather = [np.array([v, v + 1], dtype=np.uint8) for v in (85, 20, 50, 10, 3)]
    with np.errstate(over="ignore"):
        expected = reference.dailyDSR(severity)
        actual = native.dailyDSR(severity)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    np.testing.assert_allclose(actual, expected, rtol=2e-6, equal_nan=True)
    np.testing.assert_allclose(native.hourlyFFMC(*weather), reference.hourlyFFMC(*weather), rtol=1e-9)


def test_hourly_masked_step_and_equilibrium():
    native = importlib.import_module("cffdrs.cffwis.rust")
    inputs = (np.array([88., 85.]), 20., 50., 10., 0., np.ma.masked_all(2))
    np.testing.assert_allclose(native.hourlyFFMC(*inputs), reference.hourlyFFMC(*inputs), equal_nan=True)


@pytest.mark.parametrize("adjust", [False, True])
def test_latitude_mask_and_unused_shape(adjust):
    native = importlib.import_module("cffdrs.cffwis.rust")
    latitude = np.ma.array([-50., 49., np.nan], mask=[True, False, False])
    prior = np.full(3 if adjust else 2, 123.)
    args = (prior, 20., 0., 7, latitude, adjust)
    np.testing.assert_allclose(native.dailyDC(*args), reference.dailyDC(*args))


# ---- error policy ----
@pytest.mark.parametrize("name,args,policy", [
    ("dailyDC", (1.e7, 20., 0., 7), {"over": "raise", "divide": "raise"}),
    ("dailyDMC", (-10., 20., 50., 0., 7), {"invalid": "raise"}),
    ("dailyDSR", (1.e308,), {"over": "raise"}),
    ("dailyFFMC", (85., 1.e5, 50., 10., 0.), {"over": "raise"}),
    ("dailyFWI", (-1., 80.), {"invalid": "raise", "divide": "raise"}),
    ("dailyISI", (20000., 85., True), {"over": "raise"}),
])
def test_eager_numpy_error_and_state(name, args, policy):
    native = importlib.import_module("cffdrs.cffwis.rust")
    with np.errstate(**policy):
        with pytest.raises(FloatingPointError) as expected:
            getattr(reference, name)(*args)
        expected_state = np.geterr()
    with np.errstate(**policy):
        with pytest.raises(FloatingPointError) as actual:
            getattr(native, name)(*args)
        assert str(actual.value) == str(expected.value)
        assert np.geterr() == expected_state


# ---- lawson calibration ----
def test_modified_lawson_table_requires_python(monkeypatch):
    legacy = importlib.import_module("cffdrs.diurnal_ffmc_lawson")
    native = importlib.import_module("cffdrs.cffwis.rust")
    changed = [row.copy() for row in legacy.MAIN]
    changed[12][21] += 11.
    monkeypatch.setattr(legacy, "MAIN", changed)
    assert reference.diurnalFFMC_lawson(85., 50., 16, 0) == 96.
    with pytest.raises(NotImplementedError, match="Python|python"):
        native.diurnalFFMC_lawson(85., 50., 16, 0)


# ---- numerical parity ----
@pytest.mark.parametrize("name,args", [
    ("dailyBUI", (35., 250.)),
    ("dailyDC", (123., 20., 0., "Jul")),
    ("dailyDMC", (35., 20., 50., 0., 7)),
    ("dailyDSR", (7.,)),
    ("dailyFFMC", (85., 20., 50., 10., 0.)),
    ("dailyFWI", (5., 80.)),
    ("dailyISI", (45., 89., True)),
    ("diurnalFFMC_lawson", (85., 70., 7, 40)),
    ("hourlyFFMC", (85., 20., 50., 10., 0., 0.25, True)),
    ("startupDC", (100., 10., 12., 300., 20., 7)),
])
def test_native_scalar_and_masked_grid(name, args):
    native = importlib.import_module("cffdrs.cffwis.rust")
    for first in (args[0], np.ma.array([[args[0]], [np.nan]], mask=[[False], [True]])):
        inputs = (first, *args[1:])
        expected = getattr(reference, name)(*inputs)
        actual = getattr(native, name)(*inputs)
        assert type(actual) is type(expected)
        assert np.shape(actual) == np.shape(expected)
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10, equal_nan=True)
