"""Installed Rust weather engine versus the NumPy implementation."""

import importlib
import warnings

import numpy as np
import pytest

from cffdrs import _backend
from cffdrs.cffwis import python as reference


# ---- array and dtype contracts ----
@pytest.mark.parametrize("module", ["cffdrs.cffwis.rust", "cffdrs.cffwis"])
@pytest.mark.parametrize("args", [
    pytest.param((30., 20., 40., 0., 7, np.array([-45., 45.]), True), id="latitude"),
    pytest.param((30., np.array([20., 22.]), 40., 0., 7), id="temperature"),
    pytest.param((30., 20., np.array([40., 30.]), 0., 7), id="humidity"),
    pytest.param((np.array([30., 30.]), 20., 40., 0., 7, np.array([[-45., 45.]]), True),
                 id="extra-axis"),
    pytest.param((np.array(30.), 20., 40., np.array(0.), 7), id="zero-dimensional-wet-phase"),
    pytest.param((30., np.array([20., 22.]), np.array([40., 30., 40.]), 0., 7),
                 id="incompatible-dry-inputs"),
    pytest.param((np.array([30., 30., 30.]), np.array([20., 22.]), 40., 0., 7),
                 id="incompatible-wet-and-dry"),
])
def test_daily_dmc_rejects_incompatible_drying_shape(module, args, monkeypatch):
    monkeypatch.setattr(_backend, "_engine", None)
    assert _backend.get_engine().name == "rust"
    implementation = importlib.import_module(module)
    with pytest.raises(ValueError) as expected:
        reference.dailyDMC(*args)
    with pytest.raises(ValueError) as actual:
        implementation.dailyDMC(*args)
    assert str(actual.value) == str(expected.value)


@pytest.mark.parametrize("args", [
    pytest.param((np.array([[30.], [40.]]), 20., np.array([[40., np.nan, 45.]]),
                  np.array([[0., 2., 0.]]), 7, np.array([[-45., 0., 45.]]), True), id="masked-grid"),
    pytest.param((30., 20., 40., 0., 7, np.array([[-45., 45.]]), False), id="unused-latitude"),
    pytest.param((30., np.array([np.nan, np.nan]), 40., 0., 7, np.array([-45., 45.]), True),
                 id="all-missing"),
    pytest.param((np.array(30.), np.array(20.), np.array(40.), np.array(0.), 7), id="zero-dimensional"),
])
def test_daily_dmc_supported_broadcast_shapes(args):
    native = importlib.import_module("cffdrs.cffwis.rust")
    expected = reference.dailyDMC(*args)
    actual = native.dailyDMC(*args)
    assert type(actual) is type(expected)
    assert np.shape(actual) == np.shape(expected)
    np.testing.assert_allclose(actual, expected, rtol=1e-9)


@pytest.mark.parametrize("name,values", [
    ("dailyDC", (0.91710526, 4.6081853, 4.64544)),
    ("dailyDC", (1.3787576, 22.202812, 6.9917464)),
    ("startupDC", (6.2508755, 25.476654, 31.068972, 34.21928, 28.397387)),
    ("startupDC", (86.93655, 5.4410176, 9.188692, 65.32099, 37.005756)),
])
def test_dc_cancellation_at_low_spring_values(name, values):
    native = importlib.import_module("cffdrs.cffwis.rust")
    args = [np.array([value], dtype=np.float32) for value in values]
    expected = getattr(reference, name)(*args, 7)
    actual = getattr(native, name)(*args, 7)
    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=5e-7)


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


def test_low_precision_clipping_and_masks():
    native = importlib.import_module("cffdrs.cffwis.rust")
    half_grid = np.array([85., 100.], dtype=np.float16)
    unsigned_grid = np.array([1, 128], dtype=np.uint32)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for name, args in (
            ("dailyFFMC", (half_grid,) * 5),
            ("dailyISI", (half_grid, half_grid)),
            ("dailyDMC", (*((unsigned_grid,) * 4), 7)),
            ("startupDC", (*((unsigned_grid,) * 5), 7)),
        ):
            expected = getattr(reference, name)(*args)
            actual = getattr(native, name)(*args)
            assert actual.dtype == expected.dtype
            np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
            np.testing.assert_array_equal(actual == 0, expected == 0)
            tolerance = 8 * np.finfo(expected.dtype).eps if expected.dtype.itemsize < 8 else 1e-9
            np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance, equal_nan=True)


# ---- error policy ----
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_daily_fwi_normal_grid_keeps_warning_behavior(dtype):
    native = importlib.import_module("cffdrs.cffwis.rust")
    args = (np.array([12], dtype=dtype), np.array([25], dtype=dtype))
    results = []
    messages = []
    for backend in (reference, native):
        with np.errstate(all="warn"), warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always", RuntimeWarning)
            results.append(backend.dailyFWI(*args))
        messages.append([str(item.message) for item in captured if issubclass(item.category, RuntimeWarning)])
    expected, actual = results
    assert messages[1] == messages[0]
    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(actual, expected, rtol=8 * np.finfo(expected.dtype).eps)


@pytest.mark.parametrize("name,args,policy", [
    ("dailyBUI", (1.e200, 1.e200), {"over": "raise"}),
    ("dailyDC", (1.e7, 20., 0., 7), {"over": "raise", "divide": "raise"}),
    ("dailyDMC", (-10., 20., 50., 0., 7), {"invalid": "raise"}),
    ("dailyDMC", (30000., 20., 50., 0., 7), {"divide": "raise"}),
    ("dailyDSR", (1.e308,), {"over": "raise"}),
    ("dailyFFMC", (85., 1.e5, 50., 10., 0.), {"over": "raise"}),
    ("dailyFFMC", (85., 250., 50., 10., 0.), {"over": "raise"}),
    ("dailyFWI", (-1., 80.), {"invalid": "raise", "divide": "raise"}),
    ("dailyISI", (20000., 85., True), {"over": "raise"}),
    ("dailyISI", (10., -59.49), {"under": "raise"}),
    ("hourlyFFMC", (88., 20., 50., 10., 0., -1.e300), {"over": "raise"}),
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


@pytest.mark.parametrize("name,args", [
    ("dailyBUI", (1.e200, 1.e200)),
    ("dailyFFMC", (85., 250., 50., 10., 0.)),
    ("startupDC", (100., -1., 25., 100., 20., 7)),
])
def test_runtime_warnings_promoted_to_errors(name, args):
    native = importlib.import_module("cffdrs.cffwis.rust")
    for implementation in (reference, native):
        with np.errstate(all="warn"), warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with pytest.raises(RuntimeWarning):
                getattr(implementation, name)(*args)


# ---- lawson calibration ----
def test_lawson_table_dimensions_are_part_of_calibration(monkeypatch):
    legacy = importlib.import_module("cffdrs.diurnal_ffmc_lawson")
    native = importlib.import_module("cffdrs.cffwis.rust")
    monkeypatch.setattr(legacy, "MAIN", np.asarray(legacy.MAIN).ravel())
    with pytest.raises(NotImplementedError, match="Python|python"):
        native.diurnalFFMC_lawson(85., 50., 13, 0)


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
