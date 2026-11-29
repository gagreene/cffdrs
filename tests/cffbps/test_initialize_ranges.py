"""Public API tests for CPU FBP initialization range policies."""

import warnings

import numpy as np
import pytest

from cffdrs import cffbps
from cffdrs.cffbps.python import FBP as PythonFBP

_BASE = dict(fuel_type=2, wx_date=20230615, lat=55.0, long=-110.0, elevation=500.0,
             slope=40.0, aspect=270.0, ws=20.0, wd=0.0, ffmc=90.0, bui=80.0,
             out_request=['ws', 'ffmc', 'hros'])


# ---- helpers ----
@pytest.fixture(params=['python', 'rust', 'automatic', 'automatic-python', 'automatic-rust'])
def backend(request):
    mode = request.param
    if mode in ('rust', 'automatic-rust'):
        try:
            from cffdrs.cffbps.rust import FBP as RustFBP
        except ImportError as error:
            pytest.skip(str(error))
        if mode == 'rust':
            return RustFBP, {}
    if mode == 'python':
        return PythonFBP, {}
    if mode == 'automatic':
        return cffbps.FBP, {}
    return cffbps.FBP, {'backend': mode.removeprefix('automatic-')}


# ---- clipping ----
def test_initialize_clip_reports_outliers_with_original_range(backend):
    model_type, selection = backend
    model = model_type()
    reference = model_type()
    fuel = np.full((2, 2), 2)
    source = np.array([[-10.0, 101.0000001], [105.0, 90.0]])
    corrected = np.array([[0.0, 101.0], [101.0, 90.0]])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.initialize(**{**_BASE, 'fuel_type': fuel, 'ffmc': source},
                         out_of_range='clip', **selection)
    reference.initialize(**{**_BASE, 'fuel_type': fuel, 'ffmc': corrected}, **selection)

    reports = [item.message.diagnostic for item in caught if isinstance(item.message, cffbps.InputRangeWarning)]
    assert len(reports) == 1
    assert reports[0].input_name == 'ffmc'
    assert reports[0].valid_range == (0.0, 101.0)
    assert reports[0].count == 2
    assert reports[0].original_range == (-10.0, 105.0)
    np.testing.assert_array_equal(source, [[-10.0, 101.0000001], [105.0, 90.0]])
    for got, want in zip(model.runFBP(), reference.runFBP(), strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-12)


# ---- defaults ----
def test_initialize_rejects_unknown_range_policy(backend):
    model_type, selection = backend
    with pytest.raises(ValueError, match="out_of_range must be 'error' or 'clip'"):
        model_type().initialize(**_BASE, out_of_range='ignore', **selection)


def test_initialize_default_error_reports_broadcast_valid_cell_coordinates(backend):
    model_type, selection = backend
    fuel = np.ma.array([[2, 2, 0], [2, 19, 20]], mask=[[False, True, False], [False, False, False]])
    model = model_type()
    with pytest.raises(ValueError) as caught:
        model.initialize(**{**_BASE, 'fuel_type': fuel, 'ws': -9999.0}, **selection)

    error = caught.value
    assert isinstance(error, cffbps.InputRangeError)
    assert error.input_name == 'ws'
    assert error.count == 4
    assert error.indices == ((0, 0), (1, 0), (1, 1), (1, 2))
    assert error.values == (-9999.0,) * 4
    assert error.likely_nodata == (-9999,)
    if hasattr(model, 'backend_in_use'):
        assert model.backend_in_use is None


def test_initialize_default_error_reports_signed_longitude(backend):
    model_type, selection = backend
    with pytest.raises(ValueError) as caught:
        model_type().initialize(**{**_BASE, 'long': -181.0}, **selection)

    error = caught.value
    assert isinstance(error, cffbps.InputRangeError)
    assert error.valid_range == (-180.0, 180.0)
    assert error.values == (-181.0,)
    assert error.indices == ((),)


# ---- dtypes ----
@pytest.mark.parametrize('dtype', [np.float32, np.int16, np.uint8])
def test_valid_grid_inputs_keep_previous_output_dtype(backend, dtype):
    model_type, selection = backend
    model = model_type()
    fields = ['ws', 'ffmc', 'bui']
    values = np.array([[12, 25]], dtype=dtype)
    model.initialize(**(_BASE | dict.fromkeys(fields, values) | {'out_request': fields}), **selection)
    initial = model.runFBP()
    updated = values + 1
    model.setParams(dict.fromkeys(fields, updated))

    for supplied, outputs in ((values, initial), (updated, model.runFBP())):
        expected_dtype = np.ma.where(supplied < 0, 0, supplied).dtype
        for result in outputs:
            assert result.dtype == expected_dtype
            np.testing.assert_array_equal(result, supplied)


def test_rust_masked_integer_wind_keeps_previous_export():
    rust = pytest.importorskip('cffdrs.cffbps.rust')
    supplied = np.ma.array([[30, 70]], dtype=np.int16, mask=[[False, True]])
    expected_dtype = np.ma.where(supplied < 0, 0, supplied).dtype
    model = rust.FBP()
    model.initialize(**(_BASE | {'ws': supplied, 'out_request': ['ws']}))

    with np.errstate(invalid='ignore'):
        expected = np.array([[30.0, np.nan]]).astype(expected_dtype)
        actual, = model.runFBP()

    assert actual.dtype == expected_dtype
    np.testing.assert_array_equal(actual, expected)


# ---- lifecycle ----
def test_range_error_during_reinitialize_preserves_existing_model(backend):
    model_type, selection = backend
    model = model_type()
    model.initialize(**_BASE, **selection)
    baseline = model.runFBP()

    with pytest.raises(ValueError) as caught:
        model.initialize(**{**_BASE, 'ffmc': 105.0}, **selection)
    assert isinstance(caught.value, cffbps.InputRangeError)
    np.testing.assert_allclose(model.runFBP(), baseline, rtol=1e-9, atol=1e-12)


def test_clip_warning_promoted_to_error_preserves_existing_model(backend):
    model_type, selection = backend
    model = model_type()
    model.initialize(**_BASE, **selection)
    baseline = model.runFBP()

    with warnings.catch_warnings():
        warnings.simplefilter('error', cffbps.InputRangeWarning)
        with pytest.raises(cffbps.InputRangeWarning):
            model.initialize(**{**_BASE, 'ffmc': 105.0}, out_of_range='clip', **selection)

    np.testing.assert_allclose(model.runFBP(), baseline, rtol=1e-9, atol=1e-12)


# ---- masks and shape ----
def test_initialize_tolerance_keeps_masked_and_nan_cells_missing(backend):
    model_type, selection = backend
    model = model_type()
    fuel = np.ma.array([[2, 2, 2, 2]], mask=[[False, False, False, True]])
    ffmc = np.ma.array([[101.0000001, np.nan, -9999.0, 65535.0]], mask=[[False, False, True, False]])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.initialize(**{**_BASE, 'fuel_type': fuel, 'ffmc': ffmc}, **selection)
    assert not any(isinstance(item.message, cffbps.InputRangeWarning) for item in caught)

    _, checked_ffmc, _ = model.runFBP()
    np.testing.assert_array_equal(checked_ffmc, [[101.0, np.nan, np.nan, np.nan]])


def test_initialize_checks_array_shape_before_value_range(backend):
    model_type, selection = backend
    with pytest.raises(ValueError, match='same dimensions'):
        model_type().initialize(**{**_BASE, 'fuel_type': np.full((2, 3), 2),
                                   'ffmc': np.array([[-9999.0, 90.0]])}, **selection)
