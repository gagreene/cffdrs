"""The experimental CuPy backend follows the spread when it consumes fuel.

CuPy and a GPU are not needed: a NumPy-backed stand-in is installed as ``cupy`` while the
backend module is imported, which is enough to exercise ``calcTFC``.
"""
import importlib
import sys
import types

import numpy as np
import pytest


def _drop_cupy_backend_modules():
    for name in [m for m in sys.modules if m.startswith('cffdrs.cffbps.cupy')]:
        sys.modules.pop(name, None)


@pytest.fixture
def cupy_core(monkeypatch):
    stand_in = types.ModuleType('cupy')
    stand_in.__dict__.update({k: getattr(np, k) for k in dir(np) if not k.startswith('__')})
    stand_in.asnumpy = np.asarray
    stand_in.cuda = types.SimpleNamespace(Device=lambda *a, **k: None, runtime=types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, 'cupy', stand_in)
    _drop_cupy_backend_modules()
    yield importlib.import_module('cffdrs.cffbps.cupy.core')
    _drop_cupy_backend_modules()


# ---- cupy consumption tests ----

@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_calc_tfc_consumes_no_fuel_without_spread(cupy_core, dtype):
    fbp = object.__new__(cupy_core.FBP)
    fbp.hfros = np.array([0.0, np.nan, 2.0], dtype=dtype)
    fbp.ffc = np.array([1.0, 1.0, 1.0], dtype=dtype)
    fbp.wfc = np.array([np.nan, 1.0, 1.0], dtype=dtype)
    fbp.sfc = np.array([2.0, 2.0, 2.0], dtype=dtype)
    fbp.cfc = np.array([0.5, 0.5, 0.5], dtype=dtype)
    fbp.calcTFC()
    np.testing.assert_array_equal(fbp.ffc, [0, np.nan, 1])
    np.testing.assert_array_equal(fbp.wfc, [0, np.nan, 1])
    np.testing.assert_array_equal(fbp.sfc, [0, np.nan, 2])
    np.testing.assert_array_equal(fbp.cfc, [0, np.nan, 0.5])
    np.testing.assert_array_equal(fbp.tfc, [0, np.nan, 2.5])
    assert fbp.tfc.dtype == dtype


# ---- wheat routing tests ----
@pytest.mark.parametrize('fuel', [30, 'WHEAT_HARVESTED', np.array([2, 32]),
                                  np.array(['C2', 'WHEAT_UNHARVESTED'])])
def test_cupy_rejects_wheat_before_other_inputs(cupy_core, fuel):
    fbp = cupy_core.FBP()
    with pytest.raises(NotImplementedError, match='Wheat fuel types'):
        fbp.initialize(fuel_type=fuel, temp=30, rh=20)
    with pytest.raises(NotImplementedError, match='Wheat fuel types'):
        fbp.setParams({'fuel_type': fuel})
    with pytest.raises(NotImplementedError, match='Wheat fuel types'):
        fbp.fuel_type = fuel


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('fuel', 'curing'), [(2, 80.0), (14, 1e-18)])
def test_flat_slope_uses_input_wind_exactly(cupy_core, dtype, fuel, curing):
    fbp = cupy_core.FBP(cupy_float_type=dtype)
    fields = ['wse1', 'wse2', 'wse', 'wsx', 'wsy', 'wsv', 'raz', 'isf', 'fF', 'hfros']
    fbp.initialize(
        fuel_type=fuel, gcf=curing, wx_date=20230715, lat=55., long=-110., elevation=100., bui=80.,
        slope=np.array([0., 0., 0., 10., 0., 0.]), aspect=np.array([0., 137., np.nan, np.nan, 270., 270.]),
        wd=np.array([14., 14., 14., 14., 14., np.nan]), ws=np.array([20.125, 20.125, 0., 20.125, 20.125, 20.125]),
        ffmc=np.array([0., 0., 0., 0., np.nan, 90.]), out_request=fields,
    )
    with np.errstate(divide='ignore', invalid='ignore'):
        result = dict(zip(fields, fbp.runFBP(), strict=True))

    np.testing.assert_array_equal(result['wse1'][:3], [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(result['wse'][:3], [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(result['wsv'][:3], [20.125, 20.125, 0.0])
    np.testing.assert_array_equal(result['isf'][:3], fbp.isz[:3])
    np.testing.assert_allclose(result['wse2'][:3], [29.0637087651544] * 3)
    assert result['raz'][2] == 0.0
    assert np.isnan(result['wse'][4])
    for field in fields:
        assert result[field][0] == result[field][1]
    for field in ('wsx', 'wsy', 'wsv', 'raz', 'hfros'):
        assert np.isnan(result[field][3:]).all()


def test_set_params_fmc_gives_the_matching_fme(cupy_core):
    fbp = object.__new__(cupy_core.FBP)
    fbp.fmc = np.array([0.0])
    fbp.fme = np.array([0.0])
    fbp.setParams({'fmc': 100.0})
    expected = 1000 * (1.5 - 0.00275 * 100.0) ** 4 / (460 + 25.9 * 100.0)
    np.testing.assert_allclose(fbp.fme, [expected], rtol=1e-12)
    for update in ({'fmc': 100.0, 'fme': 0.7}, {'fme': 0.7, 'fmc': 100.0}):   # an explicit fme wins, in either order
        fbp.setParams(update)
        np.testing.assert_array_equal(fbp.fme, [0.7])
