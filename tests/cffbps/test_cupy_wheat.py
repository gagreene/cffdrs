"""CuPy wheat acceptance against the pinned ConPyro class fixture."""

import json
from pathlib import Path

import numpy as np
import pytest
from test_cupy_consumption import cupy_core as cupy_core

from cffdrs.cffbps.common.inputs import WheatInputWarning

_FIXTURE = json.loads((Path(__file__).parent / 'data/golden/conpyro_wheat_snapshot.json').read_text(encoding='utf-8'))
_BASE = dict(wx_date=20230701, lat=55., long=-110., elevation=500., slope=40., aspect=180., ws=20., wd=270.)
pytestmark = pytest.mark.filterwarnings('ignore:Wheat consumed load')


# ---- wheat tests ----
@pytest.mark.parametrize('row', _FIXTURE['class_cases'], ids=lambda row: f"{row['fuel']}-{row['case']}")
def test_cupy_wheat_pipeline_matches_reference(cupy_core, row):
    model = cupy_core.FBP(cupy_float_type=np.float64)
    settings = {name: np.nan if value is None else value for name, value in row['inputs'].items()}
    expected = row['cffdrs_outputs']
    model.initialize(**(_BASE | settings), fuel_type=row['fuel'], out_request=list(expected))
    want = [np.nan if value is None else value for value in expected.values()]
    with np.errstate(all='ignore'):
        np.testing.assert_allclose(model.runFBP(), want, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(model.runFBP(), want, rtol=1e-10, atol=1e-10)


def test_cupy_mixed_wheat_grid_keeps_legacy_cells(cupy_core):
    fields = ['hfros', 'sfc', 'hfi', 'wsv', 'fire_type']
    legacy = cupy_core.FBP(cupy_float_type=np.float64)
    legacy.initialize(**_BASE, fuel_type=cupy_core.cp.asarray([2, 14, 2, 14, 2]), ffmc=90., bui=80.,
                      out_request=fields)
    mixed = cupy_core.FBP(cupy_float_type=np.float64)
    mixed.initialize(**_BASE, fuel_type=np.array(['C2', 'O1a', 'WHEAT_UNHARVESTED',
                                                'WHEAT_HARVESTED', 'WHEAT_BALED']),
                     ffmc=np.array([90., 90., np.nan, np.nan, np.nan]),
                     bui=np.array([80., 80., np.nan, np.nan, np.nan]),
                     cheney_mf_override=np.array([np.nan, np.nan, 8., 8., 8.]),
                     out_request=fields)
    with np.errstate(all='ignore'):
        expected = legacy.runFBP()
        actual = mixed.runFBP()
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(got[:2], want[:2])
    np.testing.assert_allclose(actual[1][2:], [.53, .39, .32])
    assert (actual[2][2:] > 0).all()


def test_cupy_switches_wheat_fuels_and_rejects_a_missing_weather_update(cupy_core):
    model = cupy_core.FBP(cupy_float_type=np.float64)
    model.initialize(**_BASE, fuel_type=np.array([30, 31]), cheney_mf_override=8.,
                     out_request=['hros', 'sfc', 'hfi', 'fuel_type'])
    with np.errstate(all='ignore'):
        before = model.runFBP()
        with pytest.raises(ValueError, match='ffmc and bui'):
            model.setParams({'fuel_type': np.array([2, 30])})
        with pytest.raises(ValueError, match='temp and rh'):
            model.setParams({'fuel_type': np.array([32, 30]), 'cheney_mf_override': None})
        with pytest.raises(ValueError, match='shape'):
            model.setParams({'fuel_type': np.array([32, 30]), 'ws': np.ones((3, 2))})
        for actual, expected in zip(model.runFBP(), before, strict=True):
            np.testing.assert_array_equal(actual, expected)
        model.setParams({'fuel_type': np.array([32, 30]), 'gfl': np.array([0., .5])})
        head, load, hfi, code = model.runFBP()
    np.testing.assert_array_equal(code, [32, 30])
    np.testing.assert_allclose(load, [0., .5])
    assert head[0] == hfi[0] == 0
    assert head[1] > 0 and hfi[1] > 0
    with np.errstate(all='ignore'):
        model.setParams({'fuel_type': np.array([2, 30]), 'ffmc': 90., 'bui': 80.})
        assert model.runFBP()[0][0] > 0


def test_cupy_retains_raw_bearings_when_leaving_wheat(cupy_core):
    model = cupy_core.FBP(cupy_float_type=np.float64)
    fields = ['raz', 'wsv', 'sros', 'a', 'q', 'be_max', 'accel']
    model.initialize(**_BASE, fuel_type=np.array([30, 31]), cheney_mf_override=8., out_request=fields)
    legacy_fuel = np.array([2, 14])
    legacy = cupy_core.FBP(cupy_float_type=np.float64)
    legacy.initialize(**_BASE, fuel_type=cupy_core.cp.asarray(legacy_fuel), ffmc=90., bui=80., out_request=fields)
    with np.errstate(all='ignore'):
        model.runFBP()
        model.setParams({'fuel_type': legacy_fuel, 'ffmc': 90., 'bui': 80.})
        np.testing.assert_allclose(model.runFBP(), legacy.runFBP(), rtol=1e-12)


def test_cupy_broadcasts_wheat_raster_outputs_and_keeps_in_place_grass_edits(cupy_core):
    model = cupy_core.FBP(cupy_float_type=np.float64)
    model.initialize(**_BASE, fuel_type=30, cheney_mf_override=np.full((1, 3), 8.),
                     out_request=['hros', 'sfc', 'sf', 'fuel_type'])
    np.testing.assert_array_equal(cupy_core.cp.asnumpy(model.gfl), [[.53, .53, .53]])
    np.testing.assert_array_equal(cupy_core.cp.asnumpy(model.gcf), [[100., 100., 100.]])
    model.gfl[0, 0] = 0.
    model.gcf[0, 1] = 60.
    model.fuel_type = np.array([[30, 31, 32]])
    with np.errstate(all='ignore'):
        head, sfc, sf, codes = model.runFBP()
    np.testing.assert_array_equal(cupy_core.cp.asnumpy(model.gcf), [[100., 60., 100.]])
    np.testing.assert_array_equal(sfc, [[0., .39, .32]])
    np.testing.assert_array_equal(codes, [[30, 31, 32]])
    assert sf.shape == codes.shape and head[0, 0] == 0.


@pytest.mark.parametrize('name', ['hfros', 'hros'])
def test_cupy_zero_load_overrides_staged_head_injection(cupy_core, name):
    model = cupy_core.FBP(cupy_float_type=np.float64)
    model.initialize(**_BASE, fuel_type=np.array([30, 31]), gfl=np.array([0., .39]),
                     cheney_mf_override=8., out_request=['hros', 'hfi', 'fire_type'])
    with np.errstate(all='ignore'):
        model.runFBP()
        model.setParams({name: np.array([10., 20.])})
        model.calcTFC()
        model.calcHFI()
        model.calcFireType()
    head, hfi, classification = model.getParams(['hros', 'hfi', 'fire_type'])
    np.testing.assert_array_equal(head, [0., 20.])
    assert hfi[0] == 0. and hfi[1] > 0.
    np.testing.assert_array_equal(classification, [0, 1])


def test_cupy_restores_consumption_after_staged_positive_spread(cupy_core):
    model = cupy_core.FBP(cupy_float_type=np.float64)
    model.initialize(**(_BASE | dict(ws=5., slope=0.)), fuel_type=30, gfl=.53,
                     cheney_mf_override=24., out_request=['sfc', 'tfc', 'hfi'])
    with np.errstate(all='ignore'):
        assert model.runFBP() == [0., 0., 0.]
        model.setParams({'hros': 10.})
        model.calcTFC()
        model.calcHFI()
    np.testing.assert_allclose(model.getParams(['sfc', 'tfc', 'hfi']), [.53, .53, 1600.9533333333334])


def test_cupy_uses_converted_r_barriers_for_weather_requirements(cupy_core):
    model = cupy_core.FBP(cupy_float_type=np.float64)
    model.initialize(**_BASE, fuel_type=np.array([30, 13]), convert_fuel_type_codes=True,
                     cheney_mf_override=8., gfl=.53, out_request=['hros', 'fuel_type'])
    with np.errstate(all='ignore'):
        head, codes = model.runFBP()
    np.testing.assert_array_equal(codes, [30, 19])
    assert head[0] > 0.


def test_cupy_reports_wheat_weather_warnings_before_applying_update(cupy_core):
    model = cupy_core.FBP(cupy_float_type=np.float64)
    with pytest.warns(WheatInputWarning, match='RH clipped.*2 cell'):
        model.initialize(**_BASE, fuel_type=np.array([30, 31]), temp=30., rh=110., gfl=.4,
                         out_request=['hros'])
    with np.errstate(all='ignore'), pytest.warns(WheatInputWarning, match='RH clipped.*2 cell'):
        before = model.runFBP()[0]
    with pytest.warns(WheatInputWarning, match='curing outside.*2 cell'):
        model.setParams({'rh': 100., 'gcf': 0.})
    with np.errstate(all='ignore'), pytest.warns(WheatInputWarning, match='curing outside.*2 cell'):
        assert np.isnan(model.runFBP()[0]).all()
    assert np.all(before > 0.)


def test_cupy_counts_wheat_warnings_across_broadcast_grid(cupy_core):
    model = cupy_core.FBP()
    with pytest.warns(WheatInputWarning, match='RH clipped.*6 cell'):
        model.initialize(**(_BASE | dict(ws=np.ones((3, 2)))), fuel_type=30, temp=30., rh=110., gfl=.53)


def test_cupy_preserves_mask_and_shape_of_staged_head_spread(cupy_core):
    model = cupy_core.FBP(cupy_float_type=np.float64)
    model.initialize(**_BASE, fuel_type=np.array([30, 31]), cheney_mf_override=8., gfl=.4)
    with np.errstate(all='ignore'):
        model.runFBP()
        model.setParams({'hros': np.ma.array([20., 20.], mask=[True, False])})
        with pytest.raises(ValueError, match='hfros shape'):
            model.setParams({'hros': np.ones((3, 2))})
        model.calcTFC()
        model.calcHFI()
        model.calcFireType()
    head, hfi, fire_type = model.getParams(['hros', 'hfi', 'fire_type'])
    np.testing.assert_array_equal(head, [np.nan, 20.])
    assert np.isnan(hfi[0]) and hfi[1] > 0.
    np.testing.assert_array_equal(fire_type, [0, 1])


def test_cupy_excludes_nonfuel_from_mixed_wheat_fire_classification(cupy_core):
    model = cupy_core.FBP()
    model.initialize(**_BASE, fuel_type=np.array([30, 29, 19, 20]), cheney_mf_override=8.,
                     out_request=['fire_type'])
    with np.errstate(all='ignore'):
        np.testing.assert_array_equal(model.runFBP()[0], [1, 0, 0, 0])


def test_cupy_clears_legacy_consumption_on_staged_switch_to_wheat(cupy_core):
    model = cupy_core.FBP()
    model.initialize(**_BASE, fuel_type=7, ffmc=90., bui=80., cheney_mf_override=8., gfl=.4)
    with np.errstate(all='ignore'):
        model.runFBP()
        assert all(value > 0. for value in model.getParams(['ffc', 'wfc']))
        model.setParams({'fuel_type': 30})
        model.calcSFC()
    np.testing.assert_allclose(model.getParams(['ffc', 'wfc', 'sfc']), [np.nan, np.nan, .4])
