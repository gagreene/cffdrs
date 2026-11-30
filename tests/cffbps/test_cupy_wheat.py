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
    settings = {'gc' if name == 'gcf' else name: np.nan if value is None else value
                for name, value in row['inputs'].items()}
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
    np.testing.assert_array_equal(cupy_core.cp.asnumpy(model.gc), [[100., 100., 100.]])
    model.gfl[0, 0] = 0.
    model.gc[0, 1] = 60.
    model.fuel_type = np.array([[30, 31, 32]])
    with np.errstate(all='ignore'):
        head, sfc, sf, codes = model.runFBP()
    np.testing.assert_array_equal(cupy_core.cp.asnumpy(model.gc), [[100., 60., 100.]])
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
        model.setParams({'rh': 100., 'gc': 0.})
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


@pytest.mark.parametrize(('name', 'day'), [('d0', 160), ('dj', 182)])
@pytest.mark.parametrize('grid', [False, True], ids=['scalar', 'mixed-grid'])
def test_cupy_returns_integer_day_overrides(cupy_core, monkeypatch, name, day, grid):
    broadcast = cupy_core.cp.broadcast_to

    def broadcast_device_array(value, shape):
        # CuPy's broadcast_to does not accept Python scalars as NumPy does.
        if isinstance(value, int):
            raise TypeError('broadcast_to requires a CuPy ndarray')
        return broadcast(value, shape)

    monkeypatch.setattr(cupy_core.cp, 'broadcast_to', broadcast_device_array)
    model = cupy_core.FBP()
    fuel = cupy_core.cp.asarray([30, 2]) if grid else 30
    model.initialize(**_BASE, fuel_type=fuel,
                     ffmc=90., bui=80., cheney_mf_override=8., **{name: day}, out_request=['hros', name])
    with np.errstate(all='ignore'):
        head, days = model.runFBP()
    assert np.all(head > 0)
    np.testing.assert_array_equal(days, [day, day] if grid else day)


@pytest.mark.parametrize(('name', 'day'), [('d0', 160), ('dj', 182)])
@pytest.mark.parametrize('fuel', [6, 30])
def test_cupy_day_override_can_be_the_only_raster(cupy_core, name, day, fuel):
    values = day + np.arange(6).reshape(2, 3)
    settings = _BASE | {'ffmc': 90., 'bui': 80., 'cheney_mf_override': 8., 'out_request': ['hros', name], name: values}
    models = [cupy_core.FBP(cupy_float_type=np.float64) for _ in range(2)]
    with np.errstate(all='ignore'):
        for model, codes in zip(models, (fuel, np.full(values.shape, fuel)), strict=True):
            model.initialize(fuel_type=codes, **settings)
        scalar, grid = (model.runFBP() for model in models)
    np.testing.assert_array_equal(scalar[1], values)
    assert scalar[0].shape == values.shape
    np.testing.assert_allclose(scalar[0], grid[0])


def test_cupy_raster_date_update_requires_initializing_a_grid(cupy_core):
    model = cupy_core.FBP()
    model.initialize(**_BASE, fuel_type=6, ffmc=90., bui=80., out_request=['hros', 'd0'])
    with np.errstate(all='ignore'):
        before = model.runFBP()
        with pytest.raises(ValueError, match='shape'):
            model.setParams({'d0': np.full((2, 3), 162.), 'ws': 25.})
        np.testing.assert_allclose(model.runFBP(), before)


@pytest.mark.parametrize('missing', [False, True], ids=['complete', 'masked'])
@pytest.mark.parametrize(('date_dtype', 'offset'), [(np.uint8, 80), (np.int8, 0)])
def test_cupy_date_raster_handles_narrow_integers_and_missing_days(cupy_core, missing, date_dtype, offset):
    model = cupy_core.FBP(cupy_float_type=np.float64)
    d0 = np.array([[100, 60, 100], [100, 60, 100]], dtype=date_dtype) + offset
    if missing:
        d0 = np.ma.array(d0, mask=[[0, 0, 1], [0, 0, 1]])
    common = _BASE | {'ws': np.array([[[20.]]]), 'out_request': ['nd', 'fmc', 'fme']}
    model.initialize(**common, fuel_type=6, ffmc=90., bui=80., d0=d0, dj=np.array([[[80 + offset]]], dtype=date_dtype))
    with np.errstate(all='ignore'):
        nd, fmc, fme = model.runFBP()
    expected = np.full(d0.shape, 20.)
    if missing:
        expected[:, 2] = np.nan
    np.testing.assert_array_equal(nd, expected)
    np.testing.assert_allclose(fmc, 85. + .0189 * expected ** 2)
    np.testing.assert_array_equal(np.isnan(fme), np.isnan(expected))


@pytest.mark.parametrize('wind', [20., np.array([20.]), np.array([[[20.]]])])
@pytest.mark.parametrize('fuel', [6, 30])
def test_old_cupy_date_only_model_restores_raster_shape(cupy_core, wind, fuel):
    model = cupy_core.FBP()
    settings = _BASE | {'ws': wind, 'ffmc': 90., 'bui': 80., 'gfl': .53, 'cheney_mf_override': 8.}
    model.initialize(**settings, fuel_type=fuel, out_request=['hros', 'd0'])
    # Older initialization stored the override but left the scalar templates in place.
    days = np.full((2, 3), 160)
    model.d0 = days
    restored = object.__new__(cupy_core.FBP)
    restored.__setstate__(model.__dict__.copy())
    with np.errstate(all='ignore'):
        hros, d0 = restored.runFBP()
    assert hros.shape == days.shape
    np.testing.assert_array_equal(d0, days)
    restored.setParams({'d0': days})


def test_old_cupy_model_restores_broadcastable_date_rasters(cupy_core):
    settings = _BASE | {'ws': np.array([20.]), 'ffmc': 90., 'bui': 80.}
    model = cupy_core.FBP()
    model.initialize(**settings, fuel_type=6, out_request=['hros', 'nd'])
    model.d0 = np.array([[160], [170]])
    model.dj = np.array([[145, 146, 147]])
    restored = object.__new__(cupy_core.FBP)
    restored.__setstate__(model.__dict__.copy())
    fresh = cupy_core.FBP()
    fresh.initialize(**settings, fuel_type=6, out_request=['hros', 'nd'], d0=model.d0, dj=model.dj)
    with np.errstate(all='ignore'):
        hros, nd = restored.runFBP()
        np.testing.assert_allclose(fresh.runFBP()[0], hros)
    assert restored.ref_array.shape == hros.shape == (2, 3)
    np.testing.assert_array_equal(nd, np.abs(model.dj - model.d0))


def test_cupy_float32_date_raster_keeps_float32_foliar_results(cupy_core):
    model = cupy_core.FBP(cupy_float_type=np.float32)
    d0 = np.array([141.5, 141.25], dtype=np.float32)
    dj = np.array([155.9, 170.5], dtype=np.float32)
    model.initialize(**_BASE, fuel_type=np.full(2, 6), ffmc=90., bui=80., d0=d0, dj=dj, out_request=['nd', 'fmc'])
    with np.errstate(all='ignore'):
        nd, fmc = model.runFBP()
    assert nd.dtype == fmc.dtype == np.dtype(np.float32)
    np.testing.assert_array_equal(nd, np.abs(dj - d0))


def test_cupy_clears_consumption_default_when_wheat_changes_to_o1a(cupy_core):
    model = cupy_core.FBP()
    model.initialize(**_BASE, fuel_type=cupy_core.cp.asarray([30, 2]),
                     ffmc=90., bui=80., cheney_mf_override=8., gfl=np.array([np.nan, .3]),
                     out_request=['sfc', 'tfc', 'hfi'])
    with np.errstate(all='ignore'):
        before = model.runFBP()
        model.setParams({'fuel_type': np.array([14, 2])})
        after = model.runFBP()
    np.testing.assert_allclose([result[0] for result in before[:2]], [.53, .53])
    assert np.isnan([result[0] for result in after]).all()
    np.testing.assert_allclose([result[1] for result in after], [result[1] for result in before])


def test_cupy_rechecks_wheat_membership_after_in_place_fuel_edits(cupy_core):
    model = cupy_core.FBP()
    model.initialize(**_BASE, fuel_type=cupy_core.cp.asarray([30, 31]), cheney_mf_override=8., ffmc=90., bui=80.,
                     out_request=['hros', 'hfi', 'fire_type', 'sfc'])
    live_fuel = model.fuel_type
    with np.errstate(all='ignore'):
        model.runFBP()
        live_fuel[:] = cupy_core.cp.asarray([19, 32])
        head, intensity, fire_type, load = model.runFBP()
        live_fuel[1] = 19
        cleared = model.runFBP()
    assert head[0] == intensity[0] == fire_type[0] == load[0] == 0.
    assert head[1] > 0. and intensity[1] > 0. and fire_type[1] == 1
    np.testing.assert_allclose(load[1], .32)
    np.testing.assert_array_equal(cleared, np.zeros((4, 2)))


def test_cupy_accepts_masked_tile_without_visible_wheat(cupy_core):
    model = cupy_core.FBP()
    model.initialize(**_BASE, fuel_type=np.ma.array([30, 2], mask=[True, False]),
                     ffmc=np.array([np.nan, 90.]), bui=80., out_request=['hros', 'fuel_type', 'fire_type'])
    with np.errstate(all='ignore'):
        head, fuel, fire_type = model.runFBP()
    np.testing.assert_array_equal(fuel, [0, 2])
    assert fire_type[0] == 0 and fire_type[1] > 0
    assert not (head[0] > 0.) and head[1] > 0.


@pytest.mark.parametrize('inject_head', [False, True])
def test_cupy_includes_pending_fuel_edits_in_checked_weather_update(cupy_core, inject_head):
    model = cupy_core.FBP()
    model.initialize(**_BASE, fuel_type=cupy_core.cp.asarray([30, 31]), cheney_mf_override=8.,
                     gfl=np.array([np.nan, .4]), out_request=['sfc', 'hfi'])
    with np.errstate(all='ignore'):
        model.runFBP()
        model.fuel_type[0] = 14
        update = {'ffmc': 90., 'bui': 80.}
        if inject_head:
            update['hros'] = 10.
        model.setParams(update)
        if inject_head:
            np.testing.assert_array_equal(model.getParams(['hros'])[0], [10., 10.])
        sfc, intensity = model.runFBP()
    assert np.isnan(sfc[0]) and np.isnan(intensity[0])
    np.testing.assert_allclose(sfc[1], .4)


def test_cupy_rechecks_in_place_fuel_edits_before_staged_acceleration(cupy_core):
    model = cupy_core.FBP(cupy_float_type=np.float64)
    model.initialize(**_BASE, fuel_type=cupy_core.cp.asarray([30, 31]), cheney_mf_override=8., ffmc=90., bui=80.)
    with np.errstate(all='ignore'):
        model.runFBP()
        model.fuel_type[0] = 2
        model.setParams({'cfb': cupy_core.cp.asarray([.3, .3])})
        model.calcAccelParam()
    np.testing.assert_allclose(model.getParams(['accel'])[0], [.115 - 18.8 * .3**2.5 * np.exp(-8 * .3), .115])
