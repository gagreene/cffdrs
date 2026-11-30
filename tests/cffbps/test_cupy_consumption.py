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


# ---- reuse tests ----

@pytest.mark.parametrize('edit', ['set_params', 'assignment', 'in_place'])
@pytest.mark.parametrize('load', [.45, np.nan], ids=['finite_load', 'missing_load'])
def test_fuel_changes_match_fresh_model(cupy_core, edit, load):
    cp = cupy_core.cp
    fields = ['sros', 'cros', 'ffc', 'wfc', 'sfc', 'tfc', 'hfi', 'fi_class', 'accel', 'cbh', 'cfl', 'rso']
    inputs = dict(wx_date=20230701, lat=55., long=-110., elevation=100., slope=0., aspect=120.,
                  ws=35., wd=250., ffmc=93., bui=86., gcf=95., gfl=load, out_request=fields)
    old_fuel = cp.asarray([[6, 7, 2], [14, 6, 7]])
    new_fuel = cp.asarray([[14, 15, 0], [14, 6, 7]])
    reused, fresh = (cupy_core.FBP(cupy_float_type=cp.float64) for _ in range(2))
    reused.initialize(**inputs, fuel_type=old_fuel)
    fresh.initialize(**inputs, fuel_type=new_fuel.copy())
    with np.errstate(all='ignore'):
        before = reused.runFBP()
        assert before[0][0, 0] > 0. and before[1][0, 0] > 0.
        assert before[2][0, 1] > 0. and before[3][0, 1] > 0.
        if edit == 'set_params':
            reused.setParams({'fuel_type': new_fuel})
        elif edit == 'assignment':
            reused.fuel_type = new_fuel
        else:
            reused.fuel_type[...] = new_fuel
        actual, expected = reused.runFBP(), fresh.runFBP()
    for field, got, want in zip(fields, actual, expected, strict=True):
        np.testing.assert_array_equal(got, want, err_msg=field)


def test_missing_grass_load_replaces_previous_consumption(cupy_core):
    cp = cupy_core.cp
    fields = ['ffc', 'wfc', 'sfc', 'tfc', 'hfi']
    model = cupy_core.FBP()
    model.initialize(fuel_type=14, wx_date=20230701, lat=55., long=-110., elevation=100.,
                     slope=0., aspect=120., ws=35., wd=250., ffmc=93., bui=86., gfl=.45,
                     out_request=fields)
    with np.errstate(all='ignore'):
        assert model.runFBP()[-1] > 0.
        model.setParams({'gfl': cp.asarray(cp.nan)})
        model.calcSFC()
        model.calcTFC()
        model.calcHFI()
    np.testing.assert_array_equal(model.getParams(fields), [np.nan] * len(fields))


def test_repeated_runs_keep_legacy_wind_and_slope_bearings(cupy_core):
    cp = cupy_core.cp
    fields = ['wd', 'wsx', 'wsy', 'wsv', 'raz', 'hfros']
    inputs = dict(fuel_type=cp.asarray([2, 6, 14]), wx_date=20230701, lat=55., long=-110.,
                  elevation=100., slope=34., aspect=120., ws=35., wd=250., ffmc=93., bui=86.,
                  out_request=fields)
    model = cupy_core.FBP()
    model.initialize(**inputs)
    with np.errstate(all='ignore'):
        first = model.runFBP()
        for field, got, want in zip(fields, model.runFBP(), first, strict=True):
            np.testing.assert_array_equal(got, want, err_msg=field)
        bearings = {'wd': cp.asarray([180., 50., 280.]), 'aspect': cp.asarray([45., 180., 60.])}
        model.setParams(bearings)
        fresh = cupy_core.FBP()
        fresh.initialize(**(inputs | bearings))
        for field, got, want in zip(fields, model.runFBP(), fresh.runFBP(), strict=True):
            np.testing.assert_array_equal(got, want, err_msg=field)


@pytest.mark.parametrize('fuel', [6, 30], ids=['legacy', 'mixed_wheat'])
def test_in_place_bearing_edits_on_a_reused_model(cupy_core, fuel):
    cp = cupy_core.cp
    fields = ['wd', 'wsx', 'wsy', 'wsv', 'raz', 'hfros']
    winds = cp.asarray([270., 270., 225.], dtype=cp.float32)
    aspects = cp.asarray([180., 180., 180.])
    inputs = dict(fuel_type=cp.asarray([fuel, 2, 14]), wx_date=20230701, lat=55., long=-110.,
                  elevation=500., slope=40., ws=25., ffmc=95., bui=100., gfl=.45,
                  cheney_mf_override=8., out_request=fields)
    reused, fresh = (cupy_core.FBP() for _ in range(2))
    reused.initialize(**inputs, wd=winds, aspect=aspects)
    with np.errstate(all='ignore'):
        reused.runFBP()
        reused.wd[0] = 40.
        reused.aspect[1] = 40.
        winds[2] = 75.
        fresh.initialize(**inputs, wd=cp.asarray([40., 270., 75.]), aspect=cp.asarray([180., 40., 180.]))
        expected = fresh.runFBP()
        for _ in range(2):
            for field, got, want in zip(fields, reused.runFBP(), expected, strict=True):
                np.testing.assert_array_equal(got, want, err_msg=field)
        np.testing.assert_array_equal(cp.asnumpy(winds), [270., 270., 75.])
        winds[2] = 110.
        fresh.initialize(**inputs, wd=cp.asarray([40., 270., 110.]), aspect=cp.asarray([180., 40., 180.]))
        for field, got, want in zip(fields, reused.runFBP(), fresh.runFBP(), strict=True):
            np.testing.assert_array_equal(got, want, err_msg=field)


@pytest.mark.parametrize('dtype', ['int8', 'float32'])
def test_invalid_fuel_codes_match_after_initialization_and_update(cupy_core, dtype):
    cp = cupy_core.cp
    fields = ['fuel_type', 'hfros', 'sfc', 'hfi', 'fire_type']
    invalid = cp.asarray([2, 29, 29, 29] if dtype == 'int8' else [2., 29., 2.5, cp.nan], dtype=dtype)
    inputs = dict(wx_date=20230701, lat=55., long=-110., elevation=100., slope=0., aspect=120.,
                  ws=35., wd=250., ffmc=93., bui=86., out_request=fields)
    reused, fresh = (cupy_core.FBP() for _ in range(2))
    reused.initialize(**inputs, fuel_type=cp.asarray([2, 6, 7, 14]))
    fresh.initialize(**inputs, fuel_type=invalid)
    with np.errstate(all='ignore'):
        reused.runFBP()
        reused.setParams({'fuel_type': invalid})
        actual, expected = reused.runFBP(), fresh.runFBP()
    np.testing.assert_array_equal(expected[0], [2, 0, 0, 0])
    for field, got, want in zip(fields, actual, expected, strict=True):
        np.testing.assert_array_equal(got, want, err_msg=field)


def test_masked_grass_load_matches_after_initialization_and_update(cupy_core):
    cp = cupy_core.cp
    fields = ['sfc', 'tfc', 'hfi']
    load = np.ma.array([.6, .6], mask=[True, False])
    inputs = dict(fuel_type=14, wx_date=20230701, lat=55., long=-110., elevation=100.,
                  slope=0., aspect=120., ws=35., wd=250., ffmc=93., bui=86., out_request=fields)
    reused, fresh = (cupy_core.FBP() for _ in range(2))
    reused.initialize(**inputs, gfl=cp.asarray([.6, .6]))
    fresh.initialize(**inputs, gfl=load)
    with np.errstate(all='ignore'):
        assert (reused.runFBP()[-1] > 0.).all()
        reused.setParams({'gfl': load})
        actual, expected = reused.runFBP(), fresh.runFBP()
    np.testing.assert_allclose(expected[0], [np.nan, .6])
    for field, got, want in zip(fields, actual, expected, strict=True):
        np.testing.assert_array_equal(got, want, err_msg=field)


@pytest.mark.parametrize('shape', [(), (1,), (1, 1), (2,), (1, 2), (2, 1)])
def test_legacy_host_weather_broadcasts_against_device_fuels(cupy_core, shape):
    cp = cupy_core.cp
    fields = ['hfros', 'wsv', 'sfc', 'hfi']
    inputs = dict(fuel_type=cp.asarray([[6, 2], [7, 14]]), wx_date=20230701, lat=55., long=-110.,
                  elevation=500., slope=40., aspect=180., wd=270., ffmc=95., bui=100.,
                  out_request=fields)
    model, reference = (cupy_core.FBP() for _ in range(2))
    host_ws = np.arange(np.prod(shape, dtype=int), dtype=np.float32).reshape(shape)
    host_ws += 25.
    model.initialize(**inputs, ws=host_ws)
    reference.initialize(**inputs, ws=cp.asarray(np.broadcast_to(host_ws, (2, 2))))
    with np.errstate(all='ignore'):
        for field, got, want in zip(fields, model.runFBP(), reference.runFBP(), strict=True):
            assert got.shape == (2, 2)
            np.testing.assert_array_equal(got, want, err_msg=field)


def test_zero_dimensional_host_weather_keeps_scalar_results(cupy_core):
    model = cupy_core.FBP()
    model.initialize(fuel_type=6, wx_date=20230701, lat=55., long=-110., elevation=500.,
                     slope=40., aspect=180., wd=270., ffmc=95., bui=100., ws=np.array(25.))
    with np.errstate(all='ignore'):
        head, intensity, classification = model.runFBP()
    assert isinstance(head, float) and head > 0.
    assert isinstance(intensity, float) and intensity > 0.
    assert isinstance(classification, int)


@pytest.mark.parametrize('host_fuel', [np.array([6, 2]), np.array(['C6', 'C2']), np.array([6])])
def test_legacy_host_fuels_broadcast_against_device_weather(cupy_core, host_fuel):
    cp = cupy_core.cp
    fields = ['hfros', 'wsv', 'sfc', 'hfi']
    inputs = dict(wx_date=20230701, lat=55., long=-110., elevation=500., slope=40.,
                  aspect=180., ws=cp.asarray([[20., 22.], [25., 27.]]), wd=270., ffmc=95.,
                  bui=100., out_request=fields)
    model, reference = (cupy_core.FBP() for _ in range(2))
    model.initialize(**inputs, fuel_type=host_fuel)
    device_fuel = cp.asarray([[6, 2], [6, 2]] if len(host_fuel) > 1 else [[6, 6], [6, 6]])
    reference.initialize(**inputs, fuel_type=device_fuel)
    with np.errstate(all='ignore'):
        for field, got, want in zip(fields, model.runFBP(), reference.runFBP(), strict=True):
            assert got.shape == (2, 2)
            np.testing.assert_array_equal(got, want, err_msg=field)


@pytest.mark.parametrize('edit', ['set_params', 'assignment', 'in_place'])
@pytest.mark.parametrize('new_code', [14, 30])
def test_reused_model_accepts_edits_to_broadcast_fuel(cupy_core, edit, new_code):
    cp = cupy_core.cp
    fields = ['sros', 'cros', 'hfros', 'sfc', 'hfi', 'fire_type']
    inputs = dict(wx_date=20230701, lat=55., long=-110., elevation=500., slope=40.,
                  aspect=180., wd=270., ffmc=95., bui=100., gfl=.45,
                  cheney_mf_override=8., out_request=fields)
    wind = np.array([[20., 22.], [25., 27.]])
    fuel = cp.asarray([6, 2])
    edited = cp.asarray([new_code, 2])
    model, reference = (cupy_core.FBP() for _ in range(2))
    model.initialize(**inputs, fuel_type=fuel, ws=wind)
    reference.initialize(**inputs, fuel_type=cp.tile(edited, (2, 1)), ws=cp.asarray(wind))
    with np.errstate(all='ignore'):
        model.runFBP()
        if edit == 'set_params':
            weather = {'wd': cp.asarray([245., 275.]), 'ws': cp.asarray([20., 22.]),
                       'gfl': cp.asarray([.4, .5])}
            model.setParams({'fuel_type': edited, **weather})
            reference.setParams({name: cp.tile(value, (2, 1)) for name, value in weather.items()})
        elif edit == 'assignment':
            model.fuel_type = edited
        else:
            live_fuel = model.fuel_type
            live_fuel[...] = edited
        actual, expected = model.runFBP(), reference.runFBP()
    if edit == 'in_place':
        assert model.fuel_type is live_fuel
    for field, got, want in zip(fields, actual, expected, strict=True):
        np.testing.assert_array_equal(got, want, err_msg=field)
