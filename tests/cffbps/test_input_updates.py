"""Range policy and atomicity through the CPU FBP input update routes."""

import warnings

import numpy as np
import pytest

from cffdrs.cffbps import FBP, InputRangeError, InputRangeWarning
from cffdrs.cffbps.python import FBP as PythonFBP

_BASE = dict(fuel_type=2, wx_date=20230615, lat=55.0, long=-110.0, elevation=500.0,
             slope=40.0, aspect=270.0, ws=20.0, wd=0.0, ffmc=90.0, bui=80.0,
             out_request=['ws', 'ffmc', 'hros'])


# ---- helpers ----
def _apply(model, route, name, value):
    if route == 'attribute':
        setattr(model, name, value)
    elif route == 'setParams':
        model.setParams({name: value})
    else:
        model.set(name, value)


@pytest.fixture(params=['python', 'rust', 'auto-python', 'auto-rust'])
def make(request):
    mode = request.param
    if mode.endswith('rust'):
        try:
            from cffdrs.cffbps.rust import FBP as RustFBP
        except ImportError as error:
            pytest.skip(str(error))

    def model(**changes):
        if mode == 'python':
            fbp = PythonFBP()
        elif mode == 'rust':
            fbp = RustFBP()
        else:
            fbp = FBP()
            changes = {'backend': mode.removeprefix('auto-'), **changes}
        fbp.initialize(**{**_BASE, **changes})
        return fbp

    return model


# ---- clipping ----
def test_negative_grass_curing_clips_to_the_zero_input(make):
    reference = make(fuel_type=14, gcf=0.0)
    with pytest.warns(InputRangeWarning) as caught:
        clipped = make(fuel_type=14, gcf=-20.0, out_of_range='clip')

    assert len(caught) == 1
    assert caught[0].message.diagnostic.input_name == 'gcf'
    assert caught[0].message.diagnostic.original_range == (-20.0, -20.0)
    np.testing.assert_allclose(clipped.runFBP(), reference.runFBP(), rtol=1e-9, atol=1e-12)
    assert clipped.getParams(['hros'])[0] >= 0.0


@pytest.mark.parametrize('route', ['attribute', 'setParams', 'set'])
def test_update_uses_clip_policy_after_reset_and_reports_original_value(make, route):
    model = make(out_of_range='clip')
    if route == 'set' and not hasattr(model, 'set'):
        pytest.skip('explicit set is a Rust facade route')
    model.reset()

    with pytest.warns(InputRangeWarning) as caught:
        _apply(model, route, 'ffmc', 105.0)

    assert len(caught) == 1
    assert caught[0].message.diagnostic.original_range == (105.0, 105.0)
    assert model.getParams(['ffmc']) == [101.0]


def test_warning_as_error_keeps_the_entire_update_batch_unapplied(make):
    model = make(out_of_range='clip')
    before = model.runFBP()
    with warnings.catch_warnings():
        warnings.simplefilter('error', InputRangeWarning)
        with pytest.raises(InputRangeWarning):
            model.setParams({'ffmc': 92.0, 'ws': -9999.0})

    np.testing.assert_array_equal(model.getParams(['ws', 'ffmc', 'hros']), before)


def test_rust_direction_alias_uses_the_facade_clip_policy(make):
    model = make(out_of_range='clip')
    if not hasattr(model, 'set'):
        pytest.skip('the directional alias is a native facade route')
    with pytest.warns(InputRangeWarning) as caught:
        model.set('wd_in', 361.0)

    assert caught[0].message.diagnostic.input_name == 'wd'
    assert caught[0].message.diagnostic.original_range == (361.0, 361.0)
    assert model.getParams(['wd']) == [360.0]


# ---- defaults ----
def test_successful_reinitialize_restores_default_range_policy(make):
    model = make(out_of_range='clip')
    model.initialize(**_BASE)
    with pytest.raises(InputRangeError):
        model.ffmc = 105.0


@pytest.mark.parametrize('route', ['attribute', 'setParams', 'set'])
@pytest.mark.parametrize('name,value', [('ffmc', 105.0), ('aspect', -9999.0),
                                       ('long', -181.0), ('wd', 361.0)])
def test_update_rejects_invalid_caller_values(make, route, name, value):
    model = make()
    if route == 'set' and not hasattr(model, 'set'):
        pytest.skip('explicit set is a Rust facade route')
    with pytest.raises(InputRangeError) as caught:
        _apply(model, route, name, value)

    err = caught.value
    assert err.input_name == name
    assert err.count == 1
    assert err.indices == ((),)
    assert err.values == (value,)


def test_setparams_range_error_keeps_inputs_and_existing_results(make):
    model = make()
    before = model.runFBP()

    with pytest.raises(InputRangeError):
        model.setParams({'ws': 10.0, 'ffmc': 105.0})

    np.testing.assert_array_equal(model.getParams(['ws', 'ffmc', 'hros']), before)


@pytest.mark.parametrize('wind', [33.0, -5.0])
@pytest.mark.parametrize(
    'name, value, error_type, rust_only',
    [
        pytest.param('hros', np.ones(3), ValueError, True, id='injected-shape'),
        pytest.param('hros', 'invalid', TypeError, False, id='injected-type'),
        pytest.param('percentile_growth', 'x', TypeError, True, id='percentile-type'),
        pytest.param('percentile_growth', '75', TypeError, True, id='percentile-text-number'),
    ],
)
def test_invalid_non_range_field_leaves_batch_unapplied(make, wind, name, value, error_type, rust_only):
    model = make(fuel_type=np.array([2, 2]), ws=10.0, out_of_range='clip')
    if rust_only and not hasattr(model, 'set'):
        pytest.skip('Python accepts these input types or shapes')
    before = model.getParams(['ws', 'hros'])

    with warnings.catch_warnings(record=True) as caught, pytest.raises(error_type):
        warnings.simplefilter('always')
        model.setParams({name: value, 'ws': wind})

    assert not any(isinstance(item.message, InputRangeWarning) for item in caught)
    for current, original in zip(model.getParams(['ws', 'hros']), before, strict=True):
        np.testing.assert_array_equal(current, original)


@pytest.mark.parametrize('percentile', [None, np.float32(75.0)])
def test_valid_batch_preserves_injection_dtype_and_original_percentile(make, percentile):
    model = make(fuel_type=np.array([2, 2]), ws=10.0)
    injected = np.array([1.5, 2.5], dtype=np.float32)

    model.setParams({'hros': injected, 'percentile_growth': percentile, 'ws': 33.0,
                     'unknown_fbp_field': 'ignored'})

    [result] = model.getParams(['hros'])
    np.testing.assert_array_equal(result, injected)
    assert result.dtype == injected.dtype
    assert model.percentile_growth is percentile
    assert np.all(model.getParams(['ws'])[0] == 33.0)


def test_python_batch_retains_permissive_injected_shape_and_percentile_assignment(make):
    model = make(fuel_type=np.array([2, 2]), ws=10.0)
    if hasattr(model, 'set'):
        pytest.skip('Python facade compatibility')

    model.setParams({'hros': np.ones(3), 'percentile_growth': '75', 'ws': 33.0})

    np.testing.assert_array_equal(model.getParams(['hros'])[0], [1.0, 1.0, 1.0])
    assert model.percentile_growth == '75'
    assert np.all(model.getParams(['ws'])[0] == 33.0)


# ---- flat aspect ----
@pytest.mark.parametrize('staged', [False, True])
def test_python_flat_aspect_ignores_the_supplied_slope(staged):
    fields = ['sf', 'wse', 'wsv', 'raz'] if staged else ['wse', 'wsv', 'raz', 'hros']
    flagged = PythonFBP()
    reference = PythonFBP()
    flagged.initialize(**{**_BASE, 'aspect': -1.0, 'out_request': fields})
    reference.initialize(**{**_BASE, 'slope': 0.0, 'aspect': 0.0, 'out_request': fields})

    def calculate(model):
        if staged:
            model.invertWindAspect()
            model.calcSF()
            model.calcISZ()
            model.calcFMC()
            model.calcISI_RSI_BE()
            return model.getParams(fields)
        return model.runFBP()

    np.testing.assert_allclose(calculate(flagged), calculate(reference), rtol=1e-9, atol=1e-12)
    np.testing.assert_array_equal(flagged.slope, [40.0])

    flagged.aspect = 270.0
    reference.slope = 40.0
    reference.aspect = 270.0
    flagged.reset()
    reference.reset()
    np.testing.assert_allclose(calculate(flagged), calculate(reference), rtol=1e-9, atol=1e-12)


def test_python_flat_grid_preserves_slope_and_missing_aspect_masks():
    slope_mask = [False, False, True, False]
    aspect_mask = [False, False, False, True]
    flagged = PythonFBP()
    reference = PythonFBP()
    shared = {**_BASE, 'fuel_type': np.full(4, 2), 'out_request': ['sf', 'wse', 'wsv', 'raz', 'hros']}
    slope = np.ma.array([40.0, 40.0, 40.0, 40.0], mask=slope_mask)
    aspect = np.ma.array([-1.0, 270.0, -1.0, -1.0], mask=aspect_mask)
    flagged.initialize(**{**shared, 'slope': slope, 'aspect': aspect})
    reference.initialize(**{**shared, 'slope': np.ma.array([0.0, 40.0, 0.0, 40.0], mask=slope_mask),
                            'aspect': np.ma.array([0.0, 270.0, 0.0, 0.0], mask=aspect_mask)})

    for actual, expected in zip(flagged.runFBP(), reference.runFBP(), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-12, equal_nan=True)
    np.testing.assert_array_equal(flagged.slope.data, [40.0] * 4)
    np.testing.assert_array_equal(np.ma.getmaskarray(flagged.slope), slope_mask)
    np.testing.assert_array_equal(np.ma.getmaskarray(flagged.aspect), aspect_mask)


# ---- foliar moisture ----
@pytest.mark.parametrize('route', ['setParams', 'calcFMC'])
def test_rust_dj_warning_as_error_keeps_named_updates_unapplied(make, route):
    model = make(fuel_type=np.array([2, 2]), ws=10.0)
    if not hasattr(model, 'set'):
        pytest.skip('Python reports DJ clipping when it calculates foliar moisture')
    before_lat = model.lat.copy()

    for _ in range(2):
        with warnings.catch_warnings(), pytest.raises(UserWarning, match='dj override'):
            warnings.simplefilter('error', UserWarning)
            if route == 'setParams':
                model.setParams({'dj': 400, 'ws': 33.0})
            else:
                model.calcFMC(dj=400, lat=45.0)

        np.testing.assert_array_equal(model.getParams(['ws'])[0], [10.0, 10.0])
        np.testing.assert_array_equal(model.getParams(['dj'])[0], [np.nan, np.nan])
        np.testing.assert_array_equal(model.lat, before_lat)

    with pytest.warns(UserWarning, match='dj override') as caught:
        model.setParams({'dj': 400, 'ws': 33.0})
    assert len(caught) == 1
    with warnings.catch_warnings(record=True) as repeated:
        warnings.simplefilter('always')
        model.setParams({'dj': 400, 'ws': 33.0})
    assert not repeated


@pytest.mark.parametrize('date_first', [False, True])
def test_rust_dj_warning_follows_batch_date_order(make, date_first):
    model = make(out_request=['dj'])
    if not hasattr(model, 'set'):
        pytest.skip('Python reports DJ clipping when it calculates foliar moisture')
    updates = dict(wx_date=20240615, dj=366) if date_first else dict(dj=366, wx_date=20240615)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.setParams(updates)
    messages = [str(item.message) for item in caught]
    expected = [] if date_first else ['dj override: 1 value(s) outside 1..365 (year 2023) were clipped']
    assert messages == expected
    model.calcFMC()
    assert model.getParams(['dj']) == [366]


def test_rust_dj_warning_uses_the_prospective_fuel_mask(make):
    model = make(fuel_type=np.array([2, 0]), ws=10.0, dj=np.array([170, 400]))
    if not hasattr(model, 'set'):
        pytest.skip('Python reports DJ clipping when it calculates foliar moisture')

    with warnings.catch_warnings(), pytest.raises(UserWarning, match='dj override: 1 value'):
        warnings.simplefilter('error', UserWarning)
        model.setParams({'fuel_type': np.array([2, 2]), 'd0': 160, 'ws': 33.0})

    np.testing.assert_array_equal(model.getParams(['fuel_type'])[0], [2, 0])
    np.testing.assert_array_equal(model.getParams(['dj'])[0], [170.0, np.nan])


def test_rust_invalid_injection_shape_cancels_dj_warning(make):
    model = make(fuel_type=np.array([2, 2]), ws=10.0)
    if not hasattr(model, 'set'):
        pytest.skip('Python accepts this injection shape')

    with warnings.catch_warnings(record=True) as caught, pytest.raises(ValueError, match='input shape'):
        warnings.simplefilter('always')
        model.setParams({'dj': 400, 'ws': 33.0, 'hros': np.ones(3)})

    assert not caught
    np.testing.assert_array_equal(model.getParams(['ws'])[0], [10.0, 10.0])
    np.testing.assert_array_equal(model.getParams(['dj'])[0], [np.nan, np.nan])


@pytest.mark.parametrize('route', ['setParams', 'calcFMC'])
@pytest.mark.parametrize('name', ['d0', 'dj', 'fmc'])
def test_invalid_override_shape_leaves_range_updates_unapplied(make, route, name):
    model = make(fuel_type=np.array([2, 0]), out_of_range='clip')
    before_ws = np.asanyarray(model.ws).copy()
    before_lat = np.asanyarray(model.lat).copy()

    with warnings.catch_warnings(record=True) as caught, pytest.raises(ValueError):
        warnings.simplefilter('always')
        if route == 'setParams':
            model.setParams({'ws': -5.0, name: np.ones(3)})
        else:
            model.calcFMC(lat=100.0, **{name: np.ones(3)})

    assert not any(isinstance(item.message, InputRangeWarning) for item in caught)
    np.testing.assert_array_equal(np.asanyarray(model.ws), before_ws)
    np.testing.assert_array_equal(np.asanyarray(model.lat), before_lat)


def test_failed_override_does_not_replace_the_raw_value_used_when_fuel_changes(make):
    model = make(fuel_type=np.array([2, 0]), fmc=95.0)
    with pytest.raises(ValueError):
        model.set_override('fmc', np.ones(3))

    model.fuel_type = np.array([0, 2])

    np.testing.assert_array_equal(model.getParams(['fmc'])[0], [np.nan, 95.0])


@pytest.mark.parametrize('route', ['initialize', 'calcFMC'])
def test_int8_longitude_minimum_matches_float_longitude(make, route):
    fields = ['latn', 'fmc', 'fme']
    stock = np.array([-128, -127], dtype=np.int8)
    reference = make(long=stock.astype(np.float64), out_request=fields)
    if route == 'initialize':
        model = make(long=stock, out_request=fields)
        model.calcFMC()
    else:
        model = make(long=np.full(2, -110.0), out_request=fields)
        model.calcFMC(long=stock)
    reference.calcFMC()

    np.testing.assert_allclose(model.getParams(fields), reference.getParams(fields), rtol=1e-9, atol=1e-12)
    np.testing.assert_array_equal(np.asanyarray(model.long), [128.0, 127.0])


@pytest.mark.parametrize('route', ['setParams', 'calcFMC'])
@pytest.mark.parametrize(
    'invalid', [{'wx_date': 20230230}, {'wx_date': 20230615018}, {'dj': np.inf}, {'fmc': 'invalid'}],
)
def test_invalid_date_or_override_keeps_a_clipped_update_unapplied(make, route, invalid):
    model = make(out_of_range='clip', fmc=95.0)
    model.calcFMC()
    before_ws = np.asanyarray(model.ws).copy()
    before_lat = np.asanyarray(model.lat).copy()
    before_fmc = model.getParams(['fmc'])

    error_type = TypeError if 'fmc' in invalid else ValueError
    with warnings.catch_warnings(record=True) as caught, pytest.raises(error_type):
        warnings.simplefilter('always')
        if route == 'setParams':
            model.setParams({'ws': -5.0, **invalid})
        else:
            model.calcFMC(lat=92.0, **invalid)

    assert not any(isinstance(item.message, InputRangeWarning) for item in caught)
    np.testing.assert_array_equal(np.asanyarray(model.ws), before_ws)
    np.testing.assert_array_equal(np.asanyarray(model.lat), before_lat)
    np.testing.assert_array_equal(model.getParams(['fmc']), before_fmc)


def test_calcfmc_checks_geography_before_replacing_an_override(make):
    model = make(fmc=95.0)
    model.calcFMC()
    before = model.getParams(['fmc', 'fme'])

    with pytest.raises(InputRangeError) as caught:
        model.calcFMC(fmc=120.0, lat=48.0, long=-181.0)

    assert caught.value.input_name == 'long'
    assert caught.value.values == (-181.0,)
    np.testing.assert_array_equal(model.getParams(['fmc', 'fme']), before)


def test_calcfmc_applies_the_initialized_clip_policy(make):
    fields = ['latn', 'fmc', 'fme']
    model = make(out_request=fields)
    reference = make(lat=90.0, long=180.0, out_request=fields)
    clipped = make(out_of_range='clip', out_request=fields)
    model.calcFMC()
    reference.calcFMC()

    with pytest.warns(InputRangeWarning) as caught:
        clipped.calcFMC(lat=92.0, long=-181.0)

    assert {item.message.diagnostic.input_name for item in caught} == {'lat', 'long'}
    np.testing.assert_array_equal(clipped.getParams(fields), reference.getParams(fields))
    assert clipped.getParams(['latn']) != model.getParams(['latn'])


# ---- fuel changes ----
def test_batch_checks_override_shape_against_prospective_fuel_mask(make):
    model = make(fuel_type=np.array([2, 2]), out_of_range='clip')
    before = model.runFBP()
    with warnings.catch_warnings(record=True) as caught, pytest.raises(ValueError):
        warnings.simplefilter('always')
        model.setParams({'ws': -5.0, 'fmc': np.ones(3), 'fuel_type': np.array([2, 0])})

    assert not any(isinstance(item.message, InputRangeWarning) for item in caught)
    np.testing.assert_array_equal(model.getParams(['fuel_type'])[0], [2, 2])
    for actual, previous in zip(model.getParams(['ws', 'ffmc', 'hros']), before, strict=True):
        np.testing.assert_array_equal(actual, previous)


@pytest.mark.parametrize('route', ['setParams', 'calcFMC'])
def test_batch_overrides_broadcast_to_the_active_fuel_mask(make, route):
    fuel = np.array([[2, 0], [2, 2]])
    fmc = np.ma.array([[95.0], [105.0]], mask=[[False], [True]])
    model = make(fuel_type=fuel if route == 'calcFMC' else np.full((2, 2), 2), out_of_range='clip')
    with pytest.warns(InputRangeWarning):
        if route == 'calcFMC':
            model.calcFMC(lat=100.0, fmc=fmc)
        else:
            model.setParams({'ws': -5.0, 'fmc': fmc, 'fuel_type': fuel})

    np.testing.assert_array_equal(model.getParams(['fmc'])[0], [[95.0, np.nan], [np.nan, np.nan]])


@pytest.mark.parametrize('route', ['initialize', 'setParams'])
def test_clipped_scalar_keeps_hidden_original_values_for_fuel_updates(make, route):
    masked_fuel = np.array([2, 0, 0])
    with pytest.warns(InputRangeWarning) as initial:
        if route == 'initialize':
            model = make(fuel_type=masked_fuel, ffmc=120.0, out_of_range='clip')
        else:
            model = make(fuel_type=masked_fuel, out_of_range='clip')
            model.setParams({'ffmc': 120.0})
    assert len(initial) == 1
    assert initial[0].message.diagnostic.count == 1

    for fuel in (np.array([2, 2, 0]), np.array([2, 2, 2])):
        with pytest.warns(InputRangeWarning) as revealed:
            model.fuel_type = fuel
        assert len(revealed) == 1
        diagnostic = revealed[0].message.diagnostic
        assert diagnostic.input_name == 'ffmc'
        assert diagnostic.original_range == (120.0, 120.0)
        assert diagnostic.count == 1

    with warnings.catch_warnings(record=True) as unchanged:
        warnings.simplefilter('always')
        model.fuel_type = np.array([2, 2, 2])
    assert not unchanged
    np.testing.assert_array_equal(model.getParams(['ffmc'])[0], [101.0, 101.0, 101.0])


@pytest.mark.parametrize('route', ['initialize', 'setParams'])
def test_range_checked_weather_does_not_start_aliasing_caller_arrays(make, route):
    source = np.array([90.0, 92.0])
    fuel = np.array([2, 2])
    if route == 'initialize':
        model = make(fuel_type=fuel, ffmc=source)
    else:
        model = make(fuel_type=fuel)
        model.setParams({'ffmc': source})

    source[1] = 105.0

    np.testing.assert_array_equal(model.getParams(['ffmc'])[0], [90.0, 92.0])



def test_rust_fuel_update_uses_the_owned_hidden_input(make):
    source = np.array([20.0, 25.0])
    model = make(fuel_type=np.array([2, 0]), ws=source)
    if not hasattr(model, 'set'):
        pytest.skip('native input ownership contract')
    source[1] = -9999.0

    model.fuel_type = np.array([2, 2])

    np.testing.assert_array_equal(model.getParams(['ws'])[0], [20.0, 25.0])


@pytest.mark.parametrize('route', ['attribute', 'setParams'])
def test_new_fuel_exposes_the_original_signed_outlier(make, route):
    model = make(fuel_type=np.array([2, 0]), long=np.array([-110.0, -9999.0]))
    before = model.runFBP()

    with pytest.raises(InputRangeError) as caught:
        _apply(model, route, 'fuel_type', np.array([2, 2]))

    err = caught.value
    assert err.input_name == 'long'
    assert err.indices == ((1,),)
    assert err.values == (-9999.0,)
    np.testing.assert_equal(model.getParams(['ws', 'ffmc', 'hros']), before)


def test_fuel_change_can_repair_a_previously_hidden_input_in_the_same_batch(make):
    model = make(fuel_type=np.array([2, 0]), ffmc=np.array([90.0, 105.0]))
    expected = make(fuel_type=np.array([2, 2]), ffmc=np.array([90.0, 98.0]))

    model.setParams({'fuel_type': np.array([2, 2]), 'ffmc': np.array([90.0, 98.0])})

    np.testing.assert_equal(model.runFBP(), expected.runFBP())


def test_changing_fuel_clips_hidden_optional_input_once(make):
    model = make(fuel_type=np.array([2, 0]), gcf=np.array([80.0, 150.0]), out_of_range='clip')
    with pytest.warns(InputRangeWarning) as caught:
        model.fuel_type = np.array([2, 14])

    assert len(caught) == 1
    summary = caught[0].message.diagnostic
    assert summary.input_name == 'gcf'
    assert summary.original_range == (150.0, 150.0)
    assert summary.count == 1
    with warnings.catch_warnings(record=True) as repeated:
        warnings.simplefilter('always')
        model.fuel_type = np.array([2, 14])
    assert not any(isinstance(item.message, InputRangeWarning) for item in repeated)
