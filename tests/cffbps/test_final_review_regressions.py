"""Parity regressions for the final stateful and scalar export review findings."""
import pickle

import numpy as np
import pytest
from test_rust_backend import ALL, equal, make

from cffdrs.cffbps.common import inputs
from cffdrs.cffbps.common.input_ranges import InputRangeError


# ---- override raster tests ----
@pytest.mark.parametrize('backend', ['python', 'rust'])
@pytest.mark.parametrize(('field', 'base_value'), [('d0', 160.), ('dj', 182.), ('fmc', 90.)])
def test_foliar_override_can_be_the_only_raster(backend, field, base_value):
    shape = (2, 3)
    values = np.ma.array(base_value + np.arange(6.).reshape(shape), mask=[[False, False, False], [True, False, False]])
    values[0, 1] = -1.
    model = make(backend, fuel_type=6, **{field: values})
    reference = make(backend, fuel_type=np.full(shape, 6), **{field: values})
    actual = model.runFBP()
    assert actual[ALL.index('hros')].shape == shape
    for name, result, expected in zip(ALL, actual, reference.runFBP(), strict=True):
        np.testing.assert_allclose(np.broadcast_to(result, shape), np.broadcast_to(expected, shape), err_msg=name)
    model.set_override(field, None)
    assert model.runFBP()[ALL.index('hros')].shape == shape


@pytest.mark.parametrize('backend', ['python', 'rust'])
@pytest.mark.parametrize('route', ['set_override', 'setParams', 'calcFMC'])
def test_raster_override_requires_initializing_a_grid(backend, route):
    model = make(backend, fuel_type=6)
    values = np.full((2, 3), 160.)
    before = model.runFBP()
    with pytest.raises(ValueError, match='shape'):
        if route == 'set_override':
            model.set_override('d0', values)
        elif route == 'setParams':
            model.setParams({'d0': values, 'ws': 25.})
        else:
            model.calcFMC(d0=values, lat=50.)
    equal(model.runFBP(), before, scalar=True)


@pytest.mark.parametrize('backend', ['python', 'rust'])
def test_override_raster_takes_precedence_over_single_cell_arrays(backend):
    shape = (2, 3)
    days = np.full(shape, 160.)
    model = make(backend, fuel_type=np.array(6), ws=np.array([[[20.]]]), d0=days, dj=np.array([[[182.]]]))
    results = dict(zip(ALL, model.runFBP(), strict=True))
    for name in ('hros', 'fmc', 'nd'):
        assert results[name].shape == shape, name
    np.testing.assert_array_equal(results['nd'], np.full(shape, 22.))


@pytest.mark.parametrize('backend', ['python', 'rust'])
def test_single_cell_weather_update_preserves_override_grid_shape(backend):
    shape = (2, 3)
    model = make(backend, fuel_type=6, d0=np.full(shape, 160.))
    model.setParams({'ws': np.full((1, 1, 1), 20.)})
    assert model.runFBP()[ALL.index('hros')].shape == shape


@pytest.mark.parametrize('route', ['initialize', 'set_override', 'setParams', 'calcFMC'])
def test_rust_broadcasts_compatible_overrides_into_an_existing_grid(route):
    shape = (2, 3)
    fuel = np.full(shape, 6)
    values = np.ma.array([160., 161., 162.], mask=[False, True, False])
    model = make('rust', fuel_type=fuel, **({'d0': values} if route == 'initialize' else {}))
    if route == 'set_override':
        model.set_override('d0', values)
    elif route == 'setParams':
        model.setParams({'d0': values})
    elif route == 'calcFMC':
        model.calcFMC(d0=values)
    reference = make('python', fuel_type=fuel, d0=values)
    for name, result, expected in zip(ALL, model.runFBP(), reference.runFBP(), strict=True):
        np.testing.assert_allclose(result, np.broadcast_to(expected, shape), err_msg=name)


@pytest.mark.parametrize('route', ['set_override', 'setParams', 'attribute'])
def test_rust_fits_single_cell_override_before_applying_fuel_mask(route):
    fuel = np.ma.array(np.full((2, 3), 6), mask=[[False, True, False], [False, False, False]])
    model = make('rust', fuel_type=fuel)
    values = np.full((1, 1, 1), 144.)
    if route == 'set_override':
        model.set_override('d0', values)
    elif route == 'setParams':
        model.setParams({'d0': values})
    else:
        model.d0 = values
    expected = make('rust', fuel_type=fuel, d0=144.)
    equal(model.runFBP(), expected.runFBP())


@pytest.mark.parametrize('wind', [20., np.array([20.]), np.array([[[20.]]])])
def test_old_override_only_python_model_restores_raster_shape(wind):
    days = np.ma.array([[160, 161, 162], [163, 164, 165]], mask=[[0, 1, 0], [0, 0, 0]])
    model = make('python', fuel_type=6, ws=wind)
    # Older initialization stored the override but left the scalar templates in place.
    model._raw['dj'] = model._dj_supplied = days
    restored = pickle.loads(pickle.dumps(model))
    results = dict(zip(ALL, restored.runFBP(), strict=True))
    assert results['hros'].shape == days.shape
    np.testing.assert_array_equal(results['dj'], days.astype(float).filled(np.nan))
    restored.set_override('dj', days)


def test_old_python_model_restores_broadcastable_date_rasters():
    d0 = np.ma.array([[160], [170]])
    dj = np.ma.array([[145, 146, 147]])
    model = make('python', fuel_type=6, ws=np.array([20.]))
    model._raw['d0'] = model._d0_supplied = d0
    model._raw['dj'] = model._dj_supplied = dj
    restored = pickle.loads(pickle.dumps(model))
    results = dict(zip(ALL, restored.runFBP(), strict=True))
    assert results['hros'].shape == (2, 3)
    np.testing.assert_array_equal(results['nd'], np.abs(dj - d0))
    for backend in ('python', 'rust'):
        fresh = make(backend, fuel_type=6, ws=np.array([20.]), d0=d0, dj=dj)
        np.testing.assert_allclose(fresh.runFBP()[ALL.index('hros')], results['hros'])


# ---- raster fuel tests ----
@pytest.mark.parametrize('fuel', [*range(1, 21), 0, 99, 30, 31, 32])
def test_scalar_fuel_raster_matches_explicit_fuel_grid(fuel):
    ffmc = np.ma.array([[88., 89., 90.], [91., 92., 93.]], mask=[[False, True, False], [False, False, False]])
    options = dict(ffmc=ffmc, percentile_growth=75., cheney_mf_override=8., gfl=.45)
    reference = make('python', fuel_type=np.full(ffmc.shape, fuel), **options).runFBP()
    python = make('python', fuel_type=fuel, **options).runFBP()
    rust = make('rust', fuel_type=fuel, **options).runFBP()
    for name, expected, actual, native in zip(ALL, reference, python, rust, strict=True):
        full = np.broadcast_to(expected, ffmc.shape)
        np.testing.assert_allclose(np.broadcast_to(actual, ffmc.shape), full, equal_nan=True, err_msg=name)
        np.testing.assert_allclose(native, full, rtol=1e-9, atol=1e-12, equal_nan=True, err_msg=name)
    for name in ('a', 'cbh', 'cfl', 'hros', 'hfi'):
        assert python[ALL.index(name)].shape == ffmc.shape, name


def test_staged_c6_canopy_accepts_scalar_fuel_replacement():
    ffmc = np.array([[88., 89.], [90., 91.]])
    model = make('python', fuel_type=np.full(ffmc.shape, 2), ffmc=ffmc)
    model.getCBH_CFL()
    model.setParams({'fuel_type': 'C6'})
    model.getCBH_CFL(ftype=6, cbh=4., cfl=.9)
    cbh, cfl = model.getParams(['cbh', 'cfl'])
    np.testing.assert_array_equal(cbh, np.full(ffmc.shape, 4.))
    np.testing.assert_array_equal(cfl, np.full(ffmc.shape, .9))


@pytest.mark.parametrize('ftype', [None, 2], ids=['all-fuels', 'one-fuel'])
def test_staged_canopy_lookup_preserves_existing_masks_with_scalar_fuel(ftype):
    ffmc = np.full((2, 3), 90.)
    canopy_mask = [[True, False, False], [False, True, False]]
    models = [make('python', fuel_type=fuel, ffmc=ffmc) for fuel in (2, np.full(ffmc.shape, 2))]
    for model in models:
        model.setParams({'cbh': np.ma.array(np.full(ffmc.shape, 4.), mask=canopy_mask),
                         'cfl': np.ma.array(np.full(ffmc.shape, .9), mask=canopy_mask)})
        model.getCBH_CFL(ftype=ftype)
    actual, expected = (model.getParams(['cbh', 'cfl']) for model in models)
    for result, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(np.isnan(reference), canopy_mask)
        np.testing.assert_array_equal(result, reference)


@pytest.mark.parametrize('ffmc', [90., np.full((2, 3), 90.)], ids=['scalar-weather', 'raster-weather'])
def test_staged_c6_canopy_override_skips_masked_scalar_fuel(ffmc):
    model = make('python', fuel_type=99, ffmc=ffmc)
    before = model.getParams(['cbh', 'cfl'])
    model.getCBH_CFL(ftype=6, cbh=4., cfl=.9)
    for actual, expected in zip(model.getParams(['cbh', 'cfl']), before, strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('fuel', [np.array(99), np.ma.array(6, mask=True)], ids=['invalid-code', 'masked-cell'])
def test_zero_dimensional_masked_fuel_matches_a_one_cell_mask(fuel):
    result = make('python', fuel_type=fuel).runFBP()
    reference = make('python', fuel_type=np.array([0])).runFBP()
    for name, actual, expected in zip(ALL, result, reference, strict=True):
        np.testing.assert_allclose(np.ravel(actual), np.ravel(expected), equal_nan=True, err_msg=name)


@pytest.mark.parametrize('backend', ['python', 'rust'])
@pytest.mark.parametrize('fuel', [6, 30, 99])
def test_single_fuel_update_with_extra_singleton_axes_keeps_grid_shape(backend, fuel):
    ffmc = np.array([[88., 89., 90.], [91., 92., 93.]])
    options = dict(ffmc=ffmc, gfl=.45, cheney_mf_override=8.)
    model = make(backend, fuel_type=2, **options)
    model.runFBP()
    model.setParams({'fuel_type': np.full((1, 1, 1), fuel)})
    result = model.runFBP()
    reference = make(backend, fuel_type=np.full(ffmc.shape, fuel), **options).runFBP()
    assert result[ALL.index('hros')].shape == ffmc.shape
    for name, actual, expected in zip(ALL, result, reference, strict=True):
        np.testing.assert_allclose(np.broadcast_to(actual, ffmc.shape), np.broadcast_to(expected, ffmc.shape),
                                   equal_nan=True, err_msg=name)


@pytest.mark.parametrize('fuel', [6, 99])
def test_saved_singleton_fuel_update_recovers_original_grid_shape(monkeypatch, fuel):
    ffmc = np.full((2, 3), 90.)
    model = make('python', fuel_type=2, ffmc=ffmc)
    # Earlier releases retained every axis on an accepted one-cell replacement.
    with monkeypatch.context() as patch:
        patch.setattr(inputs, 'normalize_single_cell_shape', lambda codes, shape: codes)
        model.setParams({'fuel_type': np.full((1, 1, 1), fuel)})
    model.runFBP()
    model.calibration_data = np.arange(6).reshape(1, 2, 3)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.calibration_data, model.calibration_data)
    assert restored.ffmc.shape == ffmc.shape
    assert restored.hros.shape == ffmc.shape
    restored.calcROS()
    assert restored.bros.shape == ffmc.shape
    reference = make('python', fuel_type=np.full(ffmc.shape, fuel), ffmc=ffmc)
    for name, actual, expected in zip(ALL, restored.runFBP(), reference.runFBP(), strict=True):
        np.testing.assert_allclose(np.broadcast_to(actual, ffmc.shape), np.broadcast_to(expected, ffmc.shape),
                                   equal_nan=True, err_msg=name)


@pytest.mark.filterwarnings('ignore:Setting the shape on a NumPy array has been deprecated:DeprecationWarning')
def test_in_place_singleton_fuel_shape_edit_keeps_the_live_array_in_sync():
    ffmc = np.full((2, 3), 90.)
    model = make('python', fuel_type=2, ffmc=ffmc)
    fuel = model.fuel_type
    fuel.shape = (1, 1, 1)
    fuel[...] = 6
    model.runFBP()
    assert np.shares_memory(model.fuel_type, fuel)
    assert model.hros.shape == ffmc.shape
    assert model.fuel_type.shape == (1,)


@pytest.mark.filterwarnings('ignore:Setting the shape on a NumPy array has been deprecated:DeprecationWarning')
def test_rejected_live_fuel_unmask_preserves_the_cell_under_the_mask():
    model = make('python', fuel_type=6, ffmc=np.full((2, 3), 90.))
    live = model.fuel_type
    live.mask = True
    model.calcSF()
    model.setParams({'ws': -2.})
    live.shape = ()
    live.mask = False
    with pytest.raises(InputRangeError):
        model.calcSF()
    assert np.shares_memory(model.fuel_type, live)
    assert model.fuel_type.shape == (1,)
    assert model.fuel_type.mask.item()
    assert model.fuel_type.data.item() == 6


# ---- scalar tests ----
@pytest.mark.parametrize('missing', ['ws', 'wd', 'ffmc', 'bui', 'slope'])
def test_scalar_producer_mask_snapshot(missing):
    models = [make(backend, **{missing: np.nan}) for backend in ('rust', 'python')]
    for model in models:
        for stage in ('invertWindAspect', 'calcSF', 'calcISZ', 'calcISI_RSI_BE', 'calcROS'):
            getattr(model, stage)()
        model.setParams({missing: 30.})
    equal(models[0].getParams(ALL), models[1].getParams(ALL), scalar=True)


@pytest.mark.parametrize('missing', ['ws', 'lat', 'fuel_type', 'd0'])
def test_scalar_independent_injected_producer(missing):
    models = [make(backend, **{missing: 0 if missing == 'fuel_type' else np.nan}) for backend in ('rust', 'python')]
    for model in models:
        model.setParams({'hros': 2., 'tfc': 3.})
        model.calcHFI()
        model.calcFireIntensityClass()
    fields = ['hros', 'tfc', 'hfi', 'fi_class']
    for name, actual, expected in zip(fields, *(m.getParams(fields) for m in models), strict=True):
        assert actual == expected, name
        assert type(actual) is type(expected), name


@pytest.mark.parametrize('missing', ['d0', 'dj', 'lat', 'long', 'elevation'])
def test_scalar_date_and_geography_controls(missing):
    equal(make(**{missing: np.nan}).runFBP(), make('python', **{missing: np.nan}).runFBP(), scalar=True)


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf, 1000.])
def test_scalar_injected_intensity_mask_and_infinity(value):
    models = [make(backend, ws=np.nan) for backend in ('rust', 'python')]
    for model in models:
        model.setParams({'hfi': value})
        model.calcFireIntensityClass()
        model.setParams({'hfi': 100.})
    actual, expected = (model.getParams(['fi_class'])[0] for model in models)
    assert actual == expected
    assert type(actual) is type(expected)


def test_scalar_new_missing_input_does_not_remask_old_producer():
    models = [make(backend) for backend in ('rust', 'python')]
    for model in models:
        for stage in ('invertWindAspect', 'calcSF', 'calcISZ', 'calcISI_RSI_BE', 'calcROS'):
            getattr(model, stage)()
        model.setParams({'ws': np.nan, 'lat': np.nan, 'fuel_type': 0})
        model.setParams({'tfc': 3.})
        model.calcHFI()
        model.calcFireIntensityClass()
    fields = ['hros', 'hfi', 'fi_class']
    for name, actual, expected in zip(fields, *(model.getParams(fields) for model in models), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-12, err_msg=name)
        assert type(actual) is type(expected), name


def test_scalar_provenance_cannot_restore_freed_storage():
    model = make(out_request=['hfi'], ws=np.nan)
    model.runFBP()
    with pytest.raises(ValueError, match='freed'):
        model.getParams(['hros'])


@pytest.mark.parametrize('missing', ['lat', 'long', 'elevation'])
@pytest.mark.parametrize('fuel', [10, 11, 12, 13])
@pytest.mark.parametrize('percentile', [10, 90])
def test_scalar_mixedwood_growth_keeps_the_foliar_moisture_mask(missing, fuel, percentile):
    kwargs = {'fuel_type': fuel, 'percentile_growth': percentile, missing: np.nan}
    equal(make(**kwargs).runFBP(), make('python', **kwargs).runFBP(), scalar=True)


# ---- other tests ----
@pytest.mark.parametrize('scalar', [True, False])
@pytest.mark.parametrize('fuel', [2, 19, 20, 0])
@pytest.mark.parametrize(('stage', 'injected', 'fields'), [
    ('calcC6HROS', {'hros': 10.}, ['hros']),
    ('calcC6CROS', {'cros': 12.}, ['cros']),
    ('calcROS', {'rsi': 2., 'brsi': 3., 'be': 4., 'sros': 5.}, ['hros', 'bros', 'sros']),
    ('calcRSO', {'sfc': 2., 'csfi': 300.}, ['rso']),
    ('getCBH_CFL', {'cbh': 5., 'cfl': 3.}, ['cbh', 'cfl']),
])
def test_nonmodeled_stage_consumes_injections(scalar, fuel, stage, injected, fields):
    kwargs = {'fuel_type': fuel if scalar else np.array([fuel], dtype=np.int8)}
    models = [make(backend, **kwargs) for backend in ('rust', 'python')]
    for model in models:
        model.setParams(injected)
        getattr(model, stage)()
    for name, actual, expected in zip(fields, *(m.getParams(fields) for m in models), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-12, equal_nan=True, err_msg=name)
        if scalar:
            assert type(actual) is type(expected), name


@pytest.mark.parametrize('scalar', [True, False])
@pytest.mark.parametrize('fuel', [2, 6, 10, 16])
@pytest.mark.parametrize('missing', ['ws', 'wd', 'ffmc', 'bui', 'slope', 'aspect'])
def test_weather_mask_all_outputs(scalar, fuel, missing):
    kwargs = {'fuel_type': fuel if scalar else np.array([fuel], dtype=np.int8), missing: np.nan}
    equal(make(**kwargs).runFBP(), make('python', **kwargs).runFBP(), scalar=scalar)


@pytest.mark.parametrize('scalar', [True, False])
@pytest.mark.parametrize('activation', [0., 1., np.nan, np.inf])
def test_c6_activation_consumes_injection_not_current_weather(scalar, activation):
    kwargs = {'fuel_type': 6 if scalar else np.array([6]), 'bui': np.nan}
    models = [make(backend, **kwargs) for backend in ('rust', 'python')]
    for model in models:
        model.setParams({'c6_blend_cfc': activation, 'isi': 10., 'fme': 1.})
        model.calcC6CROS()
        model.setParams({'bui': 80.})
    actual, expected = (model.getParams(['cros'])[0] for model in models)
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-12, equal_nan=True)
    if scalar:
        assert type(actual) is type(expected)


def test_unmasked_growth_nan_remains_nonfinite():
    equal(make(percentile_growth=np.nan).runFBP(),
          make('python', percentile_growth=np.nan).runFBP(), scalar=True)


@pytest.mark.parametrize('keep', [False, True])
@pytest.mark.parametrize('fuel', [0, 19, 20])
def test_native_nonmodeled_rso_retention(keep, fuel):
    from test_rust_fbpgrid import make as native_make

    grid = native_make(fuel_type=fuel, stages=['calcRSO'], out_request=[], keep=['rso'] if keep else [])
    grid.set('sfc', 2.)
    grid.set('csfi', 300.)
    grid.run_stage('calcRSO')
    if keep:
        assert grid.get('rso').item() == 0.5
    else:
        with pytest.raises(ValueError, match='freed'):
            grid.get('rso')
    with pytest.raises(ValueError, match='freed'):
        grid.run_stage('calcRSO')


@pytest.mark.parametrize('scalar', [True, False])
@pytest.mark.parametrize('route', ['set_override', 'setParams', 'attribute'])
@pytest.mark.parametrize('name', ['d0', 'dj'])
def test_missing_date_override_exports_nan_before_and_after_calcfmc(name, route, scalar):
    kwargs = {} if scalar else {'fuel_type': np.array([[2, 2]]), 'lat': np.array([[55., 55.]])}
    models = [make(backend, **kwargs) for backend in ('rust', 'python')]
    for model in models:
        if route == 'set_override':
            model.set_override(name, np.nan)
        elif route == 'setParams':
            model.setParams({name: np.nan})
        else:
            setattr(model, name, np.nan)
    for stage in (None, 'calcFMC'):
        if stage:
            for model in models:
                model.calcFMC()
        actual, expected = (np.asarray(m.getParams([name])[0], dtype=float) for m in models)
        assert np.isnan(expected).all()
        assert np.isnan(actual).all(), f'{name} via {route} after {stage}: {actual}'


@pytest.mark.parametrize('route', ['initialize', 'setParams', 'attribute'])
@pytest.mark.parametrize('kwargs', [{}, {'fuel_type': 10, 'lat': np.nan}])
def test_percentile_growth_none_means_no_adjustment(route, kwargs):
    models = []
    for backend in ('rust', 'python'):
        model = make(backend, **kwargs, **({'percentile_growth': None} if route == 'initialize' else {}))
        if route == 'setParams':
            model.setParams({'percentile_growth': None})
        elif route == 'attribute':
            model.percentile_growth = None
        models.append(model)
    equal(models[0].runFBP(), models[1].runFBP(), scalar=True)
    reference = make('python', **kwargs, percentile_growth=50).runFBP()
    equal(models[1].runFBP(), reference, scalar=True)
