"""Grass curing uses the same values and defaults through both names."""

import pickle
from warnings import catch_warnings, simplefilter

import numpy as np
import pytest
from test_cupy_consumption import cupy_core as cupy_core

from cffdrs import _rust
from cffdrs.cffbps import FBP as AutoFBP
from cffdrs.cffbps import fbpMultiprocessArray as auto_multiprocess
from cffdrs.cffbps.common import inputs
from cffdrs.cffbps.common.input_ranges import InputRangeError, validate_input_range
from cffdrs.cffbps.python import FBP as PythonFBP
from cffdrs.cffbps.python import fbpMultiprocessArray
from cffdrs.cffbps.python.equations import wheat
from cffdrs.cffbps.rust import FBP as RustFBP

_SITE = dict(wx_date=20230701, lat=55., long=-110., elevation=500., slope=20., aspect=180.,
             ws=20., wd=270., ffmc=90., bui=80.)
_WARNING = 'gcf.*deprecated.*next release.*gc'


# ---- helpers ----
def _build(backend, cupy_core, **options):
    model = {'python': PythonFBP, 'rust': RustFBP, 'auto': AutoFBP, 'cupy': cupy_core.FBP}[backend]()
    if backend == 'auto':
        options['backend'] = 'python'
    model.initialize(fuel_type=np.array([14, 30]), cheney_mf_override=8., gfl=.4,
                     out_request=['hros', 'hfi', 'sfc'], **_SITE, **options)
    return model


# ---- aliases ----
@pytest.mark.parametrize('backend', ('python', 'rust', 'auto', 'cupy'))
def test_grass_curing_initialization_and_update_aliases(backend, cupy_core):
    with catch_warnings(), np.errstate(all='ignore'):
        simplefilter('error', DeprecationWarning)
        model = _build(backend, cupy_core, gc=60.)
        baseline = model.runFBP()
        with pytest.warns(DeprecationWarning, match=_WARNING):
            alias = _build(backend, cupy_core, gcf=60.)
        np.testing.assert_allclose(alias.runFBP(), baseline)
        np.testing.assert_allclose(cupy_core.cp.asnumpy(alias.gc), 60.)
        with pytest.warns(DeprecationWarning, match=_WARNING):
            np.testing.assert_allclose(cupy_core.cp.asnumpy(alias.gcf), 60.)
        with pytest.warns(DeprecationWarning, match=_WARNING) as warnings:
            alias.gcf = 70.
        assert warnings[0].filename == __file__
        np.testing.assert_allclose(cupy_core.cp.asnumpy(alias.gc), 70.)
        with pytest.warns(DeprecationWarning, match=_WARNING):
            alias.setParams({'gcf': 75.})
        np.testing.assert_allclose(cupy_core.cp.asnumpy(alias.gc), 75.)
        with pytest.raises(TypeError, match='gcf.*gc|gc.*gcf'):
            alias.setParams({'gc': 55., 'gcf': 65.})
        np.testing.assert_allclose(cupy_core.cp.asnumpy(alias.gc), 75.)
        with pytest.warns(DeprecationWarning, match=_WARNING):
            alias.setParams({'gcf': None})
        np.testing.assert_allclose(cupy_core.cp.asnumpy(alias.gc), [80., 100.])
        with pytest.raises(TypeError, match='gc.*gcf'):
            _build(backend, cupy_core, gc=None, gcf=60.)


def test_native_grid_accepts_both_curing_names():
    arguments = dict(fuel_type=14, pc=50., pdf=35., gfl=.35, **_SITE)
    grid = _rust.FbpGrid(**arguments, gc=60.)
    with pytest.warns(DeprecationWarning, match=_WARNING):
        legacy = _rust.FbpGrid(**arguments, gcf=60.)
    assert grid.get('gc').item() == legacy.get('gc').item() == 60.
    with pytest.warns(DeprecationWarning, match=_WARNING):
        legacy.apply_inputs(None, {'gcf': 75.})
    with pytest.warns(DeprecationWarning, match=_WARNING):
        assert legacy.get('gcf').item() == 75.
    with pytest.warns(DeprecationWarning, match=_WARNING):
        defaulted = _rust.FbpGrid(**arguments, gcf=None)
    assert defaulted.get('gc').item() == 80.
    with pytest.raises(TypeError, match='gc.*gcf'):
        _rust.FbpGrid(**arguments, gc=None, gcf=60.)


@pytest.mark.parametrize('run', [fbpMultiprocessArray, auto_multiprocess], ids=['python', 'auto'])
def test_multiprocessing_and_wheat_equations_accept_deprecated_curing(run, monkeypatch):
    monkeypatch.setattr('cffdrs.cffbps.auto.configured_engine', lambda: None)
    options = dict(fuel_type=np.array([[[14, 30]]]), gfl=.4, cheney_mf_override=8.,
                   out_request=['hros', 'hfi'], num_processors=2, block_size=1, **_SITE)
    expected = run(**options, gc=60.)
    with pytest.warns(DeprecationWarning, match=_WARNING) as warnings:
        legacy = run(**options, gcf=60.)
    assert len(warnings) == 1
    assert warnings[0].filename == __file__
    np.testing.assert_allclose(legacy, expected)
    with pytest.warns(DeprecationWarning, match=_WARNING):
        actual = wheat.spread_rates(31, 20., 8., gcf=60.)
    np.testing.assert_array_equal(actual, wheat.spread_rates(31, 20., 8., gc=60.))


def test_python_loads_persisted_legacy_curing_state(cupy_core):
    model = _build('python', cupy_core, gc=np.array([60., 75.]))
    expected = model.runFBP()
    state = model.__dict__
    state['_gcf'] = state.pop('_gc')
    for suffix in ('', '_omitted', '_scalar_nan'):
        state['_raw']['gcf' + suffix] = state['_raw'].pop('gc' + suffix)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(restored.gc, [60., 75.])
    np.testing.assert_allclose(restored.runFBP(), expected)


def test_deep_input_helpers_preserve_deprecated_curing_and_validation():
    options = dict(fuel_type=14, pc=50, pdf=35, gfl=.35, d0=None, dj=None, out_request=None,
                   convert_fuel_type_codes=False, **_SITE)
    with pytest.warns(DeprecationWarning, match=_WARNING):
        verified = inputs.verify_inputs(**options, gcf=60.)
    with pytest.warns(DeprecationWarning, match=_WARNING):
        np.testing.assert_array_equal(verified.gcf, verified.gc)
    with pytest.warns(DeprecationWarning, match=_WARNING):
        prepared = inputs.prepare_inputs(**options, gcf=60.)
    np.testing.assert_array_equal(prepared.verified.gc, verified.gc)
    with pytest.warns(DeprecationWarning, match=_WARNING):
        np.testing.assert_array_equal(inputs.normalize_input('gcf', 0.), [.1])
    with pytest.warns(DeprecationWarning, match=_WARNING), pytest.raises(InputRangeError, match='gc'):
        validate_input_range('gcf', np.ma.array([120.]), shape=(1,))


def test_rust_curing_assigned_before_initialize_does_not_shadow_grid_input():
    model = RustFBP()
    with pytest.warns(DeprecationWarning, match=_WARNING):
        model.gcf = 55.
    with pytest.warns(DeprecationWarning, match=_WARNING):
        assert model.gcf == model.gc == 55.
    with pytest.raises(InputRangeError):
        model.initialize(fuel_type=14, gc=120., **_SITE)
    assert model.gc == 55.
    model.initialize(fuel_type=14, gc=88., **_SITE)
    with pytest.warns(DeprecationWarning, match=_WARNING):
        np.testing.assert_array_equal(model.gcf, model.gc)
    assert model.gc.item() == 88.
    with pytest.warns(DeprecationWarning, match=_WARNING):
        model.gcf = 70.
    assert model.gc.item() == 70.


@pytest.mark.parametrize('already_run', [False, True], ids=['initialized', 'completed'])
def test_cupy_restores_pre_wheat_curing_state(cupy_core, already_run):
    cp = cupy_core.cp
    fields = ['hfros', 'wsv', 'raz', 'sfc', 'accel']
    model = cupy_core.FBP()
    model.initialize(fuel_type=14, gc=55., gfl=.4, out_request=fields, **_SITE)
    with np.errstate(all='ignore'):
        if already_run:
            model.runFBP()
        state = model.__dict__
        state['gcf'] = state.pop('gc')
        for name in (
            '_bearing_source_aspect', '_bearing_source_wd', '_fuel_snapshot', '_grass_sources',
            '_has_used_wheat', '_inverted_aspect', '_inverted_wd', '_missing_fbp_weather',
            '_raw_aspect', '_raw_wd', '_running_fbp', '_wheat_mask', '_wheat_warned',
            'cheney_mf_override', 'rh', 'temp',
        ):
            del state[name]
        for name in ('open_fuel_types', 'non_crowning_fuels'):
            codes = state[name]
            state[name] = codes[~cp.isin(codes, cp.asarray([30, 31, 32]))]
        bearings = {name: cp.asnumpy(state[name]).item() for name in ('wd', 'aspect')}
        restored = pickle.loads(pickle.dumps(model))
        assert restored.gc.item() == 55.
        reference = cupy_core.FBP()
        reference.initialize(fuel_type=14, gc=55., gfl=.4, out_request=fields, **(_SITE | bearings))
        np.testing.assert_allclose(restored.runFBP(), reference.runFBP())
        restored.setParams({'gc': 70.})
        reference.setParams({'gc': 70.})
        np.testing.assert_allclose(restored.runFBP(), reference.runFBP())
        restored.setParams({'fuel_type': 30, 'cheney_mf_override': 8.})
        reference.initialize(fuel_type=30, gc=70., gfl=.4, cheney_mf_override=8.,
                             out_request=fields, **(_SITE | bearings))
        np.testing.assert_allclose(restored.runFBP(), reference.runFBP())


def test_cupy_restores_early_wheat_state_without_fuel_snapshot(cupy_core):
    model = _build('cupy', cupy_core, gc=55.)
    with np.errstate(all='ignore'):
        expected = model.runFBP()
        state = model.__dict__
        state['gcf'] = state.pop('gc')
        state['_grass_sources']['gcf'] = state['_grass_sources'].pop('gc')
        state['_use_raw_bearings'] = state.pop('_has_used_wheat')
        del state['_fuel_snapshot']
        del state['_running_fbp']
        restored = pickle.loads(pickle.dumps(model))
        np.testing.assert_allclose(restored.runFBP(), expected)


def test_python_restores_optional_inputs_absent_from_old_raw_state():
    model = PythonFBP()
    legacy = dict(fuel_type=np.array([14, 2]), pc=63., pdf=27., gfl=.4, gc=np.array([55., 79.]), **_SITE)
    model.initialize(**legacy)
    expected = model.runFBP()
    state = model.__dict__
    state['_gcf'] = state.pop('_gc')
    for name in ('pc', 'pdf', 'gfl', 'gc'):
        del state['_raw'][name]
    for name in ('_wheat_cells', '_wheat_warned', '_fuel_snapshot', '_range_policy'):
        del state[name]
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(restored.runFBP(), expected)
    wheat_inputs = dict(fuel_type=np.array([30, 2]), cheney_mf_override=8.)
    with pytest.warns(DeprecationWarning, match=_WARNING):
        restored.setParams({**wheat_inputs, 'gcf': 60.})
    reference = PythonFBP()
    reference.initialize(**(legacy | wheat_inputs | {'gc': 60.}))
    np.testing.assert_allclose(restored.runFBP(), reference.runFBP())
