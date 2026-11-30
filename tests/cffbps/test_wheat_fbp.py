"""Behavior of the wheat fuels through the public FBP interfaces."""

import json
from pathlib import Path
from warnings import catch_warnings, simplefilter

import numpy as np
import pytest

from cffdrs.cffbps import FBP as AutoFBP
from cffdrs.cffbps.common.inputs import WheatInputWarning
from cffdrs.cffbps.python import FBP, fbpMultiprocessArray

_BASE = dict(wx_date=20230701, lat=55., long=-110., elevation=500., slope=0., aspect=180., ws=20., wd=270.)
_OUTPUTS = ['wsv', 'raz', 'hros', 'bros', 'hfi', 'sfc', 'tfc', 'sros', 'cfb', 'cfc', 'fire_type', 'fi_class']
_ORACLE = json.loads((Path(__file__).parent / 'data/golden/conpyro_wheat_snapshot.json').read_text(encoding='utf-8'))


# ---- helpers ----
def _build(backend, **kwargs):
    if backend == 'python':
        model = FBP()
    else:
        model = AutoFBP()
        kwargs['backend'] = {'auto-python': 'python', 'auto-rust': 'auto'}.get(backend, backend)
    model.initialize(**(_BASE | {'out_request': _OUTPUTS} | kwargs))
    return model


# ---- public API tests ----
@pytest.mark.filterwarnings('ignore:Wheat consumed load')
@pytest.mark.parametrize('backend', ('python', 'auto-python', 'rust'))
@pytest.mark.parametrize('fuel, label, load', [
    (30, 'WHEAT_UNHARVESTED', .53), (31, 'WHEAT_HARVESTED', .39), (32, 'WHEAT_BALED', .32),
])
@pytest.mark.parametrize('slope', (0., 40.))
def test_python_wheat_scalar_matches_conpyro(backend, fuel, label, load, slope):
    expected = next(case['expected'] for case in _ORACLE['cases']
                    if (case['fuel'], case['slope'], case['ws'], case['mf']) == (fuel, slope, 20., 6.19))
    model = _build(backend, fuel_type=label, slope=slope, temp=30., rh=20.,
                   out_request=[*_OUTPUTS, 'isi', 'be', 'ffc', 'fuel_type'])
    wsv, raz, head, back, hfi, sfc, tfc, sros, cfb, cfc, fire_type, _ = model.runFBP()[:len(_OUTPUTS)]
    np.testing.assert_allclose([wsv, raz, head, back, hfi], expected, rtol=1e-10)
    assert sfc == tfc == pytest.approx(load)
    assert sros == head and cfb == cfc == 0 and fire_type == 1
    assert all(np.isnan(value) for value in model.getParams(['isi', 'be', 'ffc']))
    assert model.getParams(['fuel_type']) == [fuel]


@pytest.mark.filterwarnings('ignore:Wheat consumed load')
@pytest.mark.parametrize('backend', ('python', 'rust'))
@pytest.mark.parametrize('row', _ORACLE['class_cases'], ids=lambda row: f"{row['fuel']}-{row['case']}")
def test_wheat_cffdrs_pipeline_matches_conpyro_class_fixture(backend, row):
    expected = row['cffdrs_outputs']
    values = {name: np.nan if value is None else value for name, value in row['inputs'].items()}
    model = _build(backend, fuel_type=row['fuel'], out_request=list(expected), **values)
    np.testing.assert_allclose(model.runFBP(), [np.nan if value is None else value for value in expected.values()],
                               rtol=1e-10, atol=1e-10, equal_nan=True)


@pytest.mark.parametrize('backend', ('python', 'rust'))
def test_mixed_weather_masks_and_explicit_legacy_load(backend):
    model = _build(backend, fuel_type=np.array([2, 14, 30, 31, 32, 19, 20, 29]),
                   ffmc=np.array([90., 90., *([np.nan] * 6)]),
                   bui=np.array([80., 80., *([np.nan] * 6)]),
                   cheney_mf_override=np.array([np.nan, np.nan, 6.19, 6.19, 6.19, np.nan, np.nan, np.nan]),
                   gfl=.35, gcf=80.)
    head, load, fire_type = (model.runFBP()[_OUTPUTS.index(name)] for name in ('hros', 'sfc', 'fire_type'))
    assert np.all(head[:5] > 0)
    np.testing.assert_allclose(load[1:5], .35)
    np.testing.assert_array_equal(fire_type[2:7], [1, 1, 1, 0, 0])
    assert np.isnan(head[7])


@pytest.mark.filterwarnings('ignore:Wheat consumed load')
@pytest.mark.parametrize('backend', ('python', 'rust'))
def test_updates_revalidate_fuel_and_preserve_state_on_failure(backend):
    model = _build(backend, fuel_type=30, cheney_mf_override=8.)
    before = model.runFBP()
    with pytest.raises(ValueError, match='ffmc'):
        model.setParams({'fuel_type': 2})
    assert model.runFBP() == before
    model.setParams({'fuel_type': 2, 'ffmc': 90., 'bui': 80.})
    assert model.runFBP()[2] > 0
    model.setParams({'fuel_type': 32, 'cheney_mf_override': 6.19})
    assert model.runFBP()[5] == pytest.approx(.32)
    with pytest.raises(ValueError, match='temp'):
        model.cheney_mf_override = None
    assert model.runFBP()[5] == pytest.approx(.32)


@pytest.mark.parametrize('backend', ('python', 'rust'))
def test_wheat_warnings_are_counted_and_rollback_when_raised(backend):
    model = _build(backend, fuel_type=np.array([30, 30, 31, 20]), temp=30., rh=20.,
                   gfl=.5, out_request=['hros'])
    before = model.runFBP()[0]
    with catch_warnings():
        simplefilter('error', WheatInputWarning)
        with pytest.raises(WheatInputWarning, match='RH clipped.*3 cell'):
            model.rh = 150.
    np.testing.assert_allclose(model.runFBP()[0], before, equal_nan=True)
    with pytest.warns(WheatInputWarning, match='RH clipped.*3 cell') as captured:
        model.rh = 150.
    assert len(captured) == 1


@pytest.mark.filterwarnings('ignore:Wheat consumed load')
@pytest.mark.parametrize('backend', ('python', 'rust'))
def test_grass_input_attributes_report_effective_wheat_defaults(backend):
    model = _build(backend, fuel_type=np.array([14, 30, 31, 32]), ffmc=90, bui=80, cheney_mf_override=8.)
    np.testing.assert_allclose(model.gfl, [.35, .53, .39, .32])
    np.testing.assert_allclose(model.gcf, [80., 100., 100., 100.])
    with catch_warnings():
        simplefilter('ignore', WheatInputWarning)
        model.gcf = 0.
    np.testing.assert_allclose(model.gcf, [.1, 0., 0., 0.])


@pytest.mark.filterwarnings('ignore:Wheat consumed load')
def test_python_inplace_wheat_grass_inputs_affect_next_run():
    model = _build('python', fuel_type=np.array([30, 31]), cheney_mf_override=8.)
    model.gfl[0] = 0.2
    model.gcf[1] = 50.
    _, _, head, _, _, load, *_ = model.runFBP()
    np.testing.assert_allclose(load, [.2, .39])
    assert head[1] < _build('python', fuel_type=31, cheney_mf_override=8.).runFBP()[2]


@pytest.mark.filterwarnings('ignore:Wheat consumed load')
def test_python_grass_edits_survive_fuel_update_and_preserve_unedited_defaults():
    model = _build('python', fuel_type=np.array([30, 31, 31]), cheney_mf_override=8.)
    model.gfl[0] = 0.
    model.gcf[1] = 60.
    model.fuel_type = np.array([30, 32, 32])
    np.testing.assert_allclose(model.gfl, [0., .32, .32])
    np.testing.assert_allclose(model.gcf, [100., 60., 100.])
    assert model.runFBP()[2][0] == 0.


@pytest.mark.filterwarnings('ignore:Wheat consumed load')
def test_python_keeps_grass_edits_when_entering_wheat_from_legacy():
    model = _build('python', fuel_type=np.array([14, 15]), ffmc=90., bui=80.,
                   cheney_mf_override=8., gcf=np.array([85., 80.]))
    model.gcf[1] = 40.
    model.fuel_type = np.array([14, 32])
    np.testing.assert_allclose(model.gcf, [85., 40.])
    model.fuel_type = np.array([14, 15])
    model.gcf[0] = 50.
    model.fuel_type = np.array([14, 32])
    np.testing.assert_allclose(model.gcf, [50., 40.])


def test_python_keeps_an_inplace_firebreak_when_switching_to_wheat():
    model = _build('python', fuel_type=14, ffmc=90., bui=80., cheney_mf_override=8.)
    model.gfl[0] = 0.
    model.fuel_type = 30
    assert model.runFBP()[2] == 0.


@pytest.mark.filterwarnings('ignore:Wheat consumed load')
def test_python_inplace_moisture_edit_checks_weather_fallback():
    model = _build('python', fuel_type=np.array([30, 31]), cheney_mf_override=np.array([8., 8.]))
    model.cheney_mf_override[0] = np.nan
    with pytest.raises(ValueError, match='temp and rh'):
        model.runFBP()


@pytest.mark.parametrize('backend', ('python', 'rust'))
def test_combined_fuel_update_checks_injection_shape_before_mutation(backend):
    model = _build(backend, fuel_type=np.array([14, 14]), ffmc=90, bui=80,
                   out_request=['fuel_type', 'hros'])
    before = model.runFBP()
    with pytest.raises(ValueError, match='shape|broadcast'):
        model.setParams({'fuel_type': np.array([30, 31]), 'cheney_mf_override': 8., 'hros': np.ones(3)})
    for actual, expected in zip(model.runFBP(), before, strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('backend', ('python', 'rust'))
def test_replacement_fuel_shape_is_checked_before_a_wheat_transition(backend):
    model = _build(backend, fuel_type=np.array([30, 31]), cheney_mf_override=8., gfl=.4,
                   out_request=['fuel_type', 'hros'])
    before = model.runFBP()
    with pytest.raises(ValueError, match='shape'):
        model.setParams({'fuel_type': np.array([14, 2, 14]), 'ffmc': 90., 'bui': 80.})
    for actual, expected in zip(model.runFBP(), before, strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('backend', ('python', 'rust'))
def test_wheat_transition_rejects_an_incompatible_companion_wind_grid(backend):
    model = _build(backend, fuel_type=np.array([14, 14]), ffmc=90., bui=80.,
                   out_request=['fuel_type', 'hros'])
    before = model.runFBP()
    with pytest.raises(ValueError, match='shape'):
        model.setParams({'fuel_type': np.array([30, 31]), 'cheney_mf_override': 8., 'ws': np.ones((3, 2))})
    for actual, expected in zip(model.runFBP(), before, strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('backend', ('python', 'rust'))
def test_zero_dimensional_wheat_fuel_matches_scalar(backend):
    options = dict(cheney_mf_override=8., gfl=.4)
    scalar = _build(backend, fuel_type=30, **options).runFBP()
    array = _build(backend, fuel_type=np.array(30), **options).runFBP()
    np.testing.assert_allclose(array, scalar)


@pytest.mark.parametrize('backend', ('python', 'rust'))
def test_size_one_weather_update_broadcasts(backend):
    model = _build(backend, fuel_type=np.array([31, 32]), temp=30., rh=20., gfl=.4)
    before = model.runFBP()[2]
    model.temp = np.array(31.)
    model.rh = np.array([[20.]])
    assert np.all(model.runFBP()[2] > before)


@pytest.mark.parametrize('backend', ('python', 'rust'))
def test_first_staged_consumer_warns_once_for_each_wheat_input(backend):
    with catch_warnings():
        simplefilter('ignore', WheatInputWarning)
        model = _build(backend, fuel_type=32, gcf=10., cheney_mf_override=8.)
    model.reset()
    with pytest.warns(WheatInputWarning, match='consumed load.*1 cell') as captured:
        model.calcSFC()
    assert len(captured) == 1
    with pytest.warns(WheatInputWarning, match='curing outside.*1 cell') as captured:
        model.calcROS()
    assert len(captured) == 1
    with catch_warnings():
        simplefilter('error', WheatInputWarning)
        model.calcSFC()
        model.calcROS()


@pytest.mark.parametrize('backend', ('python', 'rust'))
def test_weather_grid_and_extinction_consumption(backend):
    model = _build(backend, fuel_type=32, slope=0.,
                   temp=np.array([[30., 30., np.nan]]), rh=20., gfl=.32,
                   cheney_mf_override=np.array([[np.nan, 24., np.nan]]),
                   ws=5., out_request=['hros', 'sfc', 'tfc', 'hfi', 'fire_type', 'fi_class'])
    head, sfc, tfc, hfi, fire_type, fi_class = model.runFBP()
    assert head[0, 0] > 0
    np.testing.assert_allclose(head[0, 1:], [0., np.nan])
    np.testing.assert_allclose(sfc, [[.32, 0., np.nan]])
    np.testing.assert_allclose(tfc, sfc)
    np.testing.assert_allclose(hfi[0, 1:], [0., np.nan])
    np.testing.assert_array_equal(fire_type, [[1, 0, 0]])
    np.testing.assert_array_equal(fi_class[0, 1:], [-99, -99])


def test_native_auto_threads_and_reinitialization():
    fuel = np.resize(np.array([2, 14, 30, 31, 32, 19, 20]), (64, 72))
    wheat = fuel >= 30
    spread = dict(fuel_type=fuel, ffmc=np.where(wheat, np.nan, 90.),
                  bui=np.where(wheat, np.nan, 80.), gfl=.4, slope=40.,
                  cheney_mf_override=np.where(wheat, 8., np.nan))
    serial = _build('rust', **spread, threads=1, out_request=['hfi'])
    native_auto = _build('auto-rust', **spread, threads=2, out_request=['hfi'])
    assert native_auto.backend_in_use == 'rust'
    np.testing.assert_array_equal(native_auto.runFBP()[0], serial.runFBP()[0])
    native_auto.initialize(**(_BASE | spread), out_request=['hros', 'raz'], threads=2)
    assert len(native_auto.runFBP()) == 2


@pytest.mark.filterwarnings('ignore:Wheat consumed load')
def test_native_convenience_binding_copies_strided_wheat_weather():
    from cffdrs import _rust

    fuel = np.array([[2, 32, 14, 31], [30, 2, 19, 20]], dtype=np.int32)[:, ::-1]
    def full(value):
        return np.full(fuel.shape, value)
    weather = full(6.19)[:, ::-1]
    args = (fuel, full(55.), full(-110.), full(500.), full(40.), full(180.), full(50.),
            full(100.), full(20.), full(270.), 20230701, 90., 80., 35., np.nan, 50.)
    assert np.isnan(_rust.run_fbp_grid(*args)['hros'][fuel >= 30]).all()
    native = _rust.run_fbp_grid(*args, cheney_mf_override=weather)
    cpu = _build('python', fuel_type=fuel, slope=40., ffmc=90., bui=80., gcf=100.,
                 gfl=np.where(fuel >= 30, np.nan, .35),
                 cheney_mf_override=weather).runFBP()
    np.testing.assert_allclose(native['hros'][fuel >= 30], cpu[2][fuel >= 30], rtol=1e-10)


@pytest.mark.parametrize('head', [10., np.nan, -1., np.inf, 0.])
@pytest.mark.parametrize('backend', ('python', 'rust'))
def test_zero_load_wins_over_staged_injection(backend, head):
    model = _build(backend, fuel_type=30, cheney_mf_override=np.nan,
                   temp=np.nan, rh=np.nan, gfl=0.)
    model.invertWindAspect()
    model.calcSF()
    model.calcISZ()
    model.calcISI_RSI_BE()
    model.calcROS()
    model.calcSFC()
    model.setParams({'hros': head})
    model.calcTFC()
    model.calcHFI()
    model.calcFireType()
    assert model.getParams(['hros', 'bros', 'sros', 'hfi', 'sfc', 'tfc', 'fire_type']) == [0] * 7


def test_python_multiprocessing_handles_barrier_only_block():
    fuel = np.array([[[30, 19], [30, 20]]])
    actual = fbpMultiprocessArray(**(_BASE | dict(fuel_type=fuel, ffmc=None, bui=None,
                                                 num_processors=2, block_size=1, gfl=.53, gcf=100.,
                                                 cheney_mf_override=6.19, out_request=['hros'])))
    model = _build('python', fuel_type=fuel, cheney_mf_override=6.19, gfl=.53, gcf=100.)
    np.testing.assert_allclose(actual[0], model.runFBP()[2], equal_nan=True)
