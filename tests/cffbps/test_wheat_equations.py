"""Pinned ConPyro numerical parity and published wheat experiment checks."""

import json
from pathlib import Path

import numpy as np
import pytest

from cffdrs.cffbps.python.equations import wheat

_DATA = Path(__file__).parent / 'data' / 'golden'
_ORACLE = json.loads((_DATA / 'conpyro_wheat_snapshot.json').read_text(encoding='utf-8'))
_FIELD_DATA = json.loads((_DATA / 'cruz2020_wheat_table_a1.json').read_text(encoding='utf-8'))


# ---- helpers ----
def _numeric(value):
    return np.nan if value is None else value


# ---- equation tests ----
@pytest.mark.parametrize('case', _ORACLE['cases'])
def test_pinned_conpyro_equations(case):
    fuel, ws, wd, slope, aspect, mf, curing = (
        _numeric(case[key]) for key in ('fuel', 'ws', 'wd', 'slope', 'aspect', 'mf', 'gcf')
    )
    wsv, raz = wheat.effective_wind(fuel, ws, wd, slope, aspect, mf, curing)
    head, back = wheat.spread_rates(fuel, wsv, mf, curing)
    load = {30: .53, 31: .39, 32: .32}[fuel]
    hfi = head * load * wheat.heat_yield(mf) / 60
    actual = np.array([np.nan if np.ma.is_masked(x) else float(x)
                       for x in (wsv, raz, head, back, hfi)])
    expected = np.array([_numeric(x) for x in case['expected']])
    if np.isfinite(actual[1]) and np.isfinite(expected[1]):
        actual[1] = (actual[1] - expected[1] + 180) % 360 - 180
        expected[1] = 0
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10, equal_nan=True)


def test_cellwise_am60_override_and_mask():
    temp = np.ma.array([30., 30., 77.], mask=[False, False, True])
    actual = wheat.resolve_moisture(temp, [20., 20., 20.], [8., np.nan, np.nan])
    np.testing.assert_allclose(actual.filled(np.nan), [8., 6.19, np.nan])


# ---- field data tests ----
@pytest.mark.parametrize('condition', ('unharvested', 'harvested', 'baled'))
@pytest.mark.parametrize('fuel', (30, 31, 32))
def test_table_four_spread_plausibility(condition, fuel):
    rows = [row for row in _FIELD_DATA['fires'] if row['condition'] == condition]
    moisture = wheat.resolve_moisture([row['temp'] for row in rows],
                                      [row['rh'] for row in rows], None)
    predicted, _ = wheat.spread_rates(fuel, [row['u10'] for row in rows], moisture, 100)
    observed = np.array([row['ros_km_h'] for row in rows])
    residual = predicted * .06 - observed
    mae, mbe, mape = _FIELD_DATA['reported_statistics'][condition][fuel - 30]
    assert np.mean(np.abs(residual)) == pytest.approx(mae, abs=.1)
    assert np.mean(residual) == pytest.approx(mbe, abs=.1)
    assert 100 * np.mean(np.abs(residual) / observed) == pytest.approx(mape, abs=1.5)


@pytest.mark.parametrize('row', _FIELD_DATA['fires'], ids=lambda row: row['plot'])
def test_table_a1_intensity_plausibility(row):
    intensity = row['consumed_kg_m2'] * wheat.heat_yield(row['mc_standing']) * row['ros_km_h'] / 3.6
    assert intensity == pytest.approx(row['intensity_kw_m'], rel=.01)
