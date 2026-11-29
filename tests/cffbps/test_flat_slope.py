"""Flat-ground wind and spread contracts across FBP backends."""

import numpy as np
import pytest

BASE = dict(fuel_type=2, wx_date=20230715, lat=55.0, long=-110.0, elevation=100.0, bui=80.0)
FIELDS = ['wse1', 'wse2', 'wse', 'wsx', 'wsy', 'wsv', 'raz', 'isf', 'fF', 'hros', 'bros']
INTENSITY_STAGES = (
    'calcISZ', 'calcISI_RSI_BE', 'calcROS', 'calcSFC', 'calcTFC', 'calcHFI', 'calcFireIntensityClass',
)


# ---- flat slope tests ----

def test_flat_grass_with_tiny_positive_curing_has_valid_wind(backend_fbp):
    fbp = backend_fbp()
    fbp.initialize(
        **(BASE | {'fuel_type': 14}), gcf=1e-18, ffmc=90.0, slope=0.0,
        aspect=np.nan, ws=20.125, wd=14.0, out_request=FIELDS,
    )
    result = dict(zip(FIELDS, fbp.runFBP(), strict=True))

    assert result['isf'] == 0.208 * result['fF'] > 0.0
    assert result['wse'] == 0.0
    assert result['wsv'] == 20.125


@pytest.mark.parametrize(('field', 'value'), [
    ('fF', np.inf), ('isz', np.inf), ('isz', -2.0),
])
def test_flat_invalid_moisture_keeps_the_aspect_mask(backend_fbp, field, value):
    fbp = backend_fbp()
    fields = ['wsv', 'hros', 'hfi', 'fi_class']
    fbp.initialize(**BASE, ffmc=90.0, slope=0.0, aspect=np.nan, ws=20.125, wd=14.0, out_request=fields)
    fbp.invertWindAspect()
    fbp.calcSF()
    fbp.calcISZ()
    fbp.setParams({field: value})
    for stage in INTENSITY_STAGES[1:]:
        getattr(fbp, stage)()
    result = fbp.getParams(fields)

    assert result == [0.0] * len(fields)
    assert all(type(output) is float for output in result)


@pytest.mark.parametrize(('route', 'fuel', 'bui', 'ws'), [
    ('fused', 2, 0.0, 20.125), ('fused', 9, 40.0, 20.125),
    ('staged', 2, 0.0, 20.125), ('staged', 9, 40.0, 20.125),
    ('injected_sf', 2, 0.0, 20.125),
])
def test_flat_no_spread_keeps_its_intensity_class(backend_fbp, fuel, bui, route, ws):
    for aspect in (137.0, np.nan):
        fbp = backend_fbp()
        fields = ['hfi', 'fi_class']
        fbp.initialize(
            **(BASE | {'fuel_type': fuel, 'bui': bui}),
            ffmc=90.0, slope=0.0, aspect=aspect, ws=ws, wd=14.0, out_request=fields,
        )
        if route == 'fused':
            hfi, fi_class = fbp.runFBP()
        else:
            fbp.invertWindAspect()
            fbp.calcSF()
            if route == 'injected_sf':
                fbp.setParams({'sf': 2.0})
            for stage in INTENSITY_STAGES:
                getattr(fbp, stage)()
                if route == 'staged' and stage == 'calcISI_RSI_BE':
                    fbp.setParams({'slope': 10.0})
            hfi, fi_class = fbp.getParams(fields)

        assert hfi == 0.0
        if route == 'injected_sf' and np.isnan(aspect):
            assert fi_class == 0.0 and type(fi_class) is float
        else:
            assert fi_class == -99 and type(fi_class) is int


@pytest.mark.parametrize('fused', [False, True])
def test_flat_scalar_internal_wind_diagnostic_keeps_public_liveness(fused):
    from cffdrs.cffbps.rust import FBP

    fbp = FBP()
    fbp.initialize(**BASE, ffmc=90.0, slope=0.0, aspect=np.nan, ws=20.125, wd=14.0, out_request=['hros'])
    assert fbp.getParams(['wsy']) == [0.0]
    if fused:
        fbp.runFBP()
    else:
        for stage in ('invertWindAspect', 'calcSF', 'calcISZ', 'calcISI_RSI_BE'):
            getattr(fbp, stage)()
    with pytest.raises(ValueError, match='freed'):
        fbp.getParams(['wsy'])
    if not fused:
        fbp.setParams({'wsy': 10.0})
        assert fbp.getParams(['wsy']) == [10.0]


@pytest.mark.parametrize('ffmc', [0.0, 90.0])
@pytest.mark.parametrize('wd', [3.0, 14.0, 26.0, 180.0])
def test_flat_scalar_uses_input_wind_exactly(backend_fbp, ffmc, wd):
    results = []
    for aspect in (0.0, 137.0, 270.0, np.nan):
        fbp = backend_fbp()
        fbp.initialize(**BASE, ffmc=ffmc, slope=0.0, aspect=aspect, ws=20.125, wd=wd, out_request=FIELDS)
        results.append(dict(zip(FIELDS, fbp.runFBP(), strict=True)))

    for result in results:
        assert result['wse1'] == result['wse'] == 0.0
        assert result['wsv'] == 20.125
        assert result['isf'] == 0.208 * result['fF']
        assert result['wse2'] == pytest.approx(29.0637087651544)
        assert result['hros'] > 0.0
        assert result == results[0]


def test_flat_wind_rules_apply_cell_by_cell(backend_fbp):
    fbp = backend_fbp()
    fbp.initialize(
        **(BASE | {'fuel_type': np.full((2, 4), 2, dtype=np.int8)}),
        slope=np.array([[0., 0., 0., 10.], [0., 0., np.nan, 1e-18]]),
        aspect=np.array([[0., np.nan, np.nan, np.nan], [137., 137., 137., np.nan]]),
        ws=np.array([[20.125, 20.125, 0., 20.125], [20.125, 20.125, 20.125, 20.125]]),
        wd=np.array([[14., 14., 14., 14.], [14., np.nan, 14., 14.]]),
        ffmc=np.array([[90., 90., 90., 90.], [np.nan, 90., 90., 90.]]),
        out_request=FIELDS,
    )
    result = dict(zip(FIELDS, fbp.runFBP(), strict=True))

    np.testing.assert_array_equal(result['wse'][0, :3], [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(result['wsv'][0, :3], [20.125, 20.125, 0.0])
    assert result['raz'][0, 2] == 0.0
    assert np.isnan(result['wse'][1, 0])
    assert result['wse'][1, 1] == 0.0
    assert np.isnan(result['wsv'][1, 3])  # An SF rounded to 1 does not make a positive slope flat.
    for field in ('wsx', 'wsy', 'wsv', 'raz', 'hros', 'bros'):
        assert result[field][0, 0] == result[field][0, 1]
        assert np.isnan(result[field][0, 3])
        assert np.isnan(result[field][1, :3]).all()

@pytest.mark.parametrize(('field', 'value'), [('ffmc', 102.0), ('ffmc', np.inf), ('ws', np.inf)])
def test_invalid_flat_ground_inputs_are_range_errors(backend_fbp, field, value):
    from cffdrs.cffbps import InputRangeError

    args = BASE | {'ffmc': 90.0, 'slope': 0.0, 'aspect': np.nan, 'ws': 20.125, 'wd': 14.0, field: value}
    with pytest.raises(InputRangeError) as caught:
        backend_fbp().initialize(**args)
    assert caught.value.input_name == field
