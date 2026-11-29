"""Regression tests for FBP input ranges and the shared Python validator."""

import pickle

import numpy as np
import pytest

from cffdrs.cffbps.python import FBP

_BASE = dict(fuel_type=2, wx_date=20230615, lat=55.0, long=-110.0, elevation=500.0,
             slope=40.0, aspect=270.0, ws=20.0, wd=0.0, ffmc=90.0, bui=80.0)


# ---- clipping ----
def test_clip_reports_outliers_but_omits_rounding_noise():
    from cffdrs.cffbps.common.input_ranges import validate_input_range

    source = np.ma.array([101.0000001, 105.0, -10.0, -9999.0, 90.0],
                         mask=[False, False, False, True, False])
    values, report = validate_input_range('ffmc', source, shape=(5,), out_of_range='clip')

    np.testing.assert_array_equal(values.compressed(), [101.0, 101.0, 0.0, 90.0])
    np.testing.assert_array_equal(values.mask, source.mask)
    np.testing.assert_array_equal(source.data, [101.0000001, 105.0, -10.0, -9999.0, 90.0])
    assert report.input_name == 'ffmc'
    assert report.valid_range == (0.0, 101.0)
    assert report.count == 2
    assert report.original_range == (-10.0, 105.0)


@pytest.mark.parametrize('mode', ['error', 'clip'])
@pytest.mark.parametrize('value', [-np.inf, np.inf])
def test_infinity_is_invalid_even_with_no_upper_bound(mode, value):
    from cffdrs.cffbps.common.input_ranges import InputRangeError, validate_input_range

    with pytest.raises(InputRangeError) as caught:
        validate_input_range('ws', np.ma.array([value]), shape=(), out_of_range=mode)

    assert caught.value.valid_range == (0.0, None)
    assert caught.value.indices == ((),)
    assert caught.value.values == (value,)


# ---- diagnostics ----
def test_broadcast_scalar_counts_only_unmasked_fuel_cells():
    from cffdrs.cffbps.common.input_ranges import InputRangeError, validate_input_range

    fuel_mask = np.array([[True, False, False], [False, True, False]])
    with pytest.raises(InputRangeError) as caught:
        validate_input_range('ws', np.ma.array([-9999]), shape=(2, 3), fuel_mask=fuel_mask)

    error = caught.value
    assert error.count == 4
    assert error.indices == ((0, 1), (0, 2), (1, 0), (1, 2))
    assert error.values == (-9999,) * 4
    assert 'nodata' in str(error).lower()


def test_error_sample_uses_row_major_order_and_is_bounded():
    from cffdrs.cffbps.common.input_ranges import InputRangeError, validate_input_range

    source = np.ma.array(np.asfortranarray([[32767, -2, -3], [4, 65535, -6], [-7, -8, -9]]),
                         mask=[[False, False, True], [False, False, False], [False, False, False]])
    with pytest.raises(InputRangeError) as caught:
        validate_input_range('pc', source, shape=(3, 3))

    error = caught.value
    assert error.count == 7
    assert error.indices == ((0, 0), (0, 1), (1, 1), (1, 2), (2, 0))
    assert error.values == (32767, -2, 65535, -6, -7)
    assert error.likely_nodata == (32767, 65535)


def test_float32_nodata_hints_survive_serialization():
    from cffdrs.cffbps.common.input_ranges import InputRangeError, validate_input_range

    source = np.ma.array([-3.4028235e38], dtype=np.float32)
    with pytest.raises(InputRangeError) as caught:
        validate_input_range('ws', source, shape=())
    error = pickle.loads(pickle.dumps(caught.value))

    assert error.input_name == 'ws'
    assert error.likely_nodata == (-3.4028235e38,)
    assert 'nodata' in str(error).lower()


# ---- dtypes ----
@pytest.mark.parametrize('field', ['aspect', 'bui', 'ffmc', 'gfl', 'pc', 'pdf', 'ws'])
@pytest.mark.parametrize('dtype', [np.float32, np.uint8])
def test_normalized_fields_keep_previous_promotion_and_mask(field, dtype):
    from cffdrs.cffbps.common.inputs import normalize_model_input

    values = np.ma.array([12, 25], dtype=dtype, mask=[False, True])
    expected = np.ma.where(values < 0, 270 if field == 'aspect' else 0, values)
    result = normalize_model_input(field, values)
    assert result.dtype == expected.dtype
    np.testing.assert_array_equal(result.mask, expected.mask)
    np.testing.assert_array_equal(result.compressed(), expected.compressed())


# ---- flat aspect ----
def test_exact_flat_aspect_flag_survives_range_validation():
    from cffdrs.cffbps.common.input_ranges import validate_input_range

    source = np.ma.array([-1.0, 0.0, 360.0])
    values, report = validate_input_range('aspect', source, shape=(3,))

    np.testing.assert_array_equal(values, [-1.0, 0.0, 360.0])
    assert report is None


@pytest.mark.parametrize('value', [-1.00000001, -0.99999999])
def test_aspect_values_close_to_flat_flag_are_out_of_range(value):
    from cffdrs.cffbps.common.input_ranges import InputRangeError, validate_input_range

    with pytest.raises(InputRangeError):
        validate_input_range('aspect', np.ma.array([value]), shape=())


# ---- public entry points ----
def test_public_default_rejects_undeclared_wind_nodata():
    with pytest.raises(ValueError) as caught:
        FBP().initialize(**{**_BASE, 'ws': -9999.0})

    from cffdrs.cffbps import InputRangeError

    assert isinstance(caught.value, InputRangeError)
    assert caught.value.input_name == 'ws'
    assert caught.value.values == (-9999.0,)
    assert caught.value.indices == ((),)


def test_validated_common_inputs_keep_the_existing_record_interface():
    from cffdrs.cffbps.common.inputs import VerifiedInputs, verify_inputs

    result = verify_inputs(
        **_BASE, pc=50, pdf=35, gfl=0.35, gcf=80, d0=None, dj=None,
        out_request=None, convert_fuel_type_codes=False,
    )
    assert isinstance(result, VerifiedInputs)
    assert result.long.item() == 110.0


# ---- rounding and masks ----
def test_rounding_accepts_float32_angle_at_first_step_above_limit():
    from cffdrs.cffbps.common.input_ranges import validate_input_range

    one_step = np.nextafter(np.float32(360.0), np.float32(np.inf))
    source = np.ma.array([one_step, 180.0], dtype=np.float32)
    values, report = validate_input_range('wd', source, shape=(2,))

    np.testing.assert_array_equal(values, [360.0, 180.0])
    assert values.dtype == np.float32
    assert report is None


def test_nan_and_masked_outliers_are_missing():
    from cffdrs.cffbps.common.input_ranges import validate_input_range

    source = np.ma.array([np.nan, -9999.0, 20.0], mask=[False, True, False])
    values, report = validate_input_range('ws', source, shape=(3,))

    assert values is source
    assert report is None


def test_fuel_masked_payload_is_kept_for_later_fuel_changes():
    from cffdrs.cffbps.common.input_ranges import validate_input_range

    source = np.ma.array([[90.0, -9999.0], [101.0000001, 92.0]])
    fuel_mask = np.array([[False, True], [False, False]])
    values, report = validate_input_range('ffmc', source, shape=(2, 2), fuel_mask=fuel_mask)

    np.testing.assert_array_equal(values.data, [[90.0, -9999.0], [101.0, 92.0]])
    assert not values.mask.any()
    assert report is None
