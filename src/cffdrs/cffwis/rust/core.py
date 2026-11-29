"""NumPy compatibility boundary for the native FWI equations."""

import warnings
from hashlib import sha256
from importlib import import_module
from math import prod

import numpy as np

from cffdrs._backend import wrap_backend_function

from .. import _inputs
from .. import python as reference
from ..python import diurnal_ffmc_lawson as lawson_tables
from . import _precision

_STOCK_LAWSON_DIGEST = "9ec1e2525a2d4393a3202cf2e5ac7a351272fa1e54e1456e2b6c6f1dadb57dd2"


def _calculate(operation, inputs, *, original_args=()):
    if inputs.missing is not None:
        return inputs.missing

    if any(type(value.data) not in (np.ndarray, np.memmap) for value in inputs.values):
        raise NotImplementedError("Custom array arithmetic requires cffdrs.set_backend('python').")
    if operation != "diurnal_ffmc_lawson" and any(value.dtype.kind not in "buif" for value in inputs.values):
        raise NotImplementedError("Custom numeric dtypes require cffdrs.set_backend('python').")
    values = list(inputs.values)
    options = inputs.options
    strict = _strict_errors()
    legacy_precision = _precision.LEGACY_PROMOTION
    prepared = strict or (legacy_precision and any(v.dtype != np.float64 for v in inputs.values))
    if operation == "daily_bui" and strict:
        dmc, dc = values
        total = dmc + 0.4 * dc
        0.8 * dmc * dc / total
        0.8 * dc / total
        (0.0114 * dmc) ** 1.7
    elif operation in ("daily_dc", "daily_dmc", "startup_dc"):
        # The Python latitude table uses the underlying data even on partially
        # masked grids. NaN selects the default northern band.
        lat = values[-1].data
        values[-1] = np.where(np.isnan(lat), 49., lat) if options[1] else np.array(49.)
        if operation == "daily_dc":
            _check_dc(values[0], values[2])
        elif operation == "daily_dmc":
            if not _dmc_drying_fits(inputs):
                # Let NumPy raise at the original failing operation, with its
                # usual message and floating-point error order.
                return reference.dailyDMC(*original_args)
            # NumPy chooses the log precision from the DMC dtype, including
            # float16 for int8/uint8. The reference suppresses RuntimeWarning here.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                if strict or np.any(np.abs(values[0].data) > 30000):
                    np.exp(0.023 * values[0])
                values.append(np.log(values[0]))
        else:
            fall_dc, fall_moisture, spring_moisture, precip, temp, lat = values
            recharge = np.ma.where(
                spring_moisture < fall_moisture, 0, (spring_moisture - fall_moisture) / fall_moisture
            )
            negative_dc = -fall_dc
            if strict or np.any(np.abs(negative_dc.data.astype(float)) > 280000):
                np.exp(negative_dc / 400)
            values = [negative_dc, recharge, precip, temp, lat]
    elif operation == "hourly_ffmc":
        step, precise = options
        if np.asanyarray(step).dtype.kind not in "buif":
            # Use NumPy's promotion and exception for unsupported time-step arithmetic.
            np.multiply(np.ones(1), step)
            raise NotImplementedError("Custom time-step arithmetic requires cffdrs.set_backend('python').")
        values.append(np.ma.asarray(step))
        options = (bool(precise),)
    elif operation == "diurnal_ffmc_lawson":
        hour, minute = options
        if not 0 <= hour <= 23:
            raise ValueError("forecast_hour must be between 12 and 23 (day 1), or between 0 and 11 (day 2)")
        if not 0 <= minute <= 59:
            raise ValueError("forecast_minute must be between 0 and 59 (inclusive)")
        _require_stock_lawson()
        options = (int(np.asarray(hour, dtype=np.int32).item()), int(np.asarray(minute, dtype=np.int32).item()))
    elif operation == "daily_ffmc":
        if not prepared:
            _check_ffmc(values, hourly=False)
            values.append(np.sqrt(values[3]))
    elif operation == "daily_dsr":
        fwi = values[0]
        dtype = _precision.result_dtype(operation, inputs) if _precision.LEGACY_PROMOTION else np.float64
        overflow_threshold = float(np.finfo(dtype).max) ** (1 / 1.77)
        if strict or np.any(np.abs(fwi.data.astype(float)) >= overflow_threshold):
            # Masked power masks overflow before the final scale is applied.
            power_mask = np.ma.getmaskarray(fwi ** 1.77)
            values[0] = np.ma.array(fwi, mask=power_mask)
    elif operation == "daily_fwi":
        _check_fwi(*values)
    elif operation == "daily_isi":
        # Both wind expressions are eagerly evaluated by NumPy, including its
        # floating-point policy for extreme winds.
        wind = inputs.values[0]
        if not prepared and np.any(np.abs(wind.data.astype(float)) > 8000):
            np.exp(-0.0818 * (wind - 28))
            np.exp(0.05039 * wind)

    if prepared:
        values, options = _precision.prepare(operation, inputs, values, options, check_errors=strict)
    values = [np.ma.asarray(v, dtype=np.float64).filled(np.nan) for v in values]
    shape = np.broadcast_shapes(*(v.shape for v in values))
    columns = [
        np.ascontiguousarray(v, dtype=np.float64).reshape(-1)
        if v.size == 1 else np.ascontiguousarray(np.broadcast_to(v, shape), dtype=np.float64).reshape(-1)
        for v in values
    ]
    result = getattr(_native, operation)(columns, prod(shape), *options).reshape(shape)
    if legacy_precision and inputs.return_array:
        result = result.astype(_precision.result_dtype(operation, inputs), copy=False)
    if operation in ("daily_dc", "startup_dc"):
        np.seterr(divide="warn")
    elif operation == "daily_fwi":
        np.seterr(divide="warn", over="warn")
    if inputs.return_array:
        if shape == () and np.isfinite(result):
            if operation in ("daily_dsr", "daily_ffmc", "daily_isi"):
                # A 0-D masked operation can yield a NumPy scalar. The reference
                # then calls .filled(), which is only available on masked arrays.
                return result[()].filled(np.nan)
            if operation == "startup_dc":
                scalar = result[()]
                scalar[scalar < 0] = 0
        return result
    if operation == "daily_isi":
        return result[0]
    return float(result[0])


def _check_dc(prior, precip):
    if _strict_errors() or np.any(np.abs(prior.data.astype(float)) > 280000):
        water = 800 / np.exp(prior / 400)
        water = water + 3.937 * np.ma.where(precip > 2.8, 0.83 * precip - 1.27, 0)
        np.seterr(divide="ignore")
        np.log(800 / water)
        np.seterr(divide="warn")


def _check_ffmc(values, *, hourly):
    _, temp, rh, _, _ = values
    if _strict_errors() or np.any(np.abs(temp.data.astype(float)) > 19000) or np.any(np.abs(rh.data) > 6000):
        np.exp((rh - 100) / 10)
        np.exp(-0.115 * rh if hourly else 0.115 * rh)
        np.exp(0.0365 * temp)


def _check_fwi(isi, bui):
    # Preserve NumPy's order of global policy changes, including the state at
    # the point where an exception interrupts its evaluation of an unused arm.
    if _strict_errors() or np.any(isi.data < 0) or np.any(np.abs(isi.data) > np.float64(1e300)):
        np.seterr(over="ignore")
        fuel = np.ma.where(bui <= 80, 0.626 * (bui ** 0.809) + 2, 1000 / (25 + 108.64 * np.exp(-0.023 * bui)))
        np.seterr(over="warn")
        intensity = 0.1 * isi * fuel
        np.seterr(divide="ignore")
        np.log(intensity)
        np.seterr(divide="warn")


def _dmc_drying_fits(inputs):
    # The reference adds the drying rate in place to the prior/precipitation grid.
    prior, temp, rh, precip, lat = inputs.values
    wet_shapes = (prior.shape, precip.shape)
    dry_shapes = (temp.shape, rh.shape, lat.shape if inputs.options[1] else ())
    try:
        return np.broadcast_shapes(*wet_shapes, *dry_shapes) == np.broadcast_shapes(*wet_shapes)
    except ValueError:
        return False


def _require_stock_lawson():
    digest = sha256()
    try:
        for name, shape in (("MAIN", (22, 39)), ("L", (9, 39)), ("M", (9, 39)), ("H", (9, 39)), ("RHCLASS", (32, 2))):
            table = np.asarray(getattr(lawson_tables, name), dtype="<f8")
            if table.shape != shape:
                break
            digest.update(table.tobytes())
    except (TypeError, ValueError):
        pass
    if digest.hexdigest() != _STOCK_LAWSON_DIGEST:
        raise NotImplementedError("Modified Lawson tables require cffdrs.set_backend('python').")


def _strict_errors():
    modes = np.geterr().values()
    if any(mode not in ("warn", "ignore") for mode in modes):
        return True
    # NumPy's warn mode uses Python's active warning filters. Let NumPy
    # issue the warning so filters by message, module and category still apply.
    return "warn" in modes and (
        warnings.defaultaction == "error"
        or any(
            action == "error" and issubclass(RuntimeWarning, category)
            for action, _, category, _, _ in warnings.filters
        )
    )


@wrap_backend_function(reference.dailyBUI)
def dailyBUI(
        dmc: int | float | np.ndarray,
        dc: int | float | np.ndarray
) -> float | np.ndarray:
    inputs = _inputs.daily_bui(dmc, dc)
    return _calculate("daily_bui", inputs)


@wrap_backend_function(reference.dailyDC)
def dailyDC(
        dc0: int | float | np.ndarray,
        temp: int | float | np.ndarray,
        precip: int | float | np.ndarray,
        month: int | str,
        lat: int | float | np.ndarray = 49.0,
        lat_adjust: bool = False
) -> float | np.ndarray:
    inputs = _inputs.daily_dc(dc0, temp, precip, month, lat, lat_adjust)
    return _calculate("daily_dc", inputs)


@wrap_backend_function(reference.dailyDMC)
def dailyDMC(
        dmc0: int | float | np.ndarray,
        temp: int | float | np.ndarray,
        rh: int | float | np.ndarray,
        precip: int | float | np.ndarray,
        month: int | str,
        lat: int | float | np.ndarray = 49.0,
        lat_adjust: bool = False
) -> float | np.ndarray:
    args = (dmc0, temp, rh, precip, month, lat, lat_adjust)
    inputs = _inputs.daily_dmc(*args)
    return _calculate("daily_dmc", inputs, original_args=args)


@wrap_backend_function(reference.dailyDSR)
def dailyDSR(fwi: int | float | np.ndarray) -> float | np.ndarray:
    inputs = _inputs.daily_dsr(fwi)
    return _calculate("daily_dsr", inputs)


@wrap_backend_function(reference.dailyFFMC)
def dailyFFMC(ffmc0: int | float | np.ndarray,
              temp: int | float | np.ndarray,
              rh: int | float | np.ndarray,
              wind: int | float | np.ndarray,
              precip: int | float | np.ndarray) -> float | np.ndarray:
    inputs = _inputs.daily_ffmc(ffmc0, temp, rh, wind, precip)
    return _calculate("daily_ffmc", inputs)


@wrap_backend_function(reference.dailyFWI)
def dailyFWI(
        isi: int | float | np.ndarray,
        bui: int | float | np.ndarray
) -> float | np.ndarray:
    inputs = _inputs.daily_fwi(isi, bui)
    return _calculate("daily_fwi", inputs)


@wrap_backend_function(reference.dailyISI)
def dailyISI(
        wind: int | float | np.ndarray,
        ffmc: int | float | np.ndarray,
        fbp_mod: bool = False
) -> float | np.ndarray:
    inputs = _inputs.daily_isi(wind, ffmc, fbp_mod)
    return _calculate("daily_isi", inputs)


@wrap_backend_function(reference.diurnalFFMC_lawson)
def diurnalFFMC_lawson(
        ffmc_1200: float | np.ndarray,
        rh_1200: float | np.ndarray,
        forecast_hour: int,
        forecast_minute: int
) -> float | np.ndarray:
    inputs = _inputs.diurnal_ffmc_lawson(ffmc_1200, rh_1200, forecast_hour, forecast_minute)
    return _calculate("diurnal_ffmc_lawson", inputs)


@wrap_backend_function(reference.hourlyFFMC)
def hourlyFFMC(
        ffmc0: int | float | np.ndarray,
        temp: int | float | np.ndarray,
        rh: int | float | np.ndarray,
        wind: int | float | np.ndarray,
        precip: int | float | np.ndarray,
        time_step: int | float | np.ndarray = 1,
        use_precise_values: bool = False
) -> float | np.ndarray:
    inputs = _inputs.hourly_ffmc(ffmc0, temp, rh, wind, precip, time_step, use_precise_values)
    return _calculate("hourly_ffmc", inputs)


def require_native(extension):
    """Verify that this binary implements this adapter's complete FWI interface."""
    namespace = getattr(extension, "cffwis", None)
    if getattr(namespace, "API_VERSION", None) != 1:
        raise ImportError("missing or incompatible FWI binding in cffdrs-fire")
    operations = (
        "daily_bui",
        "daily_dc",
        "daily_dmc",
        "daily_dsr",
        "daily_ffmc",
        "daily_fwi",
        "daily_isi",
        "diurnal_ffmc_lawson",
        "hourly_ffmc",
        "startup_dc",
    )
    for name in operations:
        if not callable(getattr(namespace, name, None)):
            raise ImportError(f"missing FWI binding {name} in cffdrs-fire")
    return namespace


@wrap_backend_function(reference.startupDC)
def startupDC(
        dc_stop: int | float | np.ndarray,
        moist_stop: int | float | np.ndarray,
        moist_start: int | float | np.ndarray,
        precip_ow: int | float | np.ndarray,
        temp: int | float | np.ndarray,
        month: int | str,
        lat: int | float | np.ndarray = 49.0,
        lat_adjust: bool = False
) -> float | np.ndarray:
    inputs = _inputs.startup_dc(dc_stop, moist_stop, moist_start, precip_ow, temp, month, lat, lat_adjust)
    return _calculate("startup_dc", inputs)

try:
    _native = require_native(import_module("cffdrs._rust"))
except (ImportError, OSError) as error:
    raise ImportError(f"Rust FWI requires the cffdrs-fire extension: {error}") from error
