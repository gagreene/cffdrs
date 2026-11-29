"""Shared normalization for the NumPy and Rust FWI implementations."""

from typing import NamedTuple

import numpy as np

from cffdrs import cffwis


class Prepared(NamedTuple):
    return_array: bool
    values: tuple
    options: tuple
    missing: float | np.ndarray | None


def _month_number(month):
    if not isinstance(month, (int, str)):
        raise TypeError("month must be either int or string data types")
    if isinstance(month, int):
        if not 1 <= month <= 12:
            raise ValueError(f"month value is invalid: {month}")
    else:
        month = cffwis.month_dict.get(month)
        if month is None:
            raise ValueError(f"month value is invalid: {month}")
    return month


def _numeric(value, name, *, lawson=False):
    if not isinstance(value, (int, float, np.ndarray)):
        raise TypeError(f"{name} must be either int, float or numpy ndarray data types")
    if not isinstance(value, np.ndarray):
        value = [value]
    mask = np.isnan(np.asarray(value, dtype=float)) if lawson else np.isnan(value)
    return np.ma.array(value, mask=mask)


def _prepared(return_array, values, options):
    missing = None
    if any(np.ma.getmaskarray(value).all() for value in values):
        missing = np.full(np.broadcast_shapes(*(v.shape for v in values)), np.nan) if return_array else float("nan")
    return Prepared(return_array, values, options, missing)


def daily_bui(dmc, dc):
    return_array = any(isinstance(value, np.ndarray) for value in (dmc, dc))
    dmc = _numeric(dmc, "dmc")
    dc = _numeric(dc, "dc")
    return _prepared(return_array, (dmc, dc), ())


def daily_dc(dc0, temp, precip, month, lat, lat_adjust):
    return_array = any(isinstance(value, np.ndarray) for value in (dc0, temp, precip))
    dc0 = _numeric(dc0, "dc0")
    temp = _numeric(temp, "temp")
    precip = _numeric(precip, "precip")
    month = _month_number(month)
    lat = _numeric(lat, "lat")
    lat = np.ma.clip(lat, -90, 90)
    if not isinstance(lat_adjust, bool):
        raise TypeError('lat_adjust must be a boolean value (True or False)')
    return _prepared(return_array, (dc0, temp, precip, lat), (month, lat_adjust))


def daily_dmc(dmc0, temp, rh, precip, month, lat, lat_adjust):
    return_array = any(isinstance(value, np.ndarray) for value in (dmc0, temp, rh, precip))
    dmc0 = _numeric(dmc0, "dmc0")
    temp = _numeric(temp, "temp")
    temp = np.ma.clip(temp, -1.1, None)
    rh = _numeric(rh, "rh")
    precip = _numeric(precip, "precip")
    month = _month_number(month)
    lat = _numeric(lat, "lat")
    lat = np.ma.clip(lat, -90, 90)
    if not isinstance(lat_adjust, bool):
        raise TypeError('lat_adjust must be a boolean value (True or False)')
    return _prepared(return_array, (dmc0, temp, rh, precip, lat), (month, lat_adjust))


def daily_dsr(fwi):
    return_array = any(isinstance(value, np.ndarray) for value in (fwi,))
    fwi = _numeric(fwi, "fwi")
    return _prepared(return_array, (fwi,), ())


def daily_ffmc(ffmc0, temp, rh, wind, precip):
    return_array = any(isinstance(value, np.ndarray) for value in (ffmc0, temp, rh, wind, precip))
    ffmc0 = _numeric(ffmc0, "ffmc0")
    temp = _numeric(temp, "temp")
    rh = _numeric(rh, "rh")
    wind = _numeric(wind, "wind")
    precip = _numeric(precip, "precip")
    return _prepared(return_array, (ffmc0, temp, rh, wind, precip), ())


def daily_fwi(isi, bui):
    return_array = any(isinstance(value, np.ndarray) for value in (isi, bui))
    isi = _numeric(isi, "isi")
    bui = _numeric(bui, "bui")
    return _prepared(return_array, (isi, bui), ())


def daily_isi(wind, ffmc, fbp_mod):
    return_array = any(isinstance(value, np.ndarray) for value in (wind, ffmc))
    wind = _numeric(wind, "wind")
    ffmc = _numeric(ffmc, "ffmc")
    if not isinstance(fbp_mod, bool):
        raise ValueError('fbp_mod must be True or False')
    return _prepared(return_array, (wind, ffmc), (fbp_mod,))


def diurnal_ffmc_lawson(ffmc_1200, rh_1200, forecast_hour, forecast_minute):
    return_array = any(isinstance(value, np.ndarray) for value in (ffmc_1200, rh_1200))
    ffmc_1200 = _numeric(ffmc_1200, "ffmc_1200", lawson=True)
    rh_1200 = _numeric(rh_1200, "rh_1200", lawson=True)
    return _prepared(return_array, (ffmc_1200, rh_1200), (forecast_hour, forecast_minute))


def hourly_ffmc(ffmc0, temp, rh, wind, precip, time_step, use_precise_values):
    return_array = any(isinstance(value, np.ndarray) for value in (ffmc0, temp, rh, wind, precip))
    ffmc0 = _numeric(ffmc0, "ffmc0")
    temp = _numeric(temp, "temp")
    rh = _numeric(rh, "rh")
    wind = _numeric(wind, "wind")
    precip = _numeric(precip, "precip")
    return _prepared(return_array, (ffmc0, temp, rh, wind, precip), (time_step, use_precise_values))


def startup_dc(dc_stop, moist_stop, moist_start, precip_ow, temp, month, lat, lat_adjust):
    return_array = any(isinstance(value, np.ndarray) for value in (dc_stop, moist_stop, moist_start, precip_ow))
    dc_stop = _numeric(dc_stop, "dc_stop")
    moist_stop = _numeric(moist_stop, "moist_stop")
    moist_start = _numeric(moist_start, "moist_start")
    precip_ow = _numeric(precip_ow, "p_ow")
    temp = _numeric(temp, "temp")
    month = _month_number(month)
    lat = _numeric(lat, "lat")
    lat = np.ma.clip(lat, -90, 90)
    if not isinstance(lat_adjust, bool):
        raise TypeError('lat_adjust must be a boolean value (True or False)')
    return _prepared(return_array, (dc_stop, moist_stop, moist_start, precip_ow, temp, lat), (month, lat_adjust))
