"""Forward each FWI call to the current package engine."""


import numpy as np

from cffdrs._backend import get_engine, wrap_backend_function

from . import python as reference


@wrap_backend_function(reference.dailyBUI)
def dailyBUI(
        dmc: int | float | np.ndarray,
        dc: int | float | np.ndarray
) -> float | np.ndarray:
    return get_engine().fwi.dailyBUI(dmc, dc)


@wrap_backend_function(reference.dailyDC)
def dailyDC(
        dc0: int | float | np.ndarray,
        temp: int | float | np.ndarray,
        precip: int | float | np.ndarray,
        month: int | str,
        lat: int | float | np.ndarray = 49.0,
        lat_adjust: bool = False
) -> float | np.ndarray:
    return get_engine().fwi.dailyDC(dc0, temp, precip, month, lat, lat_adjust)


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
    return get_engine().fwi.dailyDMC(dmc0, temp, rh, precip, month, lat, lat_adjust)


@wrap_backend_function(reference.dailyDSR)
def dailyDSR(fwi: int | float | np.ndarray) -> float | np.ndarray:
    return get_engine().fwi.dailyDSR(fwi)


@wrap_backend_function(reference.dailyFFMC)
def dailyFFMC(ffmc0: int | float | np.ndarray,
              temp: int | float | np.ndarray,
              rh: int | float | np.ndarray,
              wind: int | float | np.ndarray,
              precip: int | float | np.ndarray) -> float | np.ndarray:
    return get_engine().fwi.dailyFFMC(ffmc0, temp, rh, wind, precip)


@wrap_backend_function(reference.dailyFWI)
def dailyFWI(
        isi: int | float | np.ndarray,
        bui: int | float | np.ndarray
) -> float | np.ndarray:
    return get_engine().fwi.dailyFWI(isi, bui)


@wrap_backend_function(reference.dailyISI)
def dailyISI(
        wind: int | float | np.ndarray,
        ffmc: int | float | np.ndarray,
        fbp_mod: bool = False
) -> float | np.ndarray:
    return get_engine().fwi.dailyISI(wind, ffmc, fbp_mod)


@wrap_backend_function(reference.diurnalFFMC_lawson)
def diurnalFFMC_lawson(
        ffmc_1200: float | np.ndarray,
        rh_1200: float | np.ndarray,
        forecast_hour: int,
        forecast_minute: int
) -> float | np.ndarray:
    return get_engine().fwi.diurnalFFMC_lawson(ffmc_1200, rh_1200, forecast_hour, forecast_minute)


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
    return get_engine().fwi.hourlyFFMC(ffmc0, temp, rh, wind, precip, time_step, use_precise_values)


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
    return get_engine().fwi.startupDC(dc_stop, moist_stop, moist_start, precip_ow, temp, month, lat, lat_adjust)
