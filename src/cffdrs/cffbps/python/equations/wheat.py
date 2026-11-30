"""Cheney spread and the ConPyro terrain and backing extensions for wheat.

Derived from ConPyro b388db795b654c7ade80cf3ed342eb6e976ede67.
Copyright (c) 2026 Gregory A. Greene. MIT license, see the repository LICENSE.
"""

import numpy as np
from numpy import ma

from ...common.constants import rosParams
from ...common.inputs import OMITTED, resolve_gc
from .slope_wind import calc_sf

_LOW_BASE = np.array([.054, .054, .027])
_LOW_SCALE = np.array([.269, .209, .1045])
_HIGH_BASE = np.array([1.4, 1.1, .55])
_HIGH_SCALE = np.array([.838, .715, .357])


# ---- helpers ----
def _curing_factor(gc):
    curing = _numeric(gc)
    curing = np.where((curing >= 20) & (curing <= 100), curing, np.nan)
    return 1.036 / (1 + 103.989 * np.exp(-.0996 * (curing - 20)))


def _moisture_factor(mf, wind):
    wet = np.where(wind <= 10, .684 - .0342 * mf, .547 - .0228 * mf)
    return np.maximum(0., np.where(mf <= 12, np.exp(-.108 * mf), wet))


def _numeric(value):
    data = np.asarray(ma.getdata(value), dtype=float)
    return np.where(ma.getmaskarray(value) | ~np.isfinite(data), np.nan, data)


def _reference_index(rate, a, b, c, curing):
    return -np.log(np.maximum(1. - (rate / (a * curing)) ** (1. / c), .01)) / b


def _wheat_variant(fuel_type):
    """Index the coefficient tables for already selected wheat cells."""
    return np.asarray(fuel_type, dtype=int) - 30


def effective_wind(fuel_type, ws, wd, slope, aspect, mf, gc=OMITTED, *, gcf=OMITTED):
    """Effective 10-m wind (km/h) and TO bearing from raw FROM and downslope."""
    gc = resolve_gc(gc, gcf, required=True)
    variant, wind, direction, grade, downslope, moisture, curing = np.broadcast_arrays(
        _wheat_variant(fuel_type), _numeric(ws), _numeric(wd), _numeric(slope),
        _numeric(aspect), np.clip(_numeric(mf), 2., 24.), _curing_factor(gc),
    )
    grade = np.where(np.isfinite(grade) & (downslope == -1), 0., grade)
    factor = _numeric(calc_sf(ma.masked_invalid(np.clip(grade, 0., 70.))))
    downwind = (direction + 180) % 360
    flat = np.isfinite(wind) & (wind >= 0) & (factor == 1)
    speed = np.where(flat, wind, np.nan)
    bearing = np.where(flat, downwind, np.nan)
    sloped = (np.isfinite(wind) & (wind >= 0) & (factor > 1) & np.isfinite(downslope)
              & np.isfinite(moisture) & np.isfinite(curing)
              & ((wind == 0) | np.isfinite(direction)))
    if np.any(sloped):
        v = variant[sloped]
        sf = factor[sloped]
        cf = curing[sloped]
        mf = moisture[sloped]
        a, b, c = (np.where(v == 0, rosParams[15][i], rosParams[14][i]) for i in range(3))
        r0 = _LOW_BASE[v] * _moisture_factor(mf, 0.) * cf * (1000. / 60.)
        ff = np.full(r0.shape, 1. / .208)
        isf = sf ** (1. / c)
        positive = r0 > 0
        args = a[positive], b[positive], c[positive], cf[positive]
        ff[positive] = _reference_index(r0[positive], *args) / .208
        isf[positive] = _reference_index(r0[positive] * sf[positive], *args)

        with np.errstate(divide='ignore', invalid='ignore'):
            wse1 = np.log(isf / (.208 * ff)) / .05039
            wse2 = np.where(isf < .999 * 2.496 * ff,
                            28 - np.log(1 - isf / (2.496 * ff)) / .0818, 112.45)
        wse = np.maximum(np.where(wse1 <= 40, wse1, wse2), 0.)
        wind_to = (np.where(np.isfinite(direction[sloped]), direction[sloped], 0.) + 180) % 360
        upslope = (downslope[sloped] + 180) % 360
        along = wind[sloped]
        x = along * np.sin(np.radians(wind_to)) + wse * np.sin(np.radians(upslope))
        y = along * np.cos(np.radians(wind_to)) + wse * np.cos(np.radians(upslope))
        magnitude = np.hypot(x, y)
        calm = magnitude <= 1e-12 * np.maximum(1., along + wse)
        speed[sloped] = np.where(calm, 0., magnitude)
        bearing[sloped] = np.where(calm, wind_to, np.degrees(np.arctan2(x, y)) % 360)
    return ma.masked_invalid(speed), ma.masked_invalid(bearing)


def heat_yield(mf):
    """Net heat of combustion, in kJ/kg, at standing dead-fuel moisture Mf."""
    return ma.masked_invalid(18700. - 24. * np.clip(_numeric(mf), 2., 24.))


def resolve_moisture(temp, rh, cheney_mf_override):
    """Use finite cellwise measured moisture, with AM60 as the fallback."""
    temperature, humidity, override = np.broadcast_arrays(
        _numeric(temp), _numeric(rh), _numeric(cheney_mf_override),
    )
    am60 = 9.58 - .205 * temperature + .138 * np.clip(humidity, 0., 100.)
    return ma.masked_invalid(np.clip(np.where(np.isfinite(override), override, am60), 2., 24.))


def spread_rates(fuel_type, wsv, mf, gc=OMITTED, *, gcf=OMITTED):
    """Head and focal-ellipse backing ROS in m/min using effective wind."""
    gc = resolve_gc(gc, gcf, required=True)
    variant, speed, moisture, cf = np.broadcast_arrays(
        _wheat_variant(fuel_type), _numeric(wsv), np.clip(_numeric(mf), 2., 24.),
        _curing_factor(gc),
    )
    wind = np.where(speed >= 0, speed, np.nan)
    base = np.where(
        wind < 5, _LOW_BASE[variant] + _LOW_SCALE[variant] * wind,
        _HIGH_BASE[variant] + _HIGH_SCALE[variant] * np.maximum(wind - 5, 0.) ** .844,
    )
    head = base * _moisture_factor(moisture, wind) * cf * (.2778 * 60.)
    length = np.where(wind < 5, 1., 1.1 * wind ** .464)
    eccentricity = np.sqrt(np.maximum(0., 1. - length ** -2))
    back = head / (length ** 2 * (1. + eccentricity) ** 2)
    return ma.masked_invalid(head), ma.masked_invalid(back)
