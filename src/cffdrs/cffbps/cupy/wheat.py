"""CuPy kernels for Cheney spread and ConPyro terrain and backing.

Derived from ConPyro b388db795b654c7ade80cf3ed342eb6e976ede67.
Copyright (c) 2026 Gregory A. Greene. MIT license, see the repository LICENSE.
"""

import cupy as cp

from ..common.constants import rosParams
from ..common.inputs import OMITTED, resolve_gc
from ..python.equations.wheat import _HIGH_BASE, _HIGH_SCALE, _LOW_BASE, _LOW_SCALE


# ---- helpers ----
def _curing_factor(gc):
    curing = _numeric(gc)
    curing = cp.where((curing >= 20) & (curing <= 100), curing, cp.nan)
    return 1.036 / (1 + 103.989 * cp.exp(-.0996 * (curing - 20)))


def _moisture_factor(mf, wind):
    wet = cp.where(cp.asarray(wind) <= 10, .684 - .0342 * mf, .547 - .0228 * mf)
    return cp.maximum(0., cp.where(mf <= 12, cp.exp(-.108 * mf), wet))


def _numeric(value):
    data = cp.asarray(cp.nan if value is None else value, dtype=cp.float64)
    return cp.where(cp.isfinite(data), data, cp.nan)


def _reference_index(rate, a, b, c, curing):
    return -cp.log(cp.maximum(1. - (rate / (a * curing)) ** (1. / c), .01)) / b


def _wheat_variant(fuel_type):
    """Index the coefficient tables for already selected wheat cells."""
    return cp.clip(cp.asarray(fuel_type, dtype=int) - 30, 0, 2)


def effective_wind(fuel_type, ws, wd, slope, aspect, mf, gc=OMITTED, *, gcf=OMITTED):
    """Effective 10-m wind (km/h) and TO bearing from raw FROM and downslope."""
    gc = resolve_gc(gc, gcf, required=True)
    variant, wind, direction, grade, downslope, moisture, curing = cp.broadcast_arrays(
        _wheat_variant(fuel_type), _numeric(ws), _numeric(wd), _numeric(slope),
        _numeric(aspect), cp.clip(_numeric(mf), 2., 24.), _curing_factor(gc),
    )
    grade = cp.where(cp.isfinite(grade) & (downslope == -1), 0., grade)
    safe_grade = cp.clip(grade, 0., 70.)
    factor = cp.where(safe_grade < 70., cp.exp(3.533 * (safe_grade / 100.) ** 1.2), 10.)
    factor = cp.where(cp.isfinite(grade), factor, cp.nan)
    downwind = (direction + 180) % 360
    flat = cp.isfinite(wind) & (wind >= 0) & (factor == 1)
    speed = cp.where(flat, wind, cp.nan)
    bearing = cp.where(flat, downwind, cp.nan)
    sloped = (cp.isfinite(wind) & (wind >= 0) & (factor > 1) & cp.isfinite(downslope)
              & cp.isfinite(moisture) & cp.isfinite(curing)
              & ((wind == 0) | cp.isfinite(direction)))
    if cp.any(sloped):
        v = variant[sloped]
        sf = factor[sloped]
        cf = curing[sloped]
        mf = moisture[sloped]
        a, b, c = (cp.where(v == 0, rosParams[15][i], rosParams[14][i]) for i in range(3))
        r0 = cp.asarray(_LOW_BASE)[v] * _moisture_factor(mf, 0.) * cf * (1000. / 60.)
        ff = cp.full(r0.shape, 1. / .208)
        isf = sf ** (1. / c)
        positive = r0 > 0
        args = a[positive], b[positive], c[positive], cf[positive]
        ff[positive] = _reference_index(r0[positive], *args) / .208
        isf[positive] = _reference_index(r0[positive] * sf[positive], *args)

        wse1 = cp.log(isf / (.208 * ff)) / .05039
        ratio = isf / (2.496 * ff)
        wse2 = cp.where(ratio < .999, 28 - cp.log(1 - cp.minimum(ratio, .999)) / .0818, 112.45)
        wse = cp.maximum(cp.where(wse1 <= 40, wse1, wse2), 0.)
        wind_to = (cp.where(cp.isfinite(direction[sloped]), direction[sloped], 0.) + 180) % 360
        upslope = (downslope[sloped] + 180) % 360
        along = wind[sloped]
        x = along * cp.sin(cp.radians(wind_to)) + wse * cp.sin(cp.radians(upslope))
        y = along * cp.cos(cp.radians(wind_to)) + wse * cp.cos(cp.radians(upslope))
        magnitude = cp.hypot(x, y)
        calm = magnitude <= 1e-12 * cp.maximum(1., along + wse)
        speed[sloped] = cp.where(calm, 0., magnitude)
        bearing[sloped] = cp.where(calm, wind_to, cp.degrees(cp.arctan2(x, y)) % 360)
    return speed, bearing


def heat_yield(mf):
    """Net heat of combustion, in kJ/kg, at standing dead-fuel moisture Mf."""
    return 18700. - 24. * cp.clip(_numeric(mf), 2., 24.)


def resolve_moisture(temp, rh, cheney_mf_override):
    """Use finite cellwise measured moisture, with AM60 as the fallback."""
    temperature, humidity, override = cp.broadcast_arrays(
        _numeric(temp), _numeric(rh), _numeric(cheney_mf_override),
    )
    am60 = 9.58 - .205 * temperature + .138 * cp.clip(humidity, 0., 100.)
    return cp.clip(cp.where(cp.isfinite(override), override, am60), 2., 24.)


def spread_rates(fuel_type, wsv, mf, gc=OMITTED, *, gcf=OMITTED):
    """Head and focal-ellipse backing ROS in m/min using effective wind."""
    gc = resolve_gc(gc, gcf, required=True)
    variant, speed, moisture, cf = cp.broadcast_arrays(
        _wheat_variant(fuel_type), _numeric(wsv), cp.clip(_numeric(mf), 2., 24.),
        _curing_factor(gc),
    )
    wind = cp.where(speed >= 0, speed, cp.nan)
    base = cp.where(
        wind < 5, cp.asarray(_LOW_BASE)[variant] + cp.asarray(_LOW_SCALE)[variant] * wind,
        cp.asarray(_HIGH_BASE)[variant] + cp.asarray(_HIGH_SCALE)[variant] * cp.maximum(wind - 5, 0.) ** .844,
    )
    head = base * _moisture_factor(moisture, wind) * cf * (.2778 * 60.)
    length = cp.where(wind < 5, 1., 1.1 * wind ** .464)
    eccentricity = cp.sqrt(cp.maximum(0., 1. - length ** -2))
    back = head / (length ** 2 * (1. + eccentricity) ** 2)
    return head, back
