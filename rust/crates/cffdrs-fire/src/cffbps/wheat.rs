//! Cheney spread and `ConPyro` terrain and backing for the three wheat fuels.
//!
//! Derived from `ConPyro` b388db795b654c7ade80cf3ed342eb6e976ede67.
//! Copyright (c) 2026 Gregory A. Greene. MIT license, see LICENSE.

use super::fbp::{FbpInputWithOptions, FbpResult};
use super::fuel::FuelType;
use super::slope_wind::calc_sf;
use super::stage::Stage;
use super::state::CellState;

struct Coefficients {
    low_base: f64,
    low_scale: f64,
    high_base: f64,
    high_scale: f64,
    shape: FuelType,
    load: f64,
}

fn coefficients(fuel: FuelType) -> Coefficients {
    let (low_base, low_scale, high_base, high_scale, shape, load) = match fuel {
        FuelType::WheatUnharvested => (0.054, 0.269, 1.4, 0.838, FuelType::O1b, 0.53),
        FuelType::WheatHarvested => (0.054, 0.209, 1.1, 0.715, FuelType::O1a, 0.39),
        FuelType::WheatBaled => (0.027, 0.1045, 0.55, 0.357, FuelType::O1a, 0.32),
        _ => unreachable!("wheat equations require a wheat fuel"),
    };
    Coefficients {
        low_base,
        low_scale,
        high_base,
        high_scale,
        shape,
        load,
    }
}

fn curing_factor(curing: f64) -> f64 {
    if (20.0..=100.0).contains(&curing) {
        1.036 / (1.0 + 103.989 * (-0.0996 * (curing - 20.0)).exp())
    } else {
        f64::NAN
    }
}

fn moisture_factor(mf: f64, wind: f64) -> f64 {
    if mf <= 12.0 {
        (-0.108 * mf).exp()
    } else if wind <= 10.0 {
        (0.684 - 0.0342 * mf).max(0.0)
    } else {
        (0.547 - 0.0228 * mf).max(0.0)
    }
}

pub(super) fn consumption(fuel: FuelType, load: Option<f64>) -> f64 {
    load.filter(|value| !value.is_nan())
        .unwrap_or_else(|| coefficients(fuel).load)
        .min(100.0)
}

pub(super) fn effective_wind(
    fuel: FuelType,
    wind: f64,
    direction: f64,
    grade: f64,
    downslope: f64,
    moisture: f64,
    curing: f64,
) -> (f64, f64) {
    if !wind.is_finite() || wind < 0.0 || !grade.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let downwind = if direction.is_finite() {
        (direction + 180.0).rem_euclid(360.0)
    } else {
        f64::NAN
    };
    let sf = calc_sf(super::normalize::effective_slope(grade, downslope).max(0.0));
    if sf == 1.0 {
        return (wind, downwind);
    }
    let cf = curing_factor(curing);
    if !downslope.is_finite()
        || !moisture.is_finite()
        || !cf.is_finite()
        || (wind != 0.0 && !direction.is_finite())
    {
        return (f64::NAN, f64::NAN);
    }
    let params = coefficients(fuel);
    let shape = params.shape.ros_params();
    let r0 = params.low_base * moisture_factor(moisture, 0.0) * cf * (1000.0 / 60.0);
    let (ff, isf) = if r0 > 0.0 {
        let inverse = |rate: f64| {
            -(1.0 - (rate / (shape.a * cf)).powf(1.0 / shape.c))
                .max(0.01)
                .ln()
                / shape.b
        };
        (inverse(r0) / 0.208, inverse(r0 * sf))
    } else {
        (1.0 / 0.208, sf.powf(1.0 / shape.c))
    };
    let wse1 = (isf / (0.208 * ff)).ln() / 0.05039;
    let wse = if wse1 <= 40.0 {
        wse1
    } else if isf < 0.999 * 2.496 * ff {
        28.0 - (1.0 - isf / (2.496 * ff)).ln() / 0.0818
    } else {
        112.45
    }
    .max(0.0);
    let wind_to = if downwind.is_finite() {
        downwind
    } else {
        180.0
    };
    let upslope = (downslope + 180.0).rem_euclid(360.0);
    let (wind_sin, wind_cos) = wind_to.to_radians().sin_cos();
    let (slope_sin, slope_cos) = upslope.to_radians().sin_cos();
    let x = wind * wind_sin + wse * slope_sin;
    let y = wind * wind_cos + wse * slope_cos;
    let speed = x.hypot(y);
    if speed <= 1e-12 * (wind + wse).max(1.0) {
        (0.0, wind_to)
    } else {
        (speed, x.atan2(y).to_degrees().rem_euclid(360.0))
    }
}

pub(super) fn heat_yield(mf: f64) -> f64 {
    18700.0 - 24.0 * mf
}

pub(super) fn injected_head(load: f64, head: f64) -> f64 {
    if load == 0.0 {
        0.0
    } else if head.is_finite() && head >= 0.0 {
        head
    } else {
        f64::NAN
    }
}

pub(super) fn resolve_moisture(temp: f64, rh: f64, measured: f64) -> f64 {
    if measured.is_finite() {
        measured.clamp(2.0, 24.0)
    } else if temp.is_finite() && rh.is_finite() {
        (9.58 - 0.205 * temp + 0.138 * rh.clamp(0.0, 100.0)).clamp(2.0, 24.0)
    } else {
        f64::NAN
    }
}

pub(super) fn run(input: &FbpInputWithOptions) -> FbpResult {
    let mut state = CellState::from_input_with_options(input);
    for stage in Stage::ALL {
        state.apply(stage);
    }
    state.into_result()
}

pub(super) fn spread_rates(fuel: FuelType, wind: f64, mf: f64, curing: f64) -> (f64, f64) {
    if !wind.is_finite() || wind < 0.0 || !mf.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let params = coefficients(fuel);
    let base = if wind < 5.0 {
        params.low_base + params.low_scale * wind
    } else {
        params.high_base + params.high_scale * (wind - 5.0).powf(0.844)
    };
    let head = base * moisture_factor(mf, wind) * curing_factor(curing) * (0.2778 * 60.0);
    let length = if wind < 5.0 {
        1.0
    } else {
        1.1 * wind.powf(0.464)
    };
    let e = (1.0 - length.powi(-2)).max(0.0).sqrt();
    (head, head / (length.powi(2) * (1.0 + e).powi(2)))
}
