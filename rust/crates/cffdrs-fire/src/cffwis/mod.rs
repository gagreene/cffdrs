//! Scalar Canadian Forest Fire Weather Index System calculations.

mod day_length;
mod ffmc;
mod indices;
mod input_error;
mod lawson;
mod lawson_tables;
mod moisture;

// The Python grids can retain half or single precision in intermediate
// operations. Round a binary64 value to the grid's IEEE format.
#[allow(clippy::cast_possible_truncation)]
fn grid_round(value: f64, bytes: u8) -> f64 {
    match bytes {
        2 if value.is_finite() && value.abs() < 65_520. => {
            let exponent = ((value.abs().to_bits() >> 52) as i32 - 1023).max(-14);
            let unit = 2_f64.powi(exponent - 10);
            (value / unit).round_ties_even() * unit
        }
        2 if !value.is_nan() => value.signum() * f64::INFINITY,
        4 => f64::from(value as f32),
        _ => value,
    }
}

// NumPy masked arrays discard divisions outside the safe binary64 domain and
// nonfinite power results. Preserve the mask as NaN until branch selection.
fn masked_divide(numerator: f64, denominator: f64) -> f64 {
    let result = numerator / denominator;
    if result.is_finite() && numerator.abs() * f64::MIN_POSITIVE < denominator.abs() {
        result
    } else {
        f64::NAN
    }
}

fn masked_power(base: f64, exponent: f64) -> f64 {
    let result = base.powf(exponent);
    if result.is_finite() {
        result
    } else {
        f64::NAN
    }
}

pub use day_length::{DayLength, DayLengthAdjustment, Month};
pub use ffmc::{daily_ffmc, hourly_ffmc, FfmcWeather, HourlyFfmcMode, HourlyFfmcOptions};
pub use indices::{daily_bui, daily_dsr, daily_fwi, daily_isi, IsiWind};
pub use input_error::InputError;
pub use lawson::{diurnal_ffmc_lawson, LawsonTime};
pub use moisture::{daily_dc, daily_dmc, startup_dc, StartupDcInput};

#[doc(hidden)]
pub use ffmc::{
    daily_ffmc_with_terms, daily_ffmc_with_wind_root, hourly_ffmc_with_terms, FfmcTerms,
};
#[doc(hidden)]
pub use indices::{
    daily_bui_with_factors, daily_fwi_from_intensity, daily_isi_with_factors,
    daily_isi_with_grid_precision,
};
#[doc(hidden)]
pub use moisture::{
    daily_dmc_with_log, dc_from_log_ratio, dmc_from_moisture, startup_dc_with_recharge,
};

#[cfg(test)]
mod tests {
    use super::grid_round;

    // ---- Grid intermediate precision ----

    #[test]
    fn rounds_half_ties_subnormals_carries_and_overflow() {
        let unit = 2_f64.powi(-10);
        let subnormal = 2_f64.powi(-24);
        for (value, expected) in [
            (0., 0.),
            (-0., -0.),
            (1. + unit / 2., 1.),
            (1. + 1.5 * unit, 1. + 2. * unit),
            (2. - unit / 2., 2.),
            (subnormal / 2., 0.),
            (-subnormal / 2., -0.),
            (1.5 * subnormal, 2. * subnormal),
            (65_504., 65_504.),
            (65_519., 65_504.),
            (65_520., f64::INFINITY),
            (-65_520., f64::NEG_INFINITY),
            (f64::INFINITY, f64::INFINITY),
            (f64::NEG_INFINITY, f64::NEG_INFINITY),
        ] {
            assert_eq!(
                grid_round(value, 2).to_bits(),
                expected.to_bits(),
                "{value}"
            );
        }
        assert!(grid_round(f64::NAN, 2).is_nan());
    }

    #[test]
    fn single_precision_rounds_and_double_precision_preserves_input_bits() {
        let tie = 1. + 2_f64.powi(-24);
        assert_eq!(grid_round(tie, 4), 1.);
        assert_eq!(grid_round(tie, 8).to_bits(), tie.to_bits());
    }
}
